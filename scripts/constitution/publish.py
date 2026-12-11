"""Publish an already built and independently attested set of distributions."""

import argparse
import io
import json
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from gate import REPOSITORY, canonical, commit, git, manifest, require


def gh(*args):
    return subprocess.check_output(["gh", "api", *args])


def api(suffix):
    return json.loads(gh(f"repos/{REPOSITORY}/{suffix}"))


def fetch_archive(artifact, dest):
    data = gh(f"repos/{REPOSITORY}/actions/artifacts/{artifact}/zip")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            name = info.filename
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*", name) and name.endswith((".whl", ".tar.gz")),
                    "unexpected entry in package archive")
            with archive.open(info) as source, (dest / name).open("xb") as target:
                shutil.copyfileobj(source, target)


def pypi_inventory(version):
    url = f"https://pypi.org/pypi/manifold-gfx/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            document = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {}
        raise
    return {f["filename"]: f["digests"]["sha256"] for f in document["urls"]}


def github_inventory(release):
    files = json.loads(gh("--paginate", "--slurp", f"repos/{REPOSITORY}/releases/{release['id']}/assets?per_page=100"))
    return {f["name"]: f["digest"].removeprefix("sha256:") for page in files for f in page}


def pending(wanted, actual):
    require(all(wanted.get(name) == digest for name, digest in actual.items()),
            "published inventory contains an unexpected file or digest")
    return sorted(wanted.keys() - actual.keys())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    for field in ("run", "artifact", "comment"):
        parser.add_argument("--" + field, required=True, type=int)
    args = parser.parse_args()
    require(re.fullmatch(r"v[0-9][A-Za-z0-9.+-]*", args.tag), "invalid version tag")
    ref = "refs/tags/" + args.tag
    head = commit(git("rev-parse", ref + "^{commit}").decode().strip())
    base = commit(git("rev-parse", "HEAD").decode().strip())
    root = Path(__file__).resolve().parents[2]
    run = api(f"actions/runs/{args.run}")
    require(run["head_sha"] == head and run["conclusion"] == "success" and run["event"] == "push"
            and run["path"] == ".github/workflows/release.yml" and run["head_branch"] == args.tag
            and run["head_repository"]["full_name"] == REPOSITORY, "wrong release build run")
    artifact = api(f"actions/artifacts/{args.artifact}")
    require(artifact["workflow_run"]["id"] == args.run and artifact["name"] == "release-artifacts"
            and not artifact["expired"], "wrong release artifact")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        dist = directory / "dist"
        dist.mkdir()
        fetch_archive(args.artifact, dist)
        envelope = directory / "envelope.json"
        envelope.write_text(api(f"issues/comments/{args.comment}")["body"])
        command = ["python3", "-I", str(root / "scripts/constitution/gate.py"), "release", "--tag", args.tag,
                   "--run", str(args.run), "--artifact", str(args.artifact), "--dist", str(dist),
                   "--base", base, "--head", head, "--maintainer", str(root / ".constitution/trust/maintainer.allowed_signers"),
                   "--envelope", str(envelope)]
        def verify():
            live = api(f"git/ref/tags/{args.tag}")["object"]["sha"]
            require(live == git("rev-parse", ref).decode().strip(), "remote tag changed")
            require(api("git/ref/heads/main")["object"]["sha"] == base, "trusted main changed")
            subprocess.run(command, check=True)

        verify()
        packages = {f["name"]: f["sha256"] for f in json.loads(manifest(dist))}
        missing = pending(packages, pypi_inventory(args.tag[1:]))
        releases = json.loads(gh("--paginate", "--slurp", f"repos/{REPOSITORY}/releases?per_page=100"))
        release = next((r for page in releases for r in page if r["tag_name"] == args.tag), None)
        archive = directory / "constitutional-evidence.json"
        archive.write_bytes(canonical({"receipt": json.loads(envelope.read_bytes()), "manifest": json.loads(manifest(dist))}))
        import hashlib
        assets = {**packages, archive.name: hashlib.sha256(archive.read_bytes()).hexdigest()}
        existing = github_inventory(release) if release else {}
        new_assets = pending(assets, existing)
        require(not release or release["draft"] or not new_assets, "published release has an incomplete inventory")
        if missing:
            verify()
            subprocess.run(["uv", "publish", "--trusted-publishing", "always", *[dist / n for n in missing]], check=True)
        require(not pending(packages, pypi_inventory(args.tag[1:])), "PyPI inventory is incomplete")
        verify()
        if not release:
            notes = git("show", head + ":CHANGELOG.md").decode()
            section = re.search(r"^## \[" + re.escape(args.tag[1:]) + r"\][^\n]*\n(.*?)(?=^## \[|\Z)", notes, re.M | re.S)
            notes_file = directory / "notes.md"
            notes_file.write_text(section.group(1).strip() if section else "")
            options = ["--notes-file", str(notes_file)] if notes_file.stat().st_size else ["--generate-notes"]
            subprocess.run(["gh", "release", "create", args.tag, "--repo", REPOSITORY, "--verify-tag", "--draft", *options], check=True)
        for name in new_assets:
            subprocess.run(["gh", "release", "upload", args.tag, str(archive if name == archive.name else dist / name),
                            "--repo", REPOSITORY], check=True)
        release_id = subprocess.check_output(["gh", "release", "view", args.tag, "--repo", REPOSITORY,
                                               "--json", "databaseId", "--jq", ".databaseId"]).decode().strip()
        require(not pending(assets, github_inventory({"id": int(release_id)})), "GitHub inventory is incomplete")
        if not release or release["draft"]:
            verify()
            subprocess.run(["gh", "release", "edit", args.tag, "--repo", REPOSITORY, "--draft=false"], check=True)


if __name__ == "__main__":
    main()

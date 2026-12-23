"""Validate the candidate without any write permission."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "gia-uh/manifoldx"
DIST = Path("dist")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def project():
    def read(name):
        return tomllib.loads((ROOT / name).read_text())

    package = read("pyproject.toml")["project"]
    require(package["name"] == "manifold-gfx", "wrong project")
    version = package["version"]
    branch, cargo = versions(version)
    require(read("Cargo.toml")["package"]["version"] == cargo, "Cargo.toml mismatch")
    locked = [p["version"] for p in read("Cargo.lock")["package"] if p["name"] == "manifoldx"]
    require(locked == [cargo], "Cargo.lock mismatch")
    return version, branch


def versions(version):
    number = r"(?:0|[1-9][0-9]*)"
    match = re.fullmatch(rf"({number}\.{number})\.{number}(?:rc{number})?", version)
    require(match, "expected X.Y.Z or X.Y.ZrcN")
    return "release/" + match[1], version.replace("rc", "-rc.")


def distributions(version):
    base = f"manifold_gfx-{version}"
    platform = "manylinux_2_28_x86_64"
    names = {f"{base}-cp314-{abi}-{platform}.whl" for abi in ("cp314", "cp314t")}
    names.add(f"{base}.tar.gz")
    require({p.name for p in DIST.iterdir()} == names, "unexpected distribution set")
    hashes = {}
    for name in sorted(names):
        path = DIST / name
        require(path.is_file() and not path.is_symlink(), name)
        if name.endswith(".whl"):
            with zipfile.ZipFile(path) as wheel:
                raw = wheel.read(f"{base}.dist-info/METADATA")
                tags = BytesParser().parsebytes(wheel.read(f"{base}.dist-info/WHEEL"))
                require(name[len(base) + 1 : -4] in tags.get_all("Tag", []), "wrong wheel tag")
        else:
            with tarfile.open(path) as source:
                raw = source.extractfile(f"{base}/PKG-INFO").read()
        metadata = BytesParser().parsebytes(raw)
        require(metadata.get_all("Name") == ["manifold-gfx"], "wrong distribution")
        require(metadata.get_all("Version") == [version], "wrong version")
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def missing(expected, existing):
    for name, digest in existing.items():
        require(expected.get(name) == digest, f"unapproved file or digest: {name}")
    return expected.keys() - existing.keys()


def index(version):
    try:
        with urlopen(f"https://pypi.org/pypi/manifold-gfx/{version}/json", timeout=15) as response:
            files = json.load(response)["urls"]
    except HTTPError as error:
        if error.code == 404:
            return {}
        raise
    require(not any(f["yanked"] for f in files), "yanked release")
    return {f["filename"]: f["digests"]["sha256"] for f in files}


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"]))


def check_run(record, branch, run, jobs):
    require(
        run["id"] == record["run"]
        and run["run_attempt"] == record["attempt"]
        and run["event"] == "push"
        and run["head_branch"] == branch
        and run["head_sha"] == record["commit"]
        and run["path"] == ".github/workflows/test.yml"
        and run["repository"]["full_name"] == run["head_repository"]["full_name"] == REPO
        and run["status"] == "completed"
        and run["conclusion"] == "success",
        "wrong candidate run",
    )
    passed = {j["name"]: j for j in jobs if j["conclusion"] == "success"}
    require({"test", "portable"} <= passed.keys(), "missing required checks")
    steps = {s["name"] for s in passed["portable"]["steps"] if s["conclusion"] == "success"}
    require({"Installed tests", "Desktop and book"} <= steps, "incomplete candidate")


def check_tag(version, tag, head, tip, parent, changes, record):
    require(tag == f"v{version}", "wrong tag")
    require(head == tip, "tag is not release tip")
    require(
        parent == record["commit"] and changes == [f"reviews/{tag}/review.md"],
        "expected one review commit on the tested candidate",
    )


def review(tag):
    path = Path(f"reviews/{tag}/review.md")
    require(not path.is_symlink(), "expected a Markdown review")
    blocks = re.findall(r"^```json\n(.*?)\n```$", path.read_text(), re.MULTILINE | re.DOTALL)
    require(len(blocks) == 1, "expected one reviewed candidate")
    record = json.loads(blocks[0])
    require(record["approved"] is True, "candidate not approved")
    return record


def prepare(version, branch):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    tag = os.environ["GITHUB_REF_NAME"]
    require(tag == f"v{version}", "wrong tag")
    record = review(tag)
    head = git("rev-parse", "HEAD")
    require(head == os.environ["GITHUB_SHA"] == api(f"commits/refs/tags/{tag}")["sha"], "tag moved")
    check_tag(
        version,
        tag,
        head,
        api(f"git/ref/heads/{branch}")["object"]["sha"],
        git("show", "-s", "--format=%P"),
        git("diff", "--no-renames", "--name-only", "HEAD^", "HEAD").splitlines(),
        record,
    )
    run_id = record["run"]
    require(type(run_id) is int and type(record["attempt"]) is int, "invalid run")
    path = f"actions/runs/{run_id}"
    check_run(record, branch, api(path), api(f"{path}/jobs")["jobs"])
    subprocess.run(
        [
            "gh",
            "run",
            "download",
            str(run_id),
            "-R",
            REPO,
            "-n",
            f"candidate-{record['attempt']}",
            "-D",
            str(DIST),
        ],
        check=True,
    )
    hashes = distributions(version)
    require(record["files"] == hashes, "candidate bytes changed")
    pending = missing(hashes, index(version))
    if pending:
        Path("pending").mkdir()
        for name in pending:
            shutil.copyfile(DIST / name, Path("pending") / name)
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"publish={int(bool(pending))}", file=out)


def main(command):
    version, branch = project()
    if command == "version":
        print(version)
    elif command == "candidate":
        record = {
            "run": int(os.environ["GITHUB_RUN_ID"]),
            "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
            "commit": os.environ["GITHUB_SHA"],
            "files": distributions(version),
            "approved": False,
        }
        print(json.dumps(record, indent=2))
    elif command == "prepare":
        prepare(version, branch)
    elif command == "verify":
        hashes = distributions(version)
        require(review(f"v{version}")["files"] == hashes, "candidate bytes changed")
        for _ in range(12):
            if not missing(hashes, index(version)):
                return
            time.sleep(10)
        raise TimeoutError("incomplete PyPI release")
    else:
        raise ValueError(command)


if __name__ == "__main__":
    main(sys.argv[1])

"""Run from the operator's trusted checkout with the integrator App's installation token."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from gate import REPOSITORY, git, require


def api(endpoint, *args):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPOSITORY}/{endpoint}", *args]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--comment", required=True, type=int)
    parser.add_argument("--maintainer", required=True)
    parser.add_argument("--branch", default="main", choices=["main", "constitution-pilot"])
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    base, head = get_subject(args)
    subprocess.run(["git", "fetch", "--no-tags", "origin", f"refs/heads/{args.branch}", f"refs/pull/{args.pr}/head"],
                   check=True)
    comment = api(f"issues/comments/{args.comment}")
    require(comment["issue_url"] == f"https://api.github.com/repos/{REPOSITORY}/issues/{args.pr}",
            "receipt attached to a different PR")
    with tempfile.TemporaryDirectory() as tmp:
        envelope = Path(tmp) / "envelope.json"
        envelope.write_text(comment["body"])
        command = ["python3", "-I", str(Path(__file__).with_name("gate.py")), "admit",
                   "--base", base, "--head", head, "--pr", str(args.pr), "--envelope", str(envelope),
                   "--maintainer", args.maintainer]
        subprocess.run(command, check=True)
        if args.merge:
            # GitHub enforces strict up-to-date checks and PR-only admission at the actual write.
            # Only the integrator can update the target, and it has no bypass for those rules.
            require(get_subject(args) == (base, head), "candidate changed before admission")
            subprocess.run(command, check=True)
            result = api(f"pulls/{args.pr}/merge", "--method", "PUT", "-f", "sha=" + head, "-f", "merge_method=merge")
            require(result.get("merged") is True, "GitHub declined admission")
            merged = api("git/commits/" + result["sha"])
            require([p["sha"] for p in merged["parents"]] == [base, head]
                    and merged["tree"]["sha"] == git("rev-parse", head + "^{tree}").decode().strip(),
                    "GitHub admitted an unexpected tree")
            print(result["sha"])


def get_subject(args):
    pr = api(f"pulls/{args.pr}")
    require(pr["state"] == "open" and not pr["draft"] and pr["base"]["ref"] == args.branch
            and pr["base"]["repo"]["full_name"] == REPOSITORY, "wrong admission target")
    require(pr["base"]["sha"] == api(f"git/ref/heads/{args.branch}")["object"]["sha"], "stale PR base")
    return pr["base"]["sha"], pr["head"]["sha"]


if __name__ == "__main__":
    main()

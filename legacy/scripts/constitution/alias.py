"""Install alongside the trusted gate and maintainer.allowed_signers on the aegis host."""

import argparse
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("event", choices=["admit", "release"])
parser.add_argument("repository")
parser.add_argument("head")
parser.add_argument("base", nargs="?")
args = parser.parse_args()
if args.repository != "gia-uh/manifoldx":
    parser.error("alias is restricted to gia-uh/manifoldx")
if args.event == "admit":
    if not args.base:
        parser.error("a PR base is required")
    base = args.base
    subprocess.run(["git", "merge-base", "--is-ancestor", base, args.head], check=True)
else:
    base = subprocess.check_output(["git", "rev-parse", "refs/remotes/origin/main^{commit}"], text=True).strip()
trusted = Path(__file__).resolve().parent
subprocess.run(["python3", "-I", str(trusted / "gate.py"), "authority", "--base", base, "--head", args.head,
                "--maintainer", str(trusted / "maintainer.allowed_signers")], check=True)

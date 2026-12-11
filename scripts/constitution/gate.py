"""Verify constitutional evidence from a trusted checkout. Python stdlib and OpenSSH."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPOSITORY = "gia-uh/manifoldx"
ROOT = ".constitution/trust/"
TEXT = "CONSTITUTION.md"
APPROVAL = ".constitution/approval.sig"
SHA = re.compile(r"[0-9a-f]{40}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def git(*args):
    return subprocess.check_output(["git", *args])


def commit(ref):
    require(bool(SHA.fullmatch(ref)), "expected an exact commit SHA")
    require(git("cat-file", "-t", ref).strip() == b"commit", "expected a commit object")
    return ref


def blob(rev, path):
    entry = git("ls-tree", rev, "--", path)
    if not entry:
        return None
    attrs, name = entry.rstrip(b"\n").split(b"\t", 1)
    mode, kind, oid = attrs.split()
    require(mode == b"100644" and kind == b"blob" and name == path.encode(), f"expected regular file: {path}")
    return git("cat-file", "blob", oid.decode())


def transition(previous, proposed):
    old = "absent" if previous is None else digest(previous)
    new = "absent" if proposed is None else digest(proposed)
    return f"github.com/{REPOSITORY}\nold={old}\nnew={new}\n".encode()


def verify_ssh(signers, identity, namespace, signature, data):
    require(bool(signers and signature), f"missing signer or signature for {namespace}")
    with tempfile.TemporaryDirectory() as tmp:
        key, sig = (Path(tmp) / n for n in ("allowed_signers", "signature"))
        key.write_bytes(signers)
        sig.write_bytes(signature)
        result = subprocess.run(
            ["ssh-keygen", "-Y", "verify", "-f", key, "-I", identity, "-n", namespace, "-s", sig],
            input=data, capture_output=True,
        )
        require(result.returncode == 0, f"invalid {namespace} signature")


def authority(base, head, pinned):
    old, new = blob(commit(base), TEXT), blob(commit(head), TEXT)
    require(blob(head, ROOT + "maintainer.allowed_signers") == pinned, "maintainer trust root changed")
    enrolled = blob(head, ROOT + "aegis.pub")
    require(bool(enrolled), "missing enrolled aegis key")
    verify_ssh(pinned, "maintainer", "constitution-authority", blob(head, ROOT + "aegis.pub.sig"), enrolled)
    if old != new:
        verify_ssh(pinned, "maintainer", "constitution", blob(head, APPROVAL), transition(old, new))
    # A rotation is admitted by the previously enrolled authority.
    previous = blob(base, ROOT + "aegis.pub")
    if previous is not None:
        verify_ssh(pinned, "maintainer", "constitution-authority", blob(base, ROOT + "aegis.pub.sig"), previous)
        return previous
    return enrolled


def sign_amendment(base, key):
    old = blob(commit(base), TEXT)
    doc = Path(TEXT)
    require(not doc.is_symlink(), "constitution must be a regular file")
    new = doc.read_bytes() if doc.exists() else None
    require(old != new, "no constitutional change to sign")
    subprocess.run(["git", "--no-pager", "diff", "--no-ext-diff", base, "--", TEXT], check=True)
    data = transition(old, new)
    print(data.decode(), end="", flush=True)
    # OpenSSH prompts for the passphrase using the controlling terminal.
    sig = subprocess.check_output(["ssh-keygen", "-Y", "sign", "-f", key, "-n", "constitution"], input=data)
    verify_ssh(blob(base, ROOT + "maintainer.allowed_signers"), "maintainer", "constitution", sig, data)
    Path(APPROVAL).write_bytes(sig)


def receipt(envelope, signers, expected, alias):
    doc = envelope["attestation"]
    raw = canonical(doc)
    principal = signers.split(maxsplit=1)[0].decode()
    verify_ssh(signers, principal, "aegis-attestation", envelope["signature"].encode(), raw)
    body = {k: v for k, v in doc.items() if k != "id"}
    require(doc["id"] == "sha256:" + digest(canonical(body)), "receipt identity mismatch")
    require(doc["kind"] == "aegis-attestation/v1" and doc["server"] == principal, "wrong issuer")
    require(doc["claim"] == alias and doc["verdict"] == "pass" and type(doc["result"]["exit"]) is int
            and doc["result"]["exit"] == 0, "required passing verdict missing")
    author, reviewer = doc["author"], doc["issuer"]
    require(isinstance(author, dict) and author.get("session") and reviewer.get("session")
            and reviewer["agent"] == "reviewer" and author["session"] != reviewer["session"]
            and author.get("agent") != reviewer["agent"], "reviewer independence missing")
    require({"agent-allowed", "independent-session", "subject-unchanged", "subject-resolved"} <= set(doc["checks"]),
            "required server checks missing")
    require(all(doc["subject"].get(k) == v for k, v in expected.items()), "receipt subject changed")
    start, end = [datetime.fromisoformat(doc[k].replace("Z", "+00:00")) for k in ("issued_at", "expires_at")]
    now = datetime.now(timezone.utc)
    require(start <= now < end and end - start <= timedelta(hours=72), "receipt outside permitted validity")
    reason = doc["note"]
    require(isinstance(reason, str) and reason.strip(), "missing reviewer rationale")
    return reason


def release_envelope(pages, signers, tag, head):
    # Commit comments are untrusted transport. Only the server can sign a verdict.
    eligible = []
    for page in pages:
        for comment in page:
            try:
                envelope = json.loads(comment["body"])
                doc = envelope["attestation"]
                if (doc["claim"] != "manifoldx-publication" or doc["subject"].get("tag") != tag
                        or doc["subject"].get("commit") != head or doc["subject"].get("repository") != REPOSITORY):
                    continue
                verify_ssh(signers, signers.split()[0].decode(), "aegis-attestation",
                           envelope["signature"].encode(), canonical(doc))
                issued = datetime.fromisoformat(doc["issued_at"].replace("Z", "+00:00")).timestamp()
                eligible.append((issued, comment["id"], envelope))
            except (KeyError, ValueError, TypeError, AttributeError):
                continue
    require(eligible, "missing signed release review")
    return max(eligible, key=lambda item: item[:2])[2]


def manifest(directory):
    entries = []
    for path in sorted(directory.iterdir()):
        require(path.is_file() and not path.is_symlink() and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*", path.name)
                and path.name.endswith((".whl", ".tar.gz")), f"unexpected distribution entry: {path.name}")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        entries.append({"name": path.name, "size": path.stat().st_size, "sha256": checksum})
    require(any(x["name"].endswith(".whl") for x in entries) and any(x["name"].endswith(".tar.gz") for x in entries),
            "wheel or sdist missing")
    return canonical(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    sign = commands.add_parser("sign")
    sign.add_argument("--base", required=True)
    sign.add_argument("--key", required=True, type=Path)
    files = commands.add_parser("manifest")
    files.add_argument("dist", type=Path)
    for name in ("authority", "admit", "release"):
        sub = commands.add_parser(name)
        for arg in ("base", "head"):
            sub.add_argument("--" + arg, required=True)
        sub.add_argument("--maintainer", required=True, type=Path)
        if name == "admit":
            sub.add_argument("--envelope", required=True, type=Path)
        elif name == "release":
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--envelope", type=Path)
            source.add_argument("--comments", type=Path)
        if name == "admit":
            sub.add_argument("--pr", type=int, required=True)
        elif name == "release":
            sub.add_argument("--tag", required=True)
            sub.add_argument("--run", type=int, required=True)
            sub.add_argument("--artifact", type=int, required=True)
            sub.add_argument("--dist", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "sign":
        sign_amendment(args.base, args.key)
        return
    if args.action == "manifest":
        sys.stdout.buffer.write(manifest(args.dist))
        return
    enrolled = authority(args.base, args.head, args.maintainer.read_bytes())
    if args.action == "authority":
        return
    subject = {"repository": REPOSITORY, "commit": args.head, "tree": git("rev-parse", args.head + "^{tree}").decode().strip()}
    envelope = (json.loads(args.envelope.read_bytes()) if args.envelope else
                release_envelope(json.loads(args.comments.read_bytes()), enrolled, args.tag, args.head))
    if args.action == "admit":
        subprocess.run(["git", "merge-base", "--is-ancestor", args.base, args.head], check=True)
        receipt(envelope, enrolled, {**subject, "kind": "pull-request", "base": args.base, "pull_request": args.pr},
                "manifoldx-admission")
    else:
        require(bool(re.fullmatch(r"v[0-9][A-Za-z0-9.+-]*", args.tag)), "invalid release tag")
        ref = "refs/tags/" + args.tag
        require(git("rev-parse", ref + "^{commit}").decode().strip() == args.head, "tag target changed")
        subject.update(kind="tag", tag=args.tag, ref=ref, tag_object=git("rev-parse", ref).decode().strip())
        note = json.loads(receipt(envelope, enrolled, subject, "manifoldx-publication"))
        require(note["run"] == args.run and note["artifact"] == args.artifact and
                note["manifest_sha256"] == digest(manifest(args.dist)) and isinstance(note["reason"], str)
                and note["reason"].strip(), "release evidence does not match built packages")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"constitutional verification failed: {exc}")

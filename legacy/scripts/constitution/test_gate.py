"""Cryptographic contract tests using ephemeral keys. These are not production attestations."""

import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gate import canonical, digest, manifest, receipt, release_envelope, transition, verify_ssh


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.key = self.root / "key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", self.key], check=True)
        self.signers = b"fixture " + self.key.with_suffix(".pub").read_bytes()
        self.now = datetime.now(timezone.utc)
        self.subject = {"kind": "pull-request", "repository": "gia-uh/manifoldx", "base": "b", "commit": "h",
                        "tree": "t", "pull_request": 1}

    def sign(self, namespace, data):
        return subprocess.check_output(["ssh-keygen", "-Y", "sign", "-q", "-f", self.key, "-n", namespace], input=data)

    def test_exact_transition(self):
        doc = b"text\n"
        data = transition(None, doc)
        sig = self.sign("constitution", data)
        verify_ssh(self.signers, "fixture", "constitution", sig, data)
        for violation in (transition(b"", doc), transition(None, doc + b"\n"), transition(doc, None)):
            with self.assertRaisesRegex(ValueError, "signature"):
                verify_ssh(self.signers, "fixture", "constitution", sig, violation)

    def envelope(self, **updates):
        body = {"kind": "aegis-attestation/v1", "claim": "manifoldx-admission", "subject": self.subject,
                "server": "fixture", "issuer": {"agent": "reviewer", "session": "two"},
                "author": {"agent": "coder", "session": "one"}, "verdict": "pass", "result": {"exit": 0},
                "note": "inspected", "issued_at": (self.now - timedelta(minutes=5)).isoformat(),
                "expires_at": (self.now + timedelta(hours=1)).isoformat(),
                "checks": ["agent-allowed", "independent-session", "subject-resolved", "subject-unchanged"], **updates}
        doc = {**body, "id": "sha256:" + digest(canonical(body))}
        return {"attestation": doc, "signature": self.sign("aegis-attestation", canonical(doc)).decode()}

    def verify(self, envelope, subject=None):
        return receipt(envelope, self.signers, subject or self.subject, "manifoldx-admission")

    def test_signed_review_and_changed_candidate(self):
        envelope = self.envelope()
        self.assertEqual(self.verify(envelope), "inspected")
        for field in ("base", "commit", "tree", "repository", "pull_request", "kind"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "subject changed"):
                self.verify(envelope, {**self.subject, field: "another"})
        envelope["attestation"]["note"] = "modified after signing"
        with self.assertRaisesRegex(ValueError, "signature"):
            self.verify(envelope)

    def test_policy_rejections(self):
        for update, error in [
            ({"author": None}, "independence"), ({"author": {"agent": "reviewer", "session": "one"}}, "independence"),
            ({"checks": []}, "server checks"), ({"verdict": "fail"}, "verdict"),
            ({"expires_at": (self.now - timedelta(minutes=1)).isoformat()}, "validity"),
            ({"claim": "manifoldx-publication"}, "verdict"), ({"result": {"exit": 1}}, "verdict"),
        ]:
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, error):
                self.verify(self.envelope(**update))

    def test_signed_release_comment(self):
        tag = "v1.0"
        subject = {"tag": tag, "commit": "h", "repository": "gia-uh/manifoldx"}
        good = self.envelope(claim="manifoldx-publication", subject=subject)
        bad = {**good, "signature": "invalid"}
        fail = self.envelope(claim="manifoldx-publication", subject=subject, verdict="fail")
        page = [{"id": 1, "body": "ordinary comment"}, {"id": 2, "body": json.dumps(good)},
                {"id": 3, "body": json.dumps(bad)}]
        self.assertEqual(release_envelope([page], self.signers, tag, "h"), good)
        page.append({"id": 4, "body": json.dumps(fail)})
        self.assertEqual(release_envelope([page], self.signers, tag, "h"), fail)
        with self.assertRaisesRegex(ValueError, "missing signed"):
            release_envelope([page], self.signers, tag, "other")

    def test_distribution_inventory(self):
        dist = self.root / "dist"
        dist.mkdir()
        (dist / "pkg.whl").write_bytes(b"wheel")
        (dist / "pkg.tar.gz").write_bytes(b"source")
        wanted = {f["name"]: f["sha256"] for f in json.loads(manifest(dist))}
        self.assertEqual(wanted["pkg.whl"], digest(b"wheel"))
        original = manifest(dist)
        (dist / "pkg.whl").write_bytes(b"modified")
        self.assertNotEqual(manifest(dist), original)
        (dist / "pkg.whl").unlink()
        with self.assertRaisesRegex(ValueError, "wheel"):
            manifest(dist)

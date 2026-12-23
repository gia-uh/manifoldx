"""Offline rehearsal. No token, network, tag or package index is needed."""

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github"))
import release

sys.path.pop(0)


class ReleaseTests(unittest.TestCase):
    def test_versions(self):
        release.project()
        self.assertEqual(release.versions("2.10.3rc4"), ("release/2.10", "2.10.3-rc.4"))
        self.assertEqual(release.versions("2.10.3"), ("release/2.10", "2.10.3"))
        for bad in ("v1.2.3", "1.2.03", "1.2.3rc", "1.2.3rc01", "1.2.3+local", "1.2.3\n"):
            with self.assertRaises(ValueError):
                release.versions(bad)

    def test_review_only(self):
        tag = "v2.0.0"
        files = ["reviews/v2.0.0/review.md"]
        args = ["2.0.0", tag, "tip", "tip", "built", files, {"commit": "built"}]
        release.check_tag(*args)
        for key, bad in [
            (1, tag + "rc2"),
            (1, tag + "/foo"),
            (3, "newer"),
            (4, "other"),
            (5, []),
            (5, files + ["Cargo.toml"]),
            (5, ["reviews/v1/review.md"]),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                release.check_tag(*args[:key], bad, *args[key + 1 :])

    def test_provenance(self):
        branch = "release/2.0"
        repo = {"full_name": "gia-uh/manifoldx"}
        record = {"commit": "built", "run": 42, "attempt": 1}
        run = {
            "id": 42,
            "run_attempt": 1,
            "event": "push",
            "head_branch": branch,
            "head_sha": "built",
            "path": ".github/workflows/test.yml",
            "repository": repo,
            "head_repository": repo,
            "status": "completed",
            "conclusion": "success",
        }
        steps = [
            {"name": name, "conclusion": "success"}
            for name in ("Installed tests", "Desktop and book")
        ]
        jobs = [
            {"name": "test", "conclusion": "success"},
            {"name": "portable", "conclusion": "success", "steps": steps},
        ]
        release.check_run(record, branch, run, jobs)
        for key, bad in {
            "event": "workflow_dispatch",
            "head_branch": "main",
            "head_sha": "other",
            "path": ".github/workflows/other.yml",
            "run_attempt": 2,
            "conclusion": "failure",
            "head_repository": {"full_name": "fork/manifoldx"},
        }.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                release.check_run(record, branch, run | {key: bad}, jobs)
        for incomplete in (jobs[:1], jobs[1:], [jobs[0], jobs[1] | {"steps": steps[:1]}]):
            with self.assertRaises(ValueError):
                release.check_run(record, branch, run, incomplete)

    def test_rehearsal(self):
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            version = "2.0.0rc2"
            base = f"manifold_gfx-{version}"
            meta = f"Name: manifold-gfx\nVersion: {version}\n".encode()
            Path("dist").mkdir()
            with tarfile.open(f"dist/{base}.tar.gz", "w:gz") as source:
                info = tarfile.TarInfo(f"{base}/PKG-INFO")
                info.size = len(meta)
                source.addfile(info, io.BytesIO(meta))

            def wheel(abi, metadata):
                tag = f"cp314-{abi}-manylinux_2_28_x86_64"
                path = Path(f"dist/{base}-{tag}.whl")
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr(f"{base}.dist-info/METADATA", metadata)
                    archive.writestr(f"{base}.dist-info/WHEEL", f"Tag: {tag}\n")
                return path

            wheel("cp314", meta)
            for bad in (meta.replace(b"rc2", b"rc3"), meta.replace(b"gfx", b"other")):
                wheel("cp314t", bad)
                with self.assertRaises(ValueError):
                    release.distributions(version)
            path = wheel("cp314t", meta)
            files = release.distributions(version)
            tag = f"v{version}"
            directory = Path("reviews") / tag
            directory.mkdir(parents=True)
            record = {"files": files, "approved": True, "commit": "built", "run": 42, "attempt": 1}
            review = directory / "review.md"
            review.write_text(f"```json\n{json.dumps(record)}\n```\n")
            existing = {name: digest for name, digest in files.items() if name != path.name}
            with (
                patch.dict(os.environ, GITHUB_REF_NAME=tag, GITHUB_SHA="tip", GITHUB_OUTPUT="out"),
                patch.object(
                    release.subprocess, "check_output", side_effect=["tip", "built", str(review)]
                ),
                patch.object(
                    release,
                    "api",
                    side_effect=[{"sha": "tip"}, {"object": {"sha": "tip"}}, {}, {"jobs": []}],
                ),
                patch.object(release, "check_run"),
                patch.object(release.subprocess, "run") as download,
                patch.object(release, "index", return_value=existing),
            ):
                release.prepare(version, "release/2.0")
                download.assert_called_once()
                self.assertEqual(Path("out").read_text(), "publish=1\n")
                self.assertEqual(list(Path("pending").iterdir()), [Path("pending") / path.name])
                self.assertEqual((Path("pending") / path.name).read_bytes(), path.read_bytes())
            with (
                patch.object(release, "project", return_value=(version, "release/2.0")),
                patch.object(release, "index", return_value=files),
            ):
                release.main("verify")
                path.write_bytes(path.read_bytes() + b"altered")
                with self.assertRaisesRegex(ValueError, "bytes changed"):
                    release.main("verify")
            review.write_text(review.read_text().replace("true", "false"))
            with self.assertRaisesRegex(ValueError, "not approved"):
                release.review(tag)

    def test_partial_retry(self):
        expected = {"a": "aaa", "b": "bbb"}
        self.assertEqual(release.missing(expected, {}), {"a", "b"})
        self.assertEqual(release.missing(expected, {"a": "aaa"}), {"b"})
        self.assertFalse(release.missing(expected, expected))
        for bad in ({"a": "changed"}, {"extra": "aaa"}):
            with self.assertRaises(ValueError):
                release.missing(expected, bad)

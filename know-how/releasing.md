# Publish manifold-gfx

when: preparing, reviewing or resuming a Python release

## Before the first tag

Restrict creation, updates and deletion of `v*` tags to repository admins.
Allow only those tags to deploy to the GitHub `pypi` environment. Verify
the project's [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
for this repository, workflow `release.yml`, environment `pypi`. Rehearse OIDC
separately on TestPyPI with its own registration and environment. The workflow
uses no stored publishing token. Keep the existing credential until its other
uses have been checked and retirement is authorized.

## Review and publish

1. Branch `release/X.Y` from green main. Set `project.version` in
   `pyproject.toml` to `X.Y.Z` or `X.Y.ZrcN`. Match Cargo.toml and Cargo.lock
   (`X.Y.Z` or `X.Y.Z-rc.N`). Run `python3 .github/release.py version`.
2. Push the branch. Wait for both `test` and `portable` in **Test**.
   Every Test run compares
   the chapter export with Chime Court, checks both games with Pyright and
   runs the offline tests on both installed wheels. Only a release branch
   push renders the full book and plays both games on each ABI. Check the
   chapter figures, menus, pause, replay and Keep It Up screenshots in
   the evidence archive.
3. An independent reviewer follows [constitutional review](constitutional-review.md)
   for all six articles. Download `candidate-N` and `evidence-N` from the same
   successful attempt. Check all three SHA-256 values against `candidate.json`
   and exercise those files. In `reviews/v<version>/review.md`, include the
   evidence and conclusions plus a single fenced `json` block containing that
   record, changing `approved` to `true` only on approval. The previous desktop
   archive review does not cover new wheels.
4. Commit just that review directly on the tested commit. Push and wait for
   green checks. The review identifies the parent build. Once the maintainer
   approves the release, a repository admin pushes the exact `v<version>` tag
   at this branch tip. That push starts publication automatically.
5. Confirm the PyPI hashes, both installed ABIs and the GitHub Release assets.
   Bring release changes back to main by PR.

## Recovery

Re-run **all jobs** of the original tag run after a partial upload. Preparation
compares PyPI names and SHA-256 values, stages only missing files and skips
publishing if complete. A conflicting file requires a new version. For a
mirror-only failure, re-run the failed job. It resumes the draft and preserves
matching assets. Never move a tag. An expired candidate, changed code or a
different build requires a fresh release branch run and independent review
before tagging.

Run the offline rejection tests with
`python3 -m unittest discover -s tests -p test_release.py -v`.

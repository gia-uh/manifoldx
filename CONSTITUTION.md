# ManifoldX Constitution

## Authority

**AUTH-1. Authority.** Creating, amending, deleting or restoring the root constitution requires the maintainer’s signature over the repository identity and the exact previous and proposed text digests. The candidate must be verified under previously established authority.

## Review

**REV-1. Admission.** Every change admitted to main must have a valid aegis attestation from a reviewer independent of its implementation. It must identify this repository, the pull request, the reviewed base, commit and tree, and explain why the candidate satisfies its own constitution. Missing evidence blocks admission.

**REL-1. Publication.** Before the repository’s release workflow uploads ManifoldX packages to PyPI or GitHub Releases, it must verify an independent aegis release attestation identifying the exact tag object, commit and complete package manifest. The workflow may upload only files with the attested names and digests.

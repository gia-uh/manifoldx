# Constitutional review

when: amending the constitution, admitting a PR or publishing a release

**AUTH-1.** Review the diff, run `make constitution` on a trusted machine and unlock the maintainer key. Commit the new text and approval signature together. The signature covers this repository and the previous and proposed text digests.

After committing an amendment, fetch the target branch and run `make constitution-check CONSTITUTION_SIGNERS=/path/to/trusted/maintainer.allowed_signers`. Use the public signer file previously established by the maintainer. If the base text changes before merge, review the new diff and sign the transition again.

**REV-1.** An independent aegis reviewer checks the final PR against its constitution, reproduces the relevant permitted and failing cases and records the reason for the verdict. Use the session's native `attest` tool with alias `manifoldx-admission`, repository checkout and PR number. Post the signed result as a single JSON comment starting with `{"attestation":`, with the parsed document under `attestation` and the detached SSH signature under `signature`. GitHub checks the signature, reviewer, verdict, base, head and tree using the verifier on main. Once the required `aegis/constitution` check and normal CI pass, merge the reviewed head through the PR. Refresh the review if the candidate changes or the receipt expires before merge.

**REL-1.** The tag workflow builds and tests the packages as usual. The reviewer downloads its `release-artifacts`, checks the expected distributions and hashes the output of `python3 scripts/constitution/gate.py manifest dist`. Use the session's `attest` tool with `manifoldx-publication` and the tag. The signed note is JSON with integer `run` and `artifact` IDs, `manifest_sha256` and a written `reason`. Post the same envelope format as a GitHub commit comment on the tagged commit. Re-run the failed publish job. It verifies the tag, receipt and downloaded packages before the existing PyPI and GitHub upload steps.

Run `make constitution-test` to exercise the verifier. These controls cover the repository's merge and release workflows. Repository administrators and the existing publishing credentials retain their platform permissions.

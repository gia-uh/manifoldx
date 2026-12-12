# Constitutional review

when: amending the constitution, admitting a PR or publishing a release

**AUTH-1.** Review the diff, run `make constitution` on a trusted machine and unlock the maintainer key. Commit the new text and approval signature together. The signature covers this repository and the previous and proposed text digests.

After committing an amendment, fetch the target branch and run `make constitution-check CONSTITUTION_SIGNERS=/path/to/trusted/maintainer.allowed_signers`. Use the public signer file previously established by the maintainer. If the base text changes before merge, review the new diff and sign the transition again.

**REV-1.** An independent aegis reviewer checks the final PR against its constitution, reproduces the relevant permitted and failing cases and records the reason for the verdict. Use the session's native `attest` tool with alias `manifoldx-admission`, repository checkout and PR number. Post the signed result as a single JSON comment starting with `{"attestation":`, with the parsed document under `attestation` and the detached SSH signature under `signature`. GitHub checks the signature, reviewer, verdict, base, head and tree using the verifier on main. Once the required `aegis/constitution` check and normal CI pass, merge the reviewed head through the PR. Refresh the review if the candidate changes or the receipt expires before merge.

**REL-1.** Publication is dormant during the 1.0 rebuild. Before enabling uploads, restore and verify the tag, commit, package manifest and signed independent release attestation checks from the archived release workflow.

For design changes, review the active package and active runtime. The archived implementation in legacy/ is historical evidence. When the relevant capability exists, exercise the article through its public entry point:

- **CONT-1.** Build and install the engine without domain packages. Inspect the distribution and runtime dependencies.
- **RENDER-1.** Block a simulation system and verify that the render thread keeps presenting complete frames.
- **PY-1.** Block a Python handler and observe the Rust scheduler advancing.
- **EXEC-1.** Check the target used by each declaration and reject unsupported code before execution.
- **ECS-1.** Observe a stable snapshot and complete batches. Reverse completion order and check registration-order application.
- **SCHED-1.** Exercise independent rates and concurrent ready systems with and without dependencies.

Run `make constitution-test` to exercise the verifier. These controls cover the repository's merge and release workflows. Repository administrators and the existing publishing credentials retain their platform permissions.

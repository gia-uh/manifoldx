# Constitutional review

when: signing an amendment, reviewing a merge candidate or publishing attested packages

Read the root constitution at the proposed revision. The founding transition is from an absent file. The signed authority chain and independent deployment of this checker establish trust before admission. Treat a missing observation as an unresolved verdict.

## AUTH-1. Amend the text

On a trusted machine, fetch the base and review the exact old and new document. Run `make constitution CONSTITUTION_KEY=/path/to/encrypted-key`. OpenSSH prompts locally. Commit the text (or its deletion) and `.constitution/approval.sig` together. The signature covers the repository, old digest and new digest. Each PR carries one transition from its current base to its final text. Re-sign if either digest changes. Store only public signing material and receipts in git. An administrator independently pins the founder's public signers file at deployment. The PR cannot supply a replacement. For an aegis key rotation, the maintainer signs the new allowed-signers file under `constitution-authority`; admit the rotation with the prior server key.

Use `make constitution-check CONSTITUTION_SIGNERS=/trusted/maintainer.allowed_signers` on committed edits, and `make constitution-test` for the cryptographic regression suite. Run `make constitution-hooks` in a fresh clone to install the pre-push regression checks. The remote integration rule is authoritative.

## REV-1. Review and admission

The PR author lists relevant article IDs, a permitted case and a deliberate violation, including the precise edit, verifier, expected rejection and evidence. Explain an empty relevance list. The reviewer independently checks that list and the candidate's own constitution, reproduces the relevant cases, and links results. Changes to checkers, discovery or the measured population make the affected article relevant. Identify all participating agents; an independent reviewer cannot have contributed in another session.

A reviewer with verified journal provenance runs `aegis attest manifoldx-admission --cwd CHECKOUT --pr NUMBER --note REASON --out review.json`. Both aliases require the reviewer preset and independent session. An external or human commit whose author is unknown to this aegis needs a verifiable authorship route before admission. Never manufacture a journal entry for it.

Post a PR comment whose body is one JSON object with the parsed signed document as `attestation` and the complete detached OpenSSH signature as a string under `signature`. This transport does not change the subject. From the separately deployed trusted operator checkout, run `python3 scripts/constitution/admit.py --pr NUMBER --comment ID --maintainer /trusted/maintainer.allowed_signers` to validate. The integrator runs the same command with `--merge` using its installation credential. It requires the base to be an ancestor of the head. Changed candidates, stale bases, failed checks and expired receipts require fresh evidence.

Protect the target with a PR requirement and strict CI checks without exemptions. A separate restriction permits only the integrator App to update the target, through PRs. Prevent force pushes and deletion. Keep administration and App credentials out of author sessions and candidate jobs. Install the trusted verifier and both aliases from an inspected revision outside candidate trees. Review changes to the verifier before installing them.

## REL-1. Review and publication

The tag workflow tests once and retains the exact packages in the release-artifacts artifact. The release reviewer checks repository, tag object, commit, completed build run, artifact ID, expected ABI inventory, tests, installation reports and package hashes. Run `python3 scripts/constitution/gate.py manifest dist` on the downloaded files. Hash the entire output, newline included. Pass a JSON note with numerical `run` and `artifact`, `manifest_sha256` and a written `reason` to `aegis attest manifoldx-publication --cwd CHECKOUT --tag VERSION_TAG --note JSON --out release.json`. Post the signed envelope to a comment in the repository.

Dispatch publish.yml on main with the tag, run, artifact and receipt comment IDs. The publisher downloads the package archive by ID, checks the tag and manifest again and validates existing inventories before uploading. The GitHub release includes the receipt and manifest. Each retry verifies the bytes already accepted by each destination. A conflicting filename stops publication. The release tag cannot be moved or deleted.

The pypi environment must restrict deployments to the protected main branch. Configure a project-scoped Trusted Publisher for manifold-gfx, this repository, publish.yml and that environment. Retire repository-wide publication credentials at cutover. Restrict GitHub release writers and validate their effective permissions independently: a workflow alone cannot deny a release API call by another account authorized to write repository contents.

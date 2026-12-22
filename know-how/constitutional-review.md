# Constitutional review

when: reviewing a pull request or preparing a release

Ask an agent who did not implement the change to review it against [CONSTITUTION.md](../CONSTITUTION.md).

- Before merging a PR, review the final diff against the applicable articles. Commit the review to `reviews/<pr-number>/review.md` on the PR branch.
- Before tagging a release, review the full candidate against every article. Commit the review to `reviews/vX.Y.Z/review.md` on the release branch.

Explain the conclusion in plain Markdown. Include the evidence, any gaps and any violations. Resolve violations before merging or tagging. If the candidate changes, update the review.

## Evidence

Exercise the active engine through its public API. If a capability is missing, say so. Code in `legacy/` is for reference only.

- **CONT-1.** Build and install the engine without domain packages. Inspect the distribution and runtime dependencies.
- **RENDER-1.** Block a simulation system and verify that the render thread keeps presenting complete frames.
- **PY-1.** Block a Python handler and observe the Rust scheduler advancing.
- **EXEC-1.** Check the target used by each declaration and reject unsupported code before execution.
- **ECS-1.** Observe a stable snapshot and complete batches. Reverse completion order and check registration-order application.
- **SCHED-1.** Exercise independent rates and concurrent ready systems with and without dependencies.

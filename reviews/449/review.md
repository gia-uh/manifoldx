# Independent constitutional review of PR 449

I approve the Chime Court candidate for manual preview. I found no violation
in the diff from `ddde6a14a0608e318ad0055d8e5a7feeac3902a7` through
`ba33f87f3b52ab10b88a1f9976b149a422e7f45b`. This review covers issue 448.
Release approval remains pending.

## Candidate and chapter

Both jobs in [run 51444971012](https://github.com/gia-uh/manifoldx/actions/runs/51444971012)
passed. The merge commit has the reviewed head as its second parent and
the same tree as that head. I checked the artifact digests against GitHub
and the three distributions against the candidate manifest. The two wheels
in the preview ZIP match the CI wheels byte for byte. The preview ZIP has
SHA-256 `5af9272a2a3c3ae322beecefe17a220a942b5f896baf50565e66da418998a6ca`.

I ran Scriptorium tangle directly on the agreed chapter and the PR chapter.
Each yielded one 193-line program, identical to the tracked and packaged
example, SHA-256 `4e8cf8b00371be17e6d1701d8e123e8edfa7b3fb250de3cdb15e40dfcc8c8b15`.
I checked all four web illustrations against their sources, the PDF against
CI evidence and the chapter's predictions against installed play.

## Constitutional checks

- **CONT-1.** The application owns the court, controls, scores and rules.
  The wheels contain the engine, type information, license and package
  metadata. Both installed offline without dependencies in fresh CPython
  3.14 environments. I verified the GIL state after import and reran all
  64 tests on each ABI with an empty executable search path.
- **RENDER-1.** The render thread reads a complete frame through ArcSwap.
  I inspected the desktop driver, discrete Vulkan logs and sample captures.
  Both Keep It Up runs reported 254 window updates in 250 ms with the
  system worker stopped. The driver also checked that the pixels stayed
  fixed and motion resumed.
- **PY-1.** Rust sends event payloads to a queue. Python dispatches copies
  independently. The blocked-listener test let another listener enqueue an
  event, advanced the simulation and closed the scene while the first
  listener remained blocked.
- **EXEC-1.** The compiler resolves declarations before startup. Cranelift
  compiles the systems, contact and event reactions and UI. Installed tests
  rejected unsupported calls, bindings, constructors and invalid bounce
  targets. The CI type checks passed on both ABIs. This change introduces
  no compute kernel declarations.
- **ECS-1.** Workers read snapshots and return private batches. CI reversed
  completion delivery and verified registration order for writes and
  structural changes. Installed tests covered failed batches, stale handles,
  dependent reads and restarts. Two simultaneous contacts preserved the
  resolved rail normal when the second reaction redirected velocity.
- **SCHED-1.** The scheduler dispatches ready jobs to native workers.
  CI held a completion while the faster clock crossed three more deadlines.
  On each wheel I ran a separate 90 Hz counter with two 30 Hz readers.
  At all 300 shared deadlines the independent reader saw the prior count,
  the dependent reader saw the increment and the tones arrived in order.

## Play and limits

On both wheels I paused after 119 motion steps, held Right through 240
paused steps and resumed with it still down. The paddle stayed put. At
step 120 the 58-step shot returned only in normal mode. Both rules accepted
62 and 80 steps. With 80 steps the first chime sounded at step 200 and
only the active record advanced. At the strict boundary, 100 steps can
miss because the computed absolute offset slightly exceeds one. The
approved program compares floating-point values directly.

The corner regression stayed inside the court after tick 978. Installed
tests covered loss, restart, the score plus remaining rack invariant,
and wins in both modes with the final note at 780 Hz. The desktop evidence
covered keyboard and pointer input, pause, resize, restart, loss, normal
window close and reopening with separate records. The native extension
hashes in those logs matched my installations. I remeasured both 48 kHz
monitor recordings. Each contained a 220 Hz return for 59.8 ms and a
360 Hz chime for 119.8 ms, starting 665 ms apart.

I reviewed existing GPU captures and logs. I verified victory by native
stepping. Physical speaker output and human play on the destination
machine remain untested here. Reassess the review if the candidate changes.

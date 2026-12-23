# Independent constitutional review of PR 443

I found no constitutional violation in the engine changes from
`f8c1050f72e2f52396e5a4ab757891962cb0db33` through
`761980569ffd522d1793f086862a03b8fdda641e`. I approve this engine slice
for manual play. Keep the PR open for the laptop check and the deferred
chapter. Review the final diff again when the candidate changes.

## Checks against issue 442

I reran formatting, the six locked release-mode Rust tests and all 26
installed Python tests on each CPython 3.14 ABI. Pyright 1.1.414 passed
on the extracted example and the type assertions. The [PR check](https://github.com/gia-uh/manifoldx/actions/runs/51189087652)
passed on the reviewed commit.

- **CONT-1.** The 98-line script in the checkout and candidate matches SHA-256
  `5e2e8d43382433d50f3072d9473b628f31a6ded5f992c29c9ec1010b9cc57af0`.
  It owns the rules, types, controls and scene. The source distribution
  rebuild contained only engine sources and package files. Both offline
  installs ran with an empty executable search path and no domain packages.
- **RENDER-1.** Redraw loads one complete snapshot through ArcSwap. The
  simulation owner runs on another thread. I inspected the desktop test,
  both Vulkan logs and eight X11 captures. The driver stopped the sole
  system worker after motion began. Window updates continued with identical
  pixels and motion resumed on detach.
- **PY-1.** Native code queues payloads. Python drains them on a separate
  thread and constructs a copy per listener. In the blocked-handler test,
  a second listener sent another event, a second step committed it and
  the scene closed before the first listener returned.
- **EXEC-1.** The frontend resolves captured objects and types before
  startup. Rust validates the plan and compiles systems and reactions
  with Cranelift. Tests reject unsupported Python even in dead branches.
  Short-circuit tests skip invalid dynamic bounds only when the right
  operand is unnecessary. Invalid literal bounds still fail at startup.
- **ECS-1.** Each native call writes private lanes. The owner applies
  dirty slots and dispatches reactions from committed state. Reverse
  delivery left the second batch invisible until the first committed.
  An invalid dynamic clamp discarded the invocation's earlier write.
- **SCHED-1.** Native tests held a completion across independent deadlines.
  I also ran three systems on a separate counter scene on both wheels.
  A 12 Hz increment and a 4 Hz independent reader shared the old count.
  A 4 Hz reader declared after both saw the new count. All 600 steps
  matched, with 200 paired reads and three native workers.

## Play evidence and limits

The CPU tests run the example setup and use `Engine.step`. They covered
a graze, reset, both walls and 20 hits over 4,000 ticks. Full-program
evidence comes from the recorded hardware runs of the unchanged file
through `Engine.run`. I verified those runs from artifacts, without
repeating the GPU session. They cover Linux X11 and Vulkan only.
The [candidate review](../v1.0.0rc1/review.md) identifies the binaries
and details the platform and API limits.

## Independent chapter review of 606c408

I approve chapter 1. The first return connects the player's input to
the 120 Hz native system, the same-step reaction and the queued Python
report. The PDF and web listings follow that sequence. The explanation
of independent rendering agrees with RC1. The engine is unchanged and
I found no constitutional violation.

The chapter passed `scriptorium tangle book/chapters/01-introduction.md -d examples --test`.
The example matches the RC1 archive byte for byte. Six RC1 `Engine.step`
replays of the web listings confirmed the table, the landing on motion
step 103 and the minimum taps of 12 steps originally and 18 in the exercise.

This closes the chapter deferral. I relied on the author's desktop run
for GPU evidence. Manual laptop play remains unconfirmed.

## Independent editorial review of aded248..5332ca1

I approve the rewrite. The opening defines a game as a simulation the
player can influence. The photograph explains why position alone cannot
predict motion. The first return then connects state, systems, reactions
and deferred reporting without instructional hooks or rhetorical questions.

I checked PDF pages 3–9, including all six listings and both tables.
The Scriptorium tangle test passed for the exact 98-line archive example.
Five RC1 CPU replays with `Engine.step` confirmed the printed measurements,
the return on step 103 and the minimum moves of 12 and 18 steps. The
17-step move scores only under the original rule. The engine is unchanged.
I found no constitutional violation and relied on the prior GPU evidence.

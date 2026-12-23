# Independent constitutional review of PR #447

I approve `f4c492f` for issue #446. The diff from `752d13c` changes only
`know-how/building-a-playable-chapter.md`. I found no constitutional
violations or gaps in the requested guidance.

## What the reader can predict

Two photographs can show the ball in the same place while it travels in
opposite directions. Resuming play exposes the missing information.
The paddle on ice tests whether the reader can apply that reasoning to
a different object. With the key released, two paddles at the same
position can slide in different directions, so the simulation needs to
remember their motion. The guide asks reviewers to follow the argument
with listings covered, then check its predictions against play.

## Reader pathway and Scriptorium

I checked GitHub's rendered Markdown at the candidate commit. The link
in AGENTS.md leads to the chapter procedure. Step 4 links to “Writing
the chapter”, followed by “Reviewing the prose”. After replacing the
new link with the original wording, all six steps match the base.
Named fragments, references, single-file export, tangling the Markdown,
checking the recovered program through play and reading both web and
PDF editions remain intact.

## Constitutional scope

The game rules remain application examples (CONT-1). Showing the same
gap twice while sounding one note illustrates how presentation can
sample a complete state repeatedly (RENDER-1). It makes no claim that
the renderer runs simulation systems or waits for them.

The patch changes no Python callbacks (PY-1), execution targets (EXEC-1),
system snapshots or command batches (ECS-1), or scheduling (SCHED-1).
No engine or chapter changed. I reviewed the guidance without running
the game or rebuilding the book. Runtime conformance remains untested
by this review.

# Build a playable chapter

when: designing, implementing, writing or reviewing a ManifoldX book chapter

Keep one chapter on one PR from game design through the playable example and its published-form narrative.

1. Choose a small game, minigame or self-contained piece of a game for this chapter. Describe what the player does, what they see and which engine concepts the experience teaches. Each chapter can start from a different game.
2. Agree on the complete Python program and its semantics with the maintainer. Walk through a representative play sequence and settle what each relevant call, system or event means. Keep the chapter short enough that a reader can understand the entire program. If a small game takes pages of setup, revisit its scope or the public API before implementing it.
3. Put the agreed program in one runnable Python file. Use it as the acceptance example. Implement the engine capabilities it exercises, recovering pieces from legacy/ where appropriate. Play it through the public Python entry point. Bring any needed change to the agreed semantics back for discussion.
4. Once the game works, [write the explanation](#writing-the-chapter) around that exact program in Scriptorium. Introduce each piece where the player can observe its effect. Use named Python fragments (`name=...`) as literate macros and assemble them with `<<fragment>>` references in an `export=...` block targeting the chapter’s single Python file. From then on, edit the Scriptorium source and regenerate the script.
5. From the repository root, tangle the chapter Markdown directly. For chapter 1 run `scriptorium tangle book/chapters/01-introduction.md -d examples`. Confirm that it reports the expected file. The current CLI reads a YAML input as text and can succeed with zero exports. Compare the recovered script with the agreed working file, run the tangled script itself, and reproduce the play sequence. Render the chapter in the web and PDF editions and read the prose and listings in order. Include the runnable example, observed behavior and book evidence in the PR.
6. Keep the chapter PR open until the engine, recovered program and rendered chapter agree. Merge through the PR after independent review and CI pass.

## Writing the chapter

Write in English, in the classic style of Patrick Henry Winston and Steven Pinker. Treat the reader as a colleague who knows Python and is learning how interactive worlds work. Describe what happens in declarative prose. Reserve imperatives for procedures and questions for problems the reader has reason to pursue.

**Choose a problem that outlives the game.** Before drafting, name a decision the reader should be able to make in another simulation. Open with a familiar situation that makes the decision matter. A visitor on a staircase turns to look back at the entrance. A film of the ascent can show only the view the camera recorded. A model of the building lets us construct the view the visitor wants. A game gives us a small world in which to study that distinction.

**Give the reader a reason to need each concept.** A list of the fields of a ball tells us what one programmer chose to store. The following passage shows how to make the choice.

> Suppose we stop a game just before the ball reaches the paddle and resume it tomorrow. A photograph would tell us where to put the ball. It would leave us guessing which way to send it. We could replay the game from the first serve if we had recorded every input and the simulation were deterministic. Yet to continue the ball's motion until the next collision, all we need is its present position and velocity.
>
> The **state** of a simulation is the information about the present that, together with the rules and future inputs, determines what happens next.

**Let the argument determine the order of the listings.** Explain the choice a fragment implements and trace a consequence the reader can check. The code already says which field receives a value. The prose can explain why a paddle that stops as soon as the key is released can dispense with a stored velocity, and why a paddle that slides on ice needs one. Use the same names in the prose, figures and program. A caption should point out the evidence in the picture.

**Explain architecture through behavior.** If the display shows the same frame twice after a brick breaks, the gap should appear twice and the note should sound once. The distinction between sampling state and delivering events now explains something the reader can see and hear. Introduce the engine mechanisms that account for it.

Close by returning to the opening problem or varying one assumption. A reader who can predict what the change will do and explain why has learned something useful beyond this game.

## Reviewing the prose

Read the rendered chapter once with the listings covered. If it falls apart into play-by-play commentary, instructions or isolated definitions, rebuild the argument before polishing sentences. Restore the listings and check each prediction against the game. Keep build history and review notes outside the narrative.

# Build a playable chapter

when: designing, implementing, writing or reviewing a ManifoldX book chapter

Keep one chapter on one PR from game design through the playable example and its published-form narrative.

1. Choose a small game, minigame or self-contained piece of a game for this chapter. Describe what the player does, what they see and which engine concepts the experience teaches. Each chapter can start from a different game.
2. Agree on the complete Python program and its semantics with the maintainer. Walk through a representative play sequence and settle what each relevant call, system or event means. Keep the chapter short enough that a reader can understand the entire program. If a small game takes pages of setup, revisit its scope or the public API before implementing it.
3. Put the agreed program in one runnable Python file. Use it as the acceptance example. Implement the engine capabilities it exercises, recovering pieces from legacy/ where appropriate. Play it through the public Python entry point. Bring any needed change to the agreed semantics back for discussion.
4. Once the game works, write the chapter around that exact program in Scriptorium. Introduce each piece where the player can observe its effect. Use named Python fragments (`name=...`) as literate macros and assemble them with `<<fragment>>` references in an `export=...` block targeting the chapter’s single Python file. From then on, edit the Scriptorium source and regenerate the script.
5. From the repository root, tangle the chapter Markdown directly. For chapter 1 run `scriptorium tangle book/chapters/01-introduction.md -d examples`. Confirm that it reports the expected file. The current CLI reads a YAML input as text and can succeed with zero exports. Compare the recovered script with the agreed working file, run the tangled script itself, and reproduce the play sequence. Render the chapter in the web and PDF editions and read the prose and listings in order. Include the runnable example, observed behavior and book evidence in the PR.
6. Keep the chapter PR open until the engine, recovered program and rendered chapter agree. Merge through the PR after independent review and CI pass.

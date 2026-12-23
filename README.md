# ManifoldX

ManifoldX 1.0 is in development. The [constitution](CONSTITUTION.md) governs changes and publication. The [book](book/building-interactive-virtual-worlds.pdf) opens with [Chime Court](book/chapters/01-introduction.md).

## Play Chime Court

Use Linux x86-64, CPython 3.14 or 3.14t, X11 and a Vulkan driver. From
the repository root, install the matching candidate wheel in a fresh
environment. Put the wheel in `wheels/` first.

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-index --find-links wheels "manifold-gfx==1.0.0rc2"
.venv/bin/python -I examples/chime_court.py
```

Press Enter to play. Hold Right for about two thirds of a second to meet
the first serve. Use Left and Right to aim, and Escape to pause or resume.
On the main menu, press Tab and then Space to toggle strict returns. Close the window
to save both records in `~/.chime-court.json`.

The [script](examples/chime_court.py) ships separately from the wheel.
To recover it from the chapter with Scriptorium, run
`scriptorium tangle book/chapters/01-introduction.md -d examples`.

## Install a published candidate

Once the candidate is published, download the script from the matching
tag. In a fresh Python environment on Linux x86-64 with glibc 2.28 or later,
run these commands in the directory containing the script.

```bash
python -m pip install --only-binary=:all: "manifold-gfx==1.0.0rc2"
python -I chime_court.py
```

See the [release procedure](know-how/releasing.md) for review and recovery.

## Play Keep It Up from the original Linux x86_64 archive

Use uv, CPython 3.14 (standard or free-threaded) and a graphical session with a Vulkan driver.
Extract the original archive (glibc 2.39 or later) and run [Keep It Up](examples/keep_it_up.py) inside `manifoldx-1.0.0rc1/`.
uv may download Python on first use. The wheel needs no compiler.

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-index --find-links wheels "manifold-gfx==1.0.0rc1"
.venv/bin/python -I keep_it_up.py
```

Press Space to serve, move with the arrow keys and watch the terminal for the
score. After a miss, press Space again. Close the window to quit.

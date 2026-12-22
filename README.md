# ManifoldX

ManifoldX 1.0 is in development. The [constitution](CONSTITUTION.md) governs changes and publication. See the [book prospectus](book/) for the planned chapters.

## Try the Linux x86_64 candidate

Use uv, CPython 3.14 (standard or free-threaded) and a graphical session with a Vulkan driver.
Extract the candidate archive and run these commands inside `manifoldx-1.0.0rc1/`.
uv may download Python on first use. The wheel needs no compiler.

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-index --find-links wheels "manifold-gfx==1.0.0rc1"
.venv/bin/python -I keep_it_up.py
```

Press Space to serve, move with the arrow keys and watch the terminal for the
score. After a miss, press Space again. Close the window to quit.

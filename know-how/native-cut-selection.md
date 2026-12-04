---
when: rerunning or reviewing the native quadtree cut selection, comparing it with the Python streamer, or extending it to the drawn set, builds and uploads
triggers: ["cut selection", "quadtree", "streaming", "native cut", "lod", "differential", "cut"]
---

# Native quadtree cut selection

## What it is

A cut is the candidate set of quadtree nodes covering the existing tree.
Terminal nodes can be at any level. The selector splits a node into its
existing children when the node is within the far plane and
`error * focal / distance > tau`. It merges all existing siblings when
their parent's error in pixels is at or below `tau / merge`.

The input is an immutable tree with 0–31 levels, a positive cell size,
an integer origin in cells, existing keys per level, and one non-negative
geometric error per level. Supply ancestors for every node and leave
holes absent. The camera height is signed and uses the Python distance
to the node's square at zero elevation. Terrain elevations can come
from any range. The caller derives existence and geometric error before
initialization. A selection accepts a finite camera, vertical FOV in
`(0, 180)` degrees, positive viewport and tau, and `merge >= 1`.

`manifoldx._core_native._CutSelector.select` returns the complete candidate
cut as native-endian `uint32` triples `(level, a, b)`, in key order.
The oracle compares against the Python streamer's internal `_cut`.
In production, `QuadStreamer._select` turns either selector's cut into
the same far-filtered, nearest-first list for the drawn-set planner.
Python is the default. An application can pass `native_cut_keys`, a
callback returning the flat `uint64` keys `(a << 32) | b` grouped by level
and their level offsets. The callback runs only with a budget-capable
native extension. It must describe the same immutable tree as `exists`;
`error` must be immutable for the life of the streamer.

## The budget

`select(..., budget_ms=...)` carries the Python streamer's `refine_ms` slice
across frames without changing the rules. The first call of a selector's life
is always unbudgeted, as the Python streamer refines its first frame to the
end. After that a call checks at least 16 nodes and then stops once the budget
is spent, keeping the rest of the pass's queue for the next call; `None` is
the unbudgeted fixed point. `last_checked` is how many nodes the call checked,
`pass_started` whether a pass is still open, and `budget_exhausted` whether the
budget, rather than a finished pass or a still camera, ended the call. The
order inside a pass is the same as Python's (nearest first), but ties are broken
by key order instead of Python's set order, so two budgeted selectors can pause
at different nodes. They still apply the same split/merge rules to the same
tree, and a budgeted pass checks each node once, exactly as an unbudgeted one.

## Running the differential

Build the native wheel first (`uv sync`), then:

```bash
uv run pytest tests/core/test_native_cut.py -v
uv run python benchmarks/spikes/cut_selection.py --rounds 5 --drive 60 --climb 30
```

The test compares the native cut with `QuadStreamer._select` itself, on the bare
object with a stub engine, frame by frame, over synthetic configurable
heightfields and the reproducible drive-map-drive sample. The script prints
node-key equality and per-selection CPU time.

On a checkout where building the renderer is too heavy, compile the same
binding without it: a scratch crate depends on `manifoldx-core` and `pyo3` and
includes `crates/manifoldx-python/src/cut.rs` by path, then set
`MANIFOLDX_CUT_SO=/path/to/lib_cut_spike.so`. The harness loads it when the installed extension lacks the selector.
The benchmark JSON records the loaded file path and SHA-256. In CI the wheel's extension is used.

## Reading the numbers

The script is an **offline microbenchmark**: one selection call per frame, no
builds, uploads, draw planning, GPU, workers or render. It does not measure a
player's frame, and it does not say what switching production would do. `rs`
wall includes the Python/native boundary and the returned node bytes; the
script's JSON also records the refinement loop's own time (`rust_internal_ms`)
so the boundary's share is visible. The run compares equal candidate keys at each camera. Python wall time
also includes preparing its nearest-first, far-filtered list when invalidated.
Native wall time includes packing the full cut into bytes. These timings
cover the two callable interfaces and their different return values.

## What remains in Python

1. the drawn set (`_plan`): parent fallback until replacements are built,
   incomplete child groups and crossfade, using the filtered, ordered
   selection from Python;
2. build scheduling and in-flight ordering by screen error;
3. uploads, texture-layer baking, cache eviction and retirement;
4. source-specific adapters that provide the tree's existence keys and
   per-level errors.

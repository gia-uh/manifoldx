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
Python's `_select` also returns a far-filtered, nearest-first list.
The Rust return value still needs that step before use by the drawn-set
planner. Production selection still runs in Python.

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

## What remains

Selection only is ported. Still on the Python side, in the order a migration
needs them:

1. the `refine_ms` budget that spreads one pass over frames;
2. the drawn set (`_plan`): parent fallback until replacements are built,
   incomplete child groups and crossfade, using the filtered, ordered
   selection from Python;
3. build scheduling and in-flight ordering by screen error;
4. uploads, texture-layer baking, cache eviction and retirement;
5. the pack adapter that turns terrain bounds, sample spacing and an elevation
   source into existence keys and per-level errors (Contravia supplies this);
6. switching `QuadStreamer` to the native selector, behind a gate that compares
   node keys on the live camera before the switch.

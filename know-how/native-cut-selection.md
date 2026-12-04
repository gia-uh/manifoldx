---
when: rerunning or reviewing the native quadtree cut selection, comparing it with the Python streamer, or extending it to the drawn set, builds and uploads
triggers: ["cut selection", "quadtree", "streaming", "native cut", "lod", "differential", "cut"]
---

# Native quadtree cut selection

## What it is

A streamed heightfield is a quadtree of square nodes. The **cut** is the set of
nodes a camera draws: they tile the tree's existing content, each cell under
exactly one node. `manifoldx_core::streaming::cut` decides that cut in Rust with
the same two rules and the same hysteresis as
`manifoldx.streaming.QuadStreamer._select`:

- a node splits into its existing children while `error * focal / distance` is
  above `tau` pixels;
- four siblings merge into their parent only once the parent's error is at or
  below `tau / merge` pixels.

The tree is data: `levels`, `cell`, `origin`, the keys of the existing nodes at
each level, and one error per level. Nothing in the core knows about Cuba, OSM,
a DEM, a file format or a game. The binding is `_core_native._CutSelector`; the
production `QuadStreamer` still runs its Python selector, so this is a
candidate, not the frame path.

## Running the differential

Build the native wheel first (`uv sync`, or `make native-build`), then:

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
`MANIFOLDX_CUT_SO=/path/to/lib_cut_spike.so`. The harness falls back to it, so
the differential still runs. In CI the wheel's extension is used.

## Reading the numbers

The script is an **offline microbenchmark**: one selection call per frame, no
builds, uploads, draw planning, GPU, workers or render. It does not measure a
player's frame, and it does not say what switching production would do. `rs`
wall includes the Python/native boundary and the returned node bytes; the
script's JSON also records the refinement loop's own time (`rust_internal_ms`)
so the boundary's share is visible. Both selectors run the same cameras with
the same tree and the same previous cut chain; a small camera move that does
not pass the `move` threshold starts no pass on either side, so the comparison
is equal work.

## What remains

Selection only is ported. Still on the Python side, in the order a migration
needs them:

1. the `refine_ms` budget that spreads one pass over frames;
2. the drawn set (`_plan`): parent fallback until replacements are built,
   incomplete child groups, crossfade, and the far-plane filter;
3. build scheduling and in-flight ordering by screen error;
4. uploads, texture-layer baking, cache eviction and retirement;
5. the pack adapter that turns terrain bounds, sample spacing and an elevation
   source into existence keys and per-level errors (Contravia supplies this);
6. switching `QuadStreamer` to the native selector, behind a gate that compares
   node keys on the live camera before the switch.

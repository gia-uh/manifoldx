# Appendix E. Terrain residency and quadtree refinement {#appendix-e .unnumbered}

A camera can request more detail before the renderer has the meshes to draw it. The streaming implementation therefore has two questions to answer on every move: which cells should eventually cover this view, and which available cells can cover it now?

**Address and selection.** A fixed-grid `Streamer` follows a focus through cells. In `QuadStreamer`, a node is identified by its level and two grid coordinates. A level-L node spans 2^L base cells on each side. Its builder returns geometry relative to the node corner. The selector estimates projected error from geometric error, focal length and distance. Separate split and merge thresholds keep a small camera movement near the threshold from repeatedly switching levels.

**Build and upload.** Selecting children puts work in a queue. Workers build geometry, and the renderer admits uploads within a per-frame byte budget. The refinement walk has its own time budget. Increasing builder concurrency can fill the upload queue faster while leaving the visible transition just as late. Inspect both queues before changing either budget.

**Coverage and retirement.** A drawable parent gives way when its existing children are uploaded or covered by their descendants. Cached coarse geometry can serve a return trip. Root fallback and the optional crossfade affect what the player sees while coverage changes. To diagnose a hole, record the requested cut, ready nodes and drawn coverage for the same frame. To diagnose overlapping coast surfaces, inspect the source layers as well: complete quadtree coverage alone cannot fix two surfaces authored in the same place.

Source landmarks: `src/manifoldx/streaming.py`, `crates/manifoldx-core/src/streaming/`, `examples/quad_streaming.py` and `tests/test_quad_streaming.py`.

# demos/ — end-to-end showcases

Game-like / sim-like experiences that combine **many** systems at once
(rendering, physics, procedural generation, streaming, ...). These exist to
**show off** the engine — expect more code, and sometimes multiple files or
bundled assets per demo.

For minimal, one-feature examples, see [`../examples/`](../examples).

Current demos:

| Demo | What it shows |
| --- | --- |
| `terrain_stream.py` | Infinite procedural terrain flyby: `fields` + shader fog + patches generated in a worker process (`submit_process`) and streamed into a recycled slot pool |
| `labyrinth_fps.py` | First-person maze crawl with a shadow-casting flashlight (input + spot lights + spot shadows) |
| `sun_earth_moon.py` | Textured Earth/Moon orbiting a sun (textured PBR + orbital motion; bundled NASA imagery) |
| `smoke.py` | Volumetric Perlin-FBM smoke with camera motion (direct volume rendering) |

Run one:

```bash
uv run python demos/<name>.py                                   # interactive
uv run python demos/<name>.py --render --duration 8 --output /tmp/<name>.mp4
```

## Native road engineering

The standalone Rust demo builds a procedural five-by-five city, a divided
highway with loop branches, an elevated crossing and a bored hill. It uses
the production ManifoldX native desktop and offscreen renderer.

```bash
cargo build --locked --release -p manifoldx-render --bin road-engineering
target/release/road-engineering
target/release/road-engineering --check
target/release/road-engineering --capture /tmp/road-captures
cargo test --locked --release -p manifoldx-render --bin road-engineering
```

The desktop keys 1 through 5 choose the overhead, bridge, ramp, portal and
tunnel views. WASD moves the free camera, Q/E lowers/raises it, the arrow
keys look around, Shift speeds up movement and Escape exits. The camera has
no collision response. The capture command writes PPM images and compares
two GPU framebuffer readbacks per view. The optional `--desktop-check`
presents three frames and exits. `--remove-face` and `--seal-portal` both
return exit status 2 when the checks reject the faulty fixture.

Applications can depend on `manifoldx-core` and use the public
`road_terrain` module without a renderer. `RoadGraph` interpolates width
and elevation over caller-supplied station edges with shared graph nodes.
The caller samples the graph on a `Lattice` and chooses which bands are
solid and which surface ID each side carries. Output `Face` indices
reference one common position array. Supply the complete occupancy array
to each chunk so the extractor can distinguish a real wall from a tile
edge. Concatenate a nonoverlapping partition and audit the result before
uploading or splitting vertices for flat shading.

This mesher handles conforming rectangular station grids with strictly
increasing elevations at each column and common levels across the grid.
Use solid bands for retaining fill and occupied upper bands for decks or
terrain over a bore. The extractor caps all external terrain faces.
The fixed triangulation of shared faces precludes T-junctions and
intersections between cell interiors in this representation. Edge- or
vertex-only solid contacts can still form nonmanifold shells, which the
combined-shell audit rejects. The audit is intended for canonical
lattice indices. Curved footprints are sampled at the chosen grid spacing.
The demo alternates full-resolution tiles with coarse bare terrain tiles.
`shell_coarse_terrain` simplifies eligible 2×2 patches, keeping every
perimeter vertex and all engineered bands. Independently resampled station
grids and arbitrary polygonal bores are outside this geometry contract.

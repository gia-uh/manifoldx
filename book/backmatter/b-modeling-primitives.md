# Appendix B. Catalog of modeling primitives {#appendix-b .unnumbered}

The constructors below belong to `manifoldx.modeling`. A modeling mesh carries positions and indexed triangular faces. The catalog describes how those arrays are built, so an author can predict which vertices two faces share, where a seam can appear and how tessellation affects cost.

| Constructor | Construction and topology |
| --- | --- |
| `box(width, height, depth)` | Eight shared corners centered on the origin. Six quads split into twelve triangles. The optional size sets all three dimensions. |
| `box_between(a, b)` | Takes the coordinate-wise bounds of two opposite corners, builds the corresponding box and translates it to their midpoint. |
| `plane(width, depth, segments)` | Grid on XZ at y = 0. With n segments per side it has (n+1)² vertices and 2n² triangles. |
| `pyramid(base=…, height=…)` | A square base split into two triangles and four triangular sides meeting at one apex. Centered on its bounding box. |
| `icosphere(subdivisions, radius)` | Starts with twenty triangles, splits each into four per subdivision, shares edge midpoints and projects vertices to the radius. |
| `sphere(radius=…)` | Calls the icosphere constructor at its default subdivision level. |
| `cylinder(radius, height, segments)` | Two rings around the Y axis and a center for each cap. Each segment contributes two side and two cap triangles. |
| `torus(major, minor, …)` | Samples two periodic angles. Indices wrap in both directions. Each pair of angular segments contributes two triangles. |
| `sweep_profile(path, profile, …)` | Transports a polygonal cross section between path stations, joins successive rings, and optionally triangulates the caps. |

**Implicit primitives.** `SDF.sphere`, `SDF.ellipsoid` and `SDF.capsule` describe fields sampled at positions. Their shape parameters define the field before any triangles exist. Extracting a surface introduces a separate resolution choice through `SDF.surface(cell_size=…)`. This explains why changing the tessellation of an icosphere and changing the cell size of an implicit sphere produce different meshes.

Source landmarks: `src/manifoldx/modeling/primitives.py`, `mesh.py` and `sdf.py` in the same directory.

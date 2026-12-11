# The GPU pipeline and rasterization

A triangle disappears when the camera moves, and a checkerboard floor shimmers in the distance. The two artifacts can look like defects in the same asset while originating at different stages of rendering. You will trace geometry from a CPU draw command to a pixel, predict which stage can produce each defect, and design a small visual test that isolates it.

- Follow vertex and index buffers through vertex shading, model, view and projection transforms, clipping, perspective division and the viewport.
- Derive triangle coverage and barycentric interpolation. Compare affine and perspective-correct texture coordinates on a receding floor.
- Follow fragment shading, depth tests and blending. Vary winding, depth and filtering independently and inspect the resulting image.

Related reading: [Mathematical foundations](#appendix-a), [The rendering pipeline, end to end](#rendering-pipeline).

# Appendix A. Mathematical foundations {#appendix-a .unnumbered}

A point follows a different path through the engine from a direction or a normal. With column-vector notation a point has homogeneous coordinate 1, so a translation moves it. A direction has coordinate 0, so translation drops out. A surface normal under a nonsingular linear transform follows its inverse transpose: this preserves perpendicularity to the transformed tangent plane even under nonuniform scaling.

**Changing frames.** For a point on a hinged lid, write its world position as `parent × hinge × point`. Matrix multiplication applies the rightmost operation first. Rotate local point (1, 0, 0) by 90 degrees about +Z, then translate by (2, 0, 0): the result is (2, 1, 0). Exchange the two operations and the result is (0, 3, 0). A camera pose takes camera coordinates into world coordinates. Its inverse, the view matrix, takes a world point back into the camera frame.

**From world space to a pixel.** In mathematical notation the clip position is `projection × view × world_position`. In the Python camera, a batch of points occupies rows, so `Camera.project` multiplies those rows by the transpose of the combined matrix. After division by clip w, normalized x and y span −1 to +1. The viewport maps the center to (width/2, height/2) and flips y for a top-left pixel origin. Projected depth for rendering uses reversed Z: near maps to 1 and far to 0. The second result of `Camera.project` is camera depth along the viewing direction.

**Interpolation.** Screen-space barycentric weights sum to one. To interpolate a texture coordinate in perspective, divide each vertex value by its clip w, interpolate those quotients, then divide by the interpolated reciprocal w. For two equal screen weights, endpoint coordinates 0 and 1, and clip w values 1 and 2, the interpolated coordinate is 1/3. The affine midpoint would be 1/2.

Source landmarks: `src/manifoldx/camera.py` and `tests/test_camera_project.py`.

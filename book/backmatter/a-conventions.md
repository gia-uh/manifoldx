# Appendix A. Units and conventions {#appendix-a .unnumbered}

| Quantity or API | Convention |
| --- | --- |
| World up | The default camera uses +Y as up. |
| Screen position | Camera.project returns pixels with the origin at the top left. X increases rightward and Y downward. |
| Camera field of view | Camera.fov is a vertical angle in degrees. |
| Euler angle input | Transform.rotation takes radians. A quarter turn is π/2 radians or 90 degrees. |
| Stored rotation | Transform stores quaternion components in (x, y, z, w) order. Identity is (0, 0, 0, 1). |
| Material color | Hex material colors and albedo texels use sRGB. Lighting calculations use linear RGB. |
| Frame budget | Milliseconds per frame = 1000 / frames per second. At 30, 60 and 120 fps the budgets are 33.33, 16.67 and 8.33 ms. |
| Spatial units | Choose and document a world-unit scale for each physical model. Use compatible length, velocity and acceleration units. |

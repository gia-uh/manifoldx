# Appendix B. Notation and units {#appendix-b .unnumbered}

| Symbol | Meaning in the book |
| --- | --- |
| p, v, n | A point, a direction or velocity, and a surface normal, respectively. Their coordinate frame is specified where they are used. |
| M, V, P | Model, view and projection matrices. In column-vector notation a local point reaches clip space as P V M p. |
| w | The fourth homogeneous coordinate. Divide clip x, y and z by clip w to obtain normalized device coordinates. |
| Δt | Elapsed simulation time for one update, in seconds. A fixed step of 1/120 s means 120 simulation ticks per second. |
| Hz, fps, ms | Updates per second, presented frames per second, and milliseconds. A 60 fps target allows about 16.67 ms per frame. |
| θ, π | An angle and the circle constant. Transform.rotation takes radians; Camera.fov specifies the vertical field of view in degrees. |
| L | In the terrain chapter, the quadtree level. At level L a node spans 2^L base cells on each side. |

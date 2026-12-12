# Performance, quality and distribution

Two worlds miss the same frame budget. One submits too many small draws; the other spends most of its time shading a few expensive pixels. You will learn to predict which measurement separates them, select an optimization, and verify its cost to the image and the experience. The last test starts with a clean installation and ends when someone else completes the work.

- Separate CPU work, GPU work, presentation and input latency. Measure memory and frame-time distributions along a repeatable route.
- Use the coastal drive as a benchmark. Separate the cost of building terrain, uploading tiles and drawing vegetation, then test batching, instancing or culling against the measured bottleneck. Recheck difficult scenes after each change.
- Package assets and test on the target machine. Watch a first-time user reach the outcome, then defend a visual decision and a simulation or interaction decision with evidence.

Related reading: [The rendering pipeline, end to end](#rendering-pipeline), [Entity storage, queries and frame scheduling](#ecs-and-frame-scheduling).

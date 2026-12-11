# Performance, quality and distribution

Two worlds miss the same frame budget. One submits too many small draws; the other spends most of its time shading a few expensive pixels. You will learn to predict which measurement separates them, select an optimization, and verify its cost to the image and the experience. The last test starts with a clean installation and ends when someone else completes the work.

- Separate CPU work, GPU work, presentation and input latency. Measure memory and frame-time distributions along a repeatable route.
- Compare batching, instancing, culling, levels of detail and regional streaming against a measured bottleneck. Recheck difficult scenes after each change.
- Package assets and test on the target machine. Watch a first-time user reach the outcome, then defend a visual decision and a simulation or interaction decision with evidence.

Inside ManifoldX: [The rendering pipeline, end to end](#appendix-c), [How the ManifoldX ECS works](#appendix-d).

# Appendix E. Inside the runtime and its extension points {#appendix-e .unnumbered}

When a measured bottleneck crosses the boundary between Python and native execution, it helps to know who owns the data and when a result becomes visible. Follow one system across that boundary and establish the evidence needed to move a computation while preserving its behavior.

- Trace a component query and a structural update through the store, scheduler, command buffer and renderer.
- Compare an array computation with a compute kernel on a known input. Inspect the supported language subset, synchronization and numeric error.
- Follow a native builder through its versioned SDK capsule. Test the data contract and measure a representative workload before choosing an extension path.

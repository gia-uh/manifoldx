# ManifoldX Constitution

## Engine design

**CONT-1. Content independence.** ManifoldX provides generic systems and tools for constructing, simulating and rendering scenes. Applications and domain libraries define concrete objects, their behavior and their appearance. The engine must build, install and run independently of them.

**RENDER-1. Rendering independence.** The render thread never executes simulation systems or waits for them to finish. It presents the latest complete state at the cadence supported by the scene, hardware and presentation settings.

**PY-1. Deferred Python.** During its lifecycle the Rust engine never invokes Python synchronously. All Python work requested by the running engine executes independently, and engine progress never waits for its result.

**EXEC-1. Execution targets.** Systems declared on an engine, entity or selection compile for native Rust execution. Kernels compile to GPU compute shaders. A declaration that cannot compile for its target must fail before execution. Ordinary Python code and deferred Python event handlers run in the interpreter.

**ECS-1. System isolation.** Each system invocation reads a stable ECS snapshot and expresses changes only through incremental, creation or destruction commands. Only the engine applies these commands to live state, at system completion or a shared synchronization point. At a shared point it applies batches in system registration order regardless of completion order. Other systems observe only complete batches.

**SCHED-1. Frequency and concurrency.** Each system may declare its own execution frequency. The Rust scheduler runs ready systems across as many threads as available resources and declared dependencies allow. Systems at different frequencies can progress without waiting for a common cycle.

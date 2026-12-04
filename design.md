# ManifoldX Design Document

The following document fixes the contract for the public ManifoldX API. Everything in this document is canonical and approved by the maintainer. Everything not documented explicitly here is free design space for the agents.

## Basics

ManifoldX is a Rust/Python interactive visualization and simulation engine. Its primary purpose is to create game 3D applications for various purposes including entertainment, data visualization, simulation, computer graphics research, etc.

ManifoldX is based on a data-driven paradigm rooted in ECS.

The core of ManifoldX is a Rust crate that owns the rendering loop, physics simulation, and everything that runs on a frame by frame basis. The user supplies behavior by configuring a scene from a Python script, and optionally supplying behavior in the form of code that can be executed in two ways:

- Code that runs asyncronously to the rendering/physics loop, e.g., to launch events, generate assets, simulate agents, etc.
- Code that runs synchronously via hooks into the Rust core to modify entities and states in real time. This should be minimized and is always opt-in.

## Hello World

Starting the engine runs the startup handler once. The handler prints `Hello World` and asks the engine to quit.

```python {run}
import manifoldx as mx

engine = mx.Engine("Hello World")

@engine.on("startup")
def hello(_payload):
    print("Hello World")
    engine.quit()

engine.run()
```

# ManifoldX public API design

The maintainer defines the public Python API through the examples in this document. The book explains how to use the approved API.

## Hello World

Draft for maintainer review. Starting the engine runs the startup handler once. The handler prints `Hello World` and asks the engine to quit.

```python {run}
import manifoldx as mx

engine = mx.Engine("Hello World")

@engine.on("startup")
def hello(_payload):
    print("Hello World")
    engine.quit()

engine.run()
```

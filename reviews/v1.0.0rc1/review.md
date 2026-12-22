# Independent review of ManifoldX 1.0.0rc1

I reviewed the active engine at `761980569ffd522d1793f086862a03b8fdda641e`
and the Linux x86_64 candidate built from it. All six articles pass for
the capabilities present. This conclusion covers the candidate for manual
testing. A new build or source change requires renewed review before tagging.

## Candidate identity

| File | SHA-256 |
| --- | --- |
| manifoldx-1.0.0rc1.zip | `f1c9dcc921151a1533df295070aaceb6d7b7be8a63a64fe37db24c674e0a5a66` |
| keep_it_up.py | `5e2e8d43382433d50f3072d9473b628f31a6ded5f992c29c9ec1010b9cc57af0` |
| cp314-cp314 wheel | `9b8471896b4c082b02c29185f57b96e75951dd9d2ef7ba62ed33a945a26a5c2f` |
| cp314-cp314t wheel | `219b453b1d2e1e9fb689de518bc8ecea7711b60c04e2412dac27870fad572f2e` |

I checked these digests against the archive and desktop logs. I rebuilt
the source distribution offline and matched all 20 members byte for byte.
I inspected the wheel build logs and tested the distributed binaries.
I did not independently reproduce the binary build.

## Article findings

### CONT-1

I installed each wheel from the extracted archive into a clean CPython
3.14.4 environment with the index disabled. Each extension matched its
interpreter suffix. Free-threaded Python kept the GIL disabled after
import. The Python files matched the checkout. Metadata declares no
Python runtime dependencies. ELF dependencies are the loader, libc,
libm and libgcc_s, with glibc symbols through 2.39. Neither distribution
contains legacy or application code. The game ships separately in the ZIP.

### RENDER-1

The window thread submits geometry from a single immutable snapshot
per draw. It does not join the scheduler during redraw. I inspected the
recorded XTest runs on a discrete Vulkan adapter under private Xvfb.
The game process ran the extracted script in isolation. Pillow and Xlib
belonged to the driver process. During a nominal 250 ms worker pause,
the driver observed 253 distinct XDamage timestamps on standard Python
and 255 on free-threaded Python with unchanged pixels. These counts
measure window activity and cannot establish frame rate.

I remeasured the eight saved 1080 × 720 images. Both initial frames
contained 453 cyan, 4,628 orange and 8,232 gray pixels. Both sequences
showed the ball's left edge at x=924 by the wall and x=904 after
reflection. Logs and driver assertions covered a miss, another serve,
a scored bounce, another miss, resize and clean exit. This is a review
of recorded GPU evidence. Other display backends and manual play remain
untested here.

### PY-1

The Rust owner and workers operate on native data. Blocking calls detach
from Python. Delivery uses a queue and independent Python listener threads.
The installed tests confirmed that a waiting listener could mutate its own
vector copy without delaying a second listener, event reentry or shutdown.

### EXEC-1

Rust compiles all declared scene systems and reactions before starting
workers. The generated functions use a private frame and return status
to Rust. Tests rejected invalid plans, unsupported statements and missing
source. Boolean expressions validate both sides and branch at runtime.
The current API has no compute kernel declarations or entity and selection
system decorators. The WGSL vertex and fragment shaders handle drawing.

### ECS-1

Workers receive stable snapshots and produce incremental field updates
and copied events. Only the scheduler commits batches. Reversed delivery
preserved registration order. A dependent system saw completed writes
and a failed invocation exposed no partial updates. The game replay
verified the landing reaction and score in the same step. Entity creation
is confined to setup. Runtime creation and destruction are outside this API.

### SCHED-1

Workers draw from a shared queue bounded in worker count by available
parallelism and system count. Native tests exercised independent clocks
and held the 1 Hz completion while the 2 Hz clock progressed through
2.5 seconds. Systems dispatched together retain registration order at
commit. My separate 12 Hz and 4 Hz counter replay verified independent
reads and explicit dependencies over 600 steps on each ABI.

## Reproduction scope

I reran `cargo fmt --check`, `cargo test --release --locked` (6 passed)
and `python -I -m unittest discover` with the checkout's tests directory
and `PATH=/nonexistent` from outside the checkout (26 passed on each ABI).
Pyright reported zero errors and warnings. Deterministic replay checks
logical deadlines. It does not establish a real-time throughput guarantee.

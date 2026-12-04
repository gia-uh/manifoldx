"""Offline microbenchmark and differential for the native cut selection.

Runs the existing Python selector and the native `_CutSelector` over synthetic
configurable heightfields and the same reproducible drive-map-drive camera
sample. Reports node-key equality and per-selection CPU time for equal inputs.

This is an **offline microbenchmark**, not player performance. It times one
selection call per frame with no builds, uploads, draw planning, GPU, worker
threads or render. The production streamer still runs the Python selector; this
script does not switch it, start an Engine or touch a content pack.

    uv run python benchmarks/spikes/cut_selection.py
    uv run python benchmarks/spikes/cut_selection.py --rounds 3 --drive 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.spikes import cut_harness as H  # noqa: E402

OUT = Path(__file__).with_name("cut_selection_results.json")

CONFIGS = [
    {"name": "rolling", "levels": 8, "cell": 200.0, "samples": 2, "seed": 1,
     "amplitude": 350.0, "offset": 120.0},
    {"name": "alpine", "levels": 9, "cell": 250.0, "samples": 2, "seed": 4,
     "amplitude": 2500.0, "offset": 600.0},
    {"name": "island", "levels": 10, "cell": 200.0, "samples": 2, "seed": 2,
     "amplitude": 800.0, "offset": 200.0},
    {"name": "deep", "sparse": True, "levels": 13, "cell": 200.0, "steps": 600, "seed": 3},
]


def build_tree(config: dict) -> H.KeyTree:
    if config.get("sparse"):
        return H.sparse_route_tree(levels=config["levels"], cell=config["cell"],
                                   seed=config["seed"], steps=config["steps"])
    return H.synthetic_terrain(**{key: value for key, value in config.items() if key != "name"})


def sample_digest(frames: list[H.Frame]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(repr((frame.x, frame.z, frame.height, frame.fov, frame.far,
                            frame.viewport, frame.tau, frame.merge)).encode())
    return digest.hexdigest()


def row(name: str, result: dict, python: dict, rust: dict) -> str:
    def speed(a: float, b: float) -> str:
        return f"{a / b:.2f}x" if b else "-"

    return (f"| {name} | {result['frames']} | {'yes' if result['equal'] else 'NO'} | "
            f"{result['cuts']['max']} | {python['p50']:.3f} | {rust['p50']:.3f} | "
            f"{speed(python['p50'], rust['p50'])} | {python['p95']:.3f} | {rust['p95']:.3f} | "
            f"{speed(python['p95'], rust['p95'])} | {python['p99']:.3f} | {rust['p99']:.3f} | "
            f"{speed(python['p99'], rust['p99'])} |")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--drive", type=int, default=60)
    parser.add_argument("--climb", type=int, default=30)
    parser.add_argument("--hold", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    module = H.native_module()
    if module is None:
        print("manifoldx._core_native has no _CutSelector; build the wheel first "
              "(uv sync, or make native-build)", file=sys.stderr)
        return 2

    results = {
        "what": "offline cut-selection microbenchmark: Python QuadStreamer._select vs native _CutSelector",
        "not_player": ("selection only; no builds, uploads, draw planning, GPU, workers or render, "
                       "and production still runs the Python selector"),
        "machine": H.machine(),
        "extension": {"path": str(Path(module.__file__).resolve()),
                      "sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()},
        "sample": {"generator": "drive_map_drive", "drive": args.drive, "climb": args.climb,
                   "hold": args.hold, "rounds": args.rounds},
        "configs": [],
    }
    print(f"# Native cut selection, offline microbenchmark\n")
    print(f"Machine: {results['machine']}\n")
    print("| config | frames | equal | cut max | py p50 ms | rs p50 ms | p50 | "
          "py p95 ms | rs p95 ms | p95 | py p99 ms | rs p99 ms | p99 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for config in CONFIGS:
        tree = build_tree(config)
        frames = H.drive_map_drive(tree, drive=args.drive, climb=args.climb, hold=args.hold)
        result = H.compare(tree, frames)
        move = tree.cell / 8.0
        timing = H.time_pair(frames, lambda: H.PythonCut(tree, move),
                            lambda: H.RustCut(tree, move), rounds=args.rounds)
        python = H.stats(timing["python_wall"])
        rust = H.stats(timing["rust_wall"])
        internal = H.stats(timing["rust_internal"])
        print(row(config["name"], result, python, rust))
        results["configs"].append({
            "name": config["name"],
            "params": config,
            "frames": result["frames"],
            "equal": result["equal"],
            "mismatch_count": len(result["mismatches"]),
            "mismatches": result["mismatches"][:3],
            "tiled_frames": result["tiled_frames"],
            "cuts": result["cuts"],
            "python_ms": python,
            "rust_ms": rust,
            "rust_internal_ms": internal,
            "speedup": {
                "p50": round(python["p50"] / rust["p50"], 3) if rust["p50"] else None,
                "p95": round(python["p95"] / rust["p95"], 3) if rust["p95"] else None,
                "p99": round(python["p99"] / rust["p99"], 3) if rust["p99"] else None,
            },
            "sample_sha256": sample_digest(frames),
        })
    total_frames = sum(item["frames"] for item in results["configs"])
    mismatches = sum(item["mismatch_count"] for item in results["configs"])
    uncovered = total_frames - sum(item["tiled_frames"] for item in results["configs"])
    results["totals"] = {"configs": len(results["configs"]), "frames": total_frames,
                         "mismatches": mismatches, "uncovered_frames": uncovered}
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"\nWrote {args.out}")
        print("Rust internal is the refinement loop alone; wall includes the Python/native "
              "boundary and the returned bytes.")
    print(f"{len(results['configs'])} configs, {total_frames} frames, {mismatches} mismatches, {uncovered} uncovered frames")
    return 0 if mismatches == 0 and uncovered == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

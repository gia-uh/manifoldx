"""The native cut selection against the existing Python selector, node by node.

The oracle is `QuadStreamer._select` itself, on a bare object with a stub
engine, so no wgpu device is needed. The native side is
`manifoldx._core_native._CutSelector`. Both see the same synthetic heightfield
trees and the same reproducible drive-map-drive camera sample; every frame's
cut must be the same set of `(level, a, b)` keys.

This is selection only: no builds, uploads, draws or player frames.
"""

import numpy as np
import pytest

from benchmarks.spikes import cut_harness as H

pytestmark = pytest.mark.skipif(
    H.native_module() is None,
    reason="manifoldx._core_native has no _CutSelector; build the native wheel",
)


@pytest.mark.parametrize("config", [
    dict(levels=7, cell=200.0, samples=2, seed=1, amplitude=350.0, offset=120.0),
    dict(levels=8, cell=250.0, samples=2, seed=4, amplitude=1800.0, offset=-150.0),
    dict(levels=7, cell=200.0, samples=4, seed=9, amplitude=60.0, offset=25.0),
])
def test_native_cut_matches_python_on_a_synthetic_heightfield(config):
    tree = H.synthetic_terrain(**config)
    frames = H.drive_map_drive(tree, drive=28, climb=14, hold=4)
    result = H.compare(tree, frames)
    assert result["equal"], {
        "config": config,
        "mismatches": result["mismatches"][:3],
        "tiled": result["tiled_frames"],
        "frames": result["frames"],
    }
    assert result["tiled_frames"] == result["frames"]
    assert result["cuts"]["max"] > result["cuts"]["min"]


def test_the_cut_shrinks_at_the_map_and_returns_on_the_drive_back():
    tree = H.synthetic_terrain(levels=8, cell=200.0, samples=2, seed=5,
                               amplitude=900.0, offset=-50.0)
    drive, climb, hold = 32, 16, 5
    frames = H.drive_map_drive(tree, drive=drive, climb=climb, hold=hold)
    python = H.PythonCut(tree, tree.cell / 8.0)
    rust = H.RustCut(tree, tree.cell / 8.0)
    sizes = []
    for index, frame in enumerate(frames):
        expected = python.select(frame)
        got = rust.select(frame)
        assert expected == got, index
        assert H.covers(got, tree), index
        sizes.append(len(got))
    drive_peak = max(sizes[:drive])
    map_low = min(sizes[drive:drive + climb + hold])
    assert map_low * 4 < drive_peak, (map_low, drive_peak)
    # The reversal must find the detail again, not stay at the map's coarse cut.
    assert sizes[-1] > 4 * map_low, (sizes[-1], map_low)


def test_native_cut_matches_python_on_a_deep_sparse_tree():
    tree = H.sparse_route_tree(levels=13, cell=200.0, seed=3, steps=300)
    frames = H.drive_map_drive(tree, drive=20, climb=8, hold=3)
    result = H.compare(tree, frames)
    assert result["equal"], result["mismatches"][:3]
    assert result["tiled_frames"] == result["frames"]


def test_native_cut_matches_python_with_a_negative_origin():
    tree = H.synthetic_terrain(levels=7, cell=200.0, samples=2, seed=2,
                               amplitude=400.0, offset=100.0, origin=(-2048, -1536))
    frames = H.drive_map_drive(tree, drive=20, climb=10, hold=3)
    result = H.compare(tree, frames)
    assert result["equal"], result["mismatches"][:3]
    assert min(frame.x for frame in frames) < 0  # the sample really crosses zero


def test_native_cut_is_deterministic_across_instances():
    tree = H.synthetic_terrain(levels=7, cell=200.0, samples=2, seed=6)
    frames = H.drive_map_drive(tree, drive=16, climb=8, hold=3)
    first, second = H.RustCut(tree, tree.cell / 8.0), H.RustCut(tree, tree.cell / 8.0)
    for frame in frames:
        assert first.select(frame) == second.select(frame)


def test_native_cut_of_an_empty_tree_is_empty():
    tree = H.KeyTree(4, 200.0, (0, 0), [set() for _ in range(5)], [1.0] * 5)
    frame = H.Frame(100.0, 100.0, 2.0, 60.0, 15_000.0, 600.0, 1.5, 1.5)
    assert H.PythonCut(tree, 25.0).select(frame) == set()
    assert H.RustCut(tree, 25.0).select(frame) == set()


def test_native_cut_rejects_malformed_tree_data():
    module = H.native_module()
    keys = np.zeros(0, np.uint64)
    with pytest.raises(ValueError):
        module._CutSelector(3, 200.0, 0, 0, keys, [0, 0], [1.0] * 4, 25.0)
    with pytest.raises(ValueError):
        module._CutSelector(3, 0.0, 0, 0, keys, [0, 0, 0, 0, 0], [1.0] * 4, 25.0)

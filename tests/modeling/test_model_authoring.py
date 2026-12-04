"""The sculpture-garden operations, exercised as reusable modeling primitives."""

import numpy as np
import pytest

from manifoldx.modeling import Model, Path, SDF
from manifoldx.modeling.lint import mesh_report, winding


def _figure():
    arm = SDF.capsule((0.23, 1.25, 0), (0.39, 0.79, 0.08), radius=0.08)
    leg = SDF.capsule((0.13, 0.80, 0), (0.18, 0.11, 0), radius=0.11)
    side = arm.union(leg)
    return SDF.smooth_union(
        SDF.ellipsoid(center=(0, 1.03, 0), radii=(0.26, 0.41, 0.17)),
        SDF.sphere(center=(0, 1.54, 0), radius=0.18),
        side,
        side.reflected(axis="x"),
        radius=0.08,
    ).surface(cell_size=0.02)


def _column():
    return Model.profile([(0, 0), (.32, 0), (.32, .14), (.20, .22),
                          (.16, 2.45), (.28, 2.52), (.28, 2.65), (0, 2.65)]).revolve(axis="y")


def _pot():
    return Model.profile([(.13, 0), (.25, .48), (.21, .48),
                          (.10, .06), (0, .06), (0, 0)]).revolve(axis="y")


def _arch():
    return Model.rectangle(width=.18, depth=.30).sweep(
        Path.arch(span=1.6, rise=.8, jamb=1.7))


def _plant():
    return Model.lsystem(axiom="FL", rules={"F": "F[+FL]/F[-FL]"},
                         iterations=3, step=.09, angle=28, stem_radius=.012,
                         leaf=Model.ellipsoid(radii=(.04, .075, .012)))


def _assert_closed(model, manifold=True):
    mesh = model.mesh()
    report = mesh_report(mesh)
    positions = np.asarray(mesh.positions)
    assert np.isfinite(positions).all()
    assert report["open_edges"] == 0
    if manifold:
        assert report["nonmanifold_edges"] == 0
    assert report["degenerate_faces"] == 0
    assert report["volume"] > 0


def test_sculpture_garden_pieces_are_closed_and_finite():
    lawn = Model.box(width=8, height=.1, depth=6)
    pedestal = Model.box(width=1.4, height=.6, depth=1).bevel(.06)
    for model in (lawn, pedestal, _figure(), _column(), _pot(), _arch()):
        _assert_closed(model)
    _assert_closed(_plant(), manifold=False)


def test_beveled_box_is_rounded_but_keeps_its_footprint():
    box = Model.box(width=1.4, height=.6, depth=1)
    beveled = box.bevel(.06)
    plain, rounded = box.mesh(), beveled.mesh()
    np.testing.assert_allclose(plain.positions.min(0), rounded.positions.min(0), atol=1e-5)
    np.testing.assert_allclose(plain.positions.max(0), rounded.positions.max(0), atol=1e-5)
    assert mesh_report(rounded)["volume"] < mesh_report(plain)["volume"]
    assert mesh_report(rounded)["volume"] > 0.8 * mesh_report(plain)["volume"]
    # The corners are pulled towards the centre by the rounding.
    corner = np.abs(rounded.positions).min(0)
    assert corner.max() < 0.7


def test_bevel_rejects_a_radius_that_consumes_a_side():
    with pytest.raises(ValueError, match="half the smallest side"):
        Model.box(width=1, height=0.1, depth=1).bevel(0.06)


def test_revolved_surfaces_face_outward():
    column = _column().mesh()
    p = np.asarray(column.positions)
    n = np.asarray(column.normals)
    radius = np.linalg.norm(p[:, [0, 2]], axis=1)
    radial = p[:, [0, 2]] / (radius[:, None] + 1e-12)
    wall = (np.abs(p[:, 1] - 0.3) < 0.03) & (radius > 0.19)
    assert ((n[wall][:, [0, 2]] * radial[wall]).sum(axis=1)).mean() > 0.9
    bottom = p[:, 1] < 0.001
    assert n[bottom].mean(axis=0)[1] < -0.9
    top = p[:, 1] > 2.649
    assert n[top].mean(axis=0)[1] > 0.9

    pot = _pot().mesh()
    p = np.asarray(pot.positions)
    n = np.asarray(pot.normals)
    radius = np.linalg.norm(p[:, [0, 2]], axis=1)
    radial = p[:, [0, 2]] / (radius[:, None] + 1e-12)
    band = np.abs(p[:, 1] - 0.3) < 0.02
    outer = band & (radius > 0.19)
    inner = band & (radius < 0.17)
    assert ((n[outer][:, [0, 2]] * radial[outer]).sum(axis=1)).mean() > 0.9
    assert ((n[inner][:, [0, 2]] * radial[inner]).sum(axis=1)).mean() < -0.9


def test_revolved_column_uses_single_axis_vertices():
    mesh = _column().mesh()
    positions = np.asarray(mesh.positions)
    on_axis = positions[(np.abs(positions[:, 0]) < 1e-6) & (np.abs(positions[:, 2]) < 1e-6)]
    assert sorted(np.round(on_axis[:, 1], 5)) == [0.0, 2.65]
    assert mesh_report(mesh)["volume"] > 0
    values = winding([[0, 1.0, 0], [0.5, 1.0, 0], [0, 2.8, 0]], mesh)
    np.testing.assert_allclose(values, [1, 0, 0], atol=0.02)


def test_pot_is_hollow_with_a_floor_and_a_lip():
    mesh = _pot().mesh()
    points = [
        [0.0, 0.03, 0.0],   # solid floor
        [0.0, 0.25, 0.0],   # cavity above the floor
        [0.17, 0.25, 0.0],  # wall between the cavity and the outside
        [0.23, 0.25, 0.0],  # outside the wall
        [0.23, 0.475, 0.0], # the lip overhangs the wall
    ]
    values = winding(points, mesh)
    np.testing.assert_allclose(values, [1, 0, 1, 0, 1], atol=0.02)


def test_revolve_handles_a_closed_profile_without_axis_points():
    ring = Model.profile([(.2, 0), (.3, 0), (.3, .2), (.2, .2)]).revolve(axis="y")
    _assert_closed(ring)
    positions = np.asarray(ring.mesh().positions)
    assert positions[:, 0].max() == pytest.approx(0.3, abs=1e-6)
    assert positions[:, 1].min() == pytest.approx(0.0, abs=1e-6)
    assert positions[:, 1].max() == pytest.approx(0.2, abs=1e-6)


def test_arch_sweep_matches_its_span_rise_and_jamb():
    mesh = _arch().mesh()
    positions = np.asarray(mesh.positions)
    _assert_closed(_arch())
    assert positions[:, 1].max() == pytest.approx(2.59, abs=0.06)
    assert positions[:, 0].min() == pytest.approx(-0.89, abs=0.03)
    assert positions[:, 0].max() == pytest.approx(0.89, abs=0.03)
    assert positions[:, 2].min() == pytest.approx(-0.15, abs=1e-5)
    assert positions[:, 2].max() == pytest.approx(0.15, abs=1e-5)


def test_sdf_surface_is_finite_closed_and_reflected():
    model = _figure()
    _assert_closed(model)
    positions = np.asarray(model.mesh().positions)
    assert positions[:, 0].min() == pytest.approx(-positions[:, 0].max(), abs=0.02)
    assert positions[:, 1].max() == pytest.approx(1.72, abs=0.03)
    assert positions[:, 1].min() >= 0.0
    # The head and both feet are inside the field's bounds.
    assert winding([[0, 1.54, 0], [0.18, 0.1, 0], [-0.18, 0.1, 0]],
                   model.mesh()).min() > 0.95


def test_sdf_cell_size_controls_resolution():
    coarse = SDF.sphere(radius=1).surface(cell_size=0.2)
    fine = SDF.sphere(radius=1).surface(cell_size=0.1)
    assert len(fine.mesh().faces) > 3 * len(coarse.mesh().faces)
    np.testing.assert_allclose(np.asarray(coarse.mesh().positions).min(0),
                               [-1, -1, -1], atol=0.21)
    np.testing.assert_allclose(np.asarray(coarse.mesh().positions).max(0),
                               [1, 1, 1], atol=0.21)


def test_lsystem_is_deterministic_and_grows_branches():
    first, second = _plant(), _plant()
    np.testing.assert_array_equal(first.mesh().positions, second.mesh().positions)
    np.testing.assert_array_equal(first.mesh().faces, second.mesh().faces)
    positions = np.asarray(first.mesh().positions)
    assert positions[:, 1].max() > 0.9
    assert np.ptp(positions[:, 0]) > 0.3
    assert np.ptp(positions[:, 2]) > 0.3
    with pytest.raises(ValueError, match="unbalanced"):
        Model.lsystem("F[", {}, 0, 1, 10, 0.1, Model.box())
    with pytest.raises(ValueError, match="angle must be finite"):
        Model.lsystem("F", {}, 0, 1, float("nan"), 0.1, Model.box())


def test_profile_and_path_reject_invalid_input():
    with pytest.raises(ValueError, match="at least two"):
        Model.profile([(0, 0)])
    with pytest.raises(ValueError, match="negative"):
        Model.profile([(0, 0), (-1, 1)]).revolve()
    with pytest.raises(ValueError, match="span and jamb"):
        Path.arch(span=0, rise=1, jamb=1)

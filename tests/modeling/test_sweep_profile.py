import numpy as np
import pytest

from manifoldx.modeling.primitives import sweep_profile


SQUARE = [(-1, -1), (1, -1), (1, 1), (-1, 1)]


@pytest.mark.parametrize("section", [SQUARE, SQUARE[::-1]])
def test_rectangle_tapers_on_independent_axes_and_caps_face_out(section):
    mesh = sweep_profile([(0, 0, 0), (0, 0, 2)], section, axis=(1, 0, 0),
                         scale=[(.4, .2), (.1, .05)])
    rings = mesh.positions.reshape(2, 4, 3)
    np.testing.assert_allclose(np.ptp(rings, axis=1), [[.8, .4, 0], [.2, .1, 0]])
    tris = mesh.positions[mesh.faces]
    v = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6
    assert v == pytest.approx((.8*.4 + .4*.2 + .2*.1)*2/3)
    edges = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]],
                                    mesh.faces[:, [2, 0]]]), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)


def test_frame_follows_a_vertical_s_curve_without_flipping_the_profile():
    path = np.array([(0, 0, 0), (0, 1, 0), (.3, 2, 0), (0, 3, 0), (0, 4, 0)])
    profile = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    mesh = sweep_profile(path, profile, axis=(0, 0, 1), caps=False)
    rings = mesh.positions.reshape(5, 4, 3)
    np.testing.assert_allclose(rings[:, 0], path + (0, 0, 1), atol=1e-6)
    np.testing.assert_allclose(rings.mean(axis=1), path, atol=1e-6)
    assert len(mesh.faces) == 4*4*2
    assert np.isfinite(mesh.normals).all()


def test_concave_section_caps_have_the_area_of_the_polygon():
    l_shape = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    mesh = sweep_profile([(0, 0, 0), (0, 1, 0)], l_shape)
    tris = mesh.positions[mesh.faces]
    caps = tris[np.all(tris[:, :, 1] == 0, axis=1)]
    crosses = np.cross(caps[:, 1] - caps[:, 0], caps[:, 2] - caps[:, 0])
    assert np.all(crosses[:, 1] < 0)
    assert -crosses[:, 1].sum() / 2 == pytest.approx(3)


@pytest.mark.parametrize("path,profile,kwargs", [
    ([(0, 0, 0), (0, 0, 0)], SQUARE, {}),
    ([(0, 0, 0), (0, 1, 0), (0, -.5, 0)], SQUARE, {}),
    ([(0, 0, 0), (0, 1, 0)], SQUARE + [SQUARE[0]], {}),
    ([(0, 0, 0), (0, 1, 0)], SQUARE, {"axis": (0, 1, 0)}),
    ([(0, 0, 0), (0, 1, 0)], SQUARE, {"scale": (1, 0)}),
])
def test_invalid_inputs_are_rejected(path, profile, kwargs):
    with pytest.raises(ValueError):
        sweep_profile(path, profile, **kwargs)


def test_spatial_path_keeps_unequally_scaled_axes_perpendicular_to_tangent():
    path = np.array([(0, 0, 0), (0, 1, .2), (.4, 1.6, .7), (.8, 1.5, 1.1)])
    edges = np.diff(path, axis=0)
    edges /= np.linalg.norm(edges, axis=1)[:, None]
    tangent = np.vstack([edges[0], edges[:-1] + edges[1:], edges[-1]])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    widths = np.array([[.4, .11], [.3, .10], [.2, .08], [.1, .03]])
    section = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    mesh = sweep_profile(path, section, scale=widths)
    basis = mesh.positions.reshape(4, 4, 3)[:, :2] - path[:, None, :]
    np.testing.assert_allclose(np.linalg.norm(basis, axis=2), widths, atol=1e-7)
    np.testing.assert_allclose((basis * tangent[:, None, :]).sum(axis=2), 0, atol=1e-7)
    np.testing.assert_allclose((basis[:, 0] * basis[:, 1]).sum(axis=1), 0, atol=1e-7)

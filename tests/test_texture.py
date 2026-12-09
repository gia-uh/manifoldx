"""Seeded procedural textures and their PBR material hand-off."""

import numpy as np
import pytest

import manifoldx as mx
from manifoldx.modeling import Model
from manifoldx.texture import ProceduralTexture, Texture


def test_marble_is_seeded_and_deterministic():
    first = Texture.marble(seed=3).sample(np.array([[0, 0, 0], [0.3, 0.2, 0.1]]))
    second = Texture.marble(seed=3).sample(np.array([[0, 0, 0], [0.3, 0.2, 0.1]]))
    other = Texture.marble(seed=4).sample(np.array([[0, 0, 0], [0.3, 0.2, 0.1]]))
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, other)


def test_marble_keeps_one_physical_scale_across_meshes():
    texture = Texture.marble(seed=3)
    small = Model.box(width=0.5, height=0.5, depth=0.5).mesh()
    large = Model.box(width=4.0, height=1.0, depth=2.0).mesh()
    small_colors = texture.apply(small).colors
    large_colors = texture.apply(large).colors
    np.testing.assert_array_equal(small_colors, texture.sample(small.positions))
    np.testing.assert_array_equal(large_colors, texture.sample(large.positions))
    # A local point is coloured identically no matter which mesh carries it.
    point = np.array([[0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(texture.sample(point),
                                  Texture.marble(seed=3).sample(point))


def test_marble_varies_on_distinct_faces():
    texture = Texture.marble(seed=3)
    geometry = Model.box(width=1.0, height=1.0, depth=1.0).bevel(0.05).to_geometry(texture)
    positions = np.asarray(geometry["positions"])
    colors = np.asarray(geometry["colors"])
    top = positions[:, 1] > 0.49
    side = positions[:, 0] > 0.49
    assert colors[top].std(axis=0).max() > 0.02
    assert colors[side].std(axis=0).max() > 0.02
    # Local 3D coordinates make the same face coordinate look different on
    # perpendicular faces; a flat UV marble would repeat the same texel.
    face_points = np.array([[0.2, 0.5, 0.1], [0.5, 0.2, 0.1]])
    face_colors = texture.sample(face_points)
    assert np.abs(face_colors[0] - face_colors[1]).max() > 0.03


def test_grass_image_is_seeded_tileable_and_spatially_varied():
    first = Texture.grass(seed=7).image()
    second = Texture.grass(seed=7).image()
    other = Texture.grass(seed=8).image()
    assert first.shape == (512, 512, 3) and first.dtype == np.uint8
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert first.std() > 20.0
    # The wrap-around seam is no sharper than an ordinary interior column.
    seam = np.abs(first[:, 0].astype(np.int16) - first[:, -1].astype(np.int16)).mean()
    interior = np.abs(first[:, 1].astype(np.int16) - first[:, 0].astype(np.int16)).mean()
    assert seam <= 2.0 * interior
    seam = np.abs(first[0].astype(np.int16) - first[-1].astype(np.int16)).mean()
    interior = np.abs(first[1].astype(np.int16) - first[0].astype(np.int16)).mean()
    assert seam <= 2.0 * interior


def test_image_texture_bakes_face_uvs_in_metres():
    texture = Texture.grass(seed=7, tile=2.0)
    geometry = Model.box(width=4.0, height=1.0, depth=2.0).to_geometry(texture)
    uvs = np.asarray(geometry["uvs"])
    assert uvs.shape[1] == 2
    # A four-metre face spans two UV units at a two-metre tile.
    assert np.abs(uvs).max() == pytest.approx(1.0)
    assert np.ptp(uvs[:, 0]) == pytest.approx(2.0)
    assert "colors" not in geometry


def test_pbr_accepts_procedural_textures():
    marble = mx.PBR(color=Texture.marble(seed=3), roughness=0.32)
    grass = mx.PBR(color=Texture.grass(seed=7), roughness=0.95)
    assert marble.vertex_colors is True and marble.procedural.kind == "marble"
    assert grass.vertex_colors is False and grass.procedural.kind == "grass"
    assert marble.albedo_map is None and grass.albedo_map is None
    assert isinstance(marble.procedural, ProceduralTexture)


def test_marble_rejects_bad_input():
    with pytest.raises(ValueError, match="tile size"):
        Texture.marble(tile=0)
    with pytest.raises(ValueError, match="hexadecimal"):
        Texture.marble(stone="not-a-colour")
    with pytest.raises(TypeError, match="marble texture samples"):
        Texture.grass(seed=1).sample(np.zeros((2, 3)))

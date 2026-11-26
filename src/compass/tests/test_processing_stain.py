# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Tests for compass.processing.stain on synthetic H&E images composed from known stain vectors and concentrations
(OD = C S, RGB = 255 exp(-OD))."""

import json

import numpy as np
import pytest

pytest.importorskip("skimage")

from compass.processing.stain import (MacenkoNormalizer, MacenkoStain, ReinhardNormalizer, StainError,  # noqa: E402
                                      get_normalizer, macenko_estimate, macenko_separate, od2rgb, reinhard_estimate,
                                      rgb2od)


def unit_rows(m):
    m = np.asarray(m, float)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# H and E stain vectors (rows). A: the reference vectors used by common Macenko implementations; B: a different stain.
S_A = unit_rows([[0.5626, 0.7201, 0.4062], [0.2159, 0.8012, 0.5581]])
S_B = unit_rows([[0.6500, 0.7040, 0.2860], [0.0930, 0.9050, 0.4150]])


def concentrations(n=160, seed=0):
    """n x n x 2 concentrations: background (none) outside a disc; inside, pure H, pure E and mixtures."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    tissue = (yy - n / 2) ** 2 + (xx - n / 2) ** 2 < (0.42 * n) ** 2
    c = np.zeros((n, n, 2))
    kind = rng.integers(0, 3, (n, n))
    h = rng.uniform(0.8, 2.0, (n, n))
    e = rng.uniform(0.8, 2.0, (n, n))
    c[..., 0] = np.where(kind != 1, h, 0.0)
    c[..., 1] = np.where(kind != 0, e, 0.0)
    c[~tissue] = 0.0
    return c, tissue


def compose(c, s, scale=(1.0, 1.0)):
    return od2rgb((c * np.asarray(scale)) @ s)


def angle_deg(u, v):
    return np.degrees(np.arccos(np.clip(abs(np.dot(u, v)) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def test_od_round_trip_and_no_wraparound():
    rgb = np.array([[0, 1, 2], [128, 200, 255]], np.uint8)
    assert np.abs(od2rgb(rgb2od(rgb)).astype(int) - np.maximum(rgb, 1)).max() <= 1
    assert (od2rgb(np.array([[-5.0, 0.0, 50.0]])) == [[255, 255, 0]]).all()
    assert (rgb2od(np.array([[255, 300, 0]])) >= 0).all() and np.isfinite(rgb2od(np.zeros((1, 3)))).all()


@pytest.mark.parametrize("stain", [S_A, S_B])
def test_macenko_recovers_the_stain_vectors(stain):
    c, _ = concentrations()
    est = macenko_estimate(compose(c, stain))
    assert est.matrix.shape == (2, 3)
    assert angle_deg(est.matrix[0], stain[0]) < 2.0          # haematoxylin first
    assert angle_deg(est.matrix[1], stain[1]) < 2.0
    assert (est.matrix > 0).all() and np.allclose(np.linalg.norm(est.matrix, axis=1), 1)


def test_paper_pixel_rule_misses_faint_eosin():
    """With eosin at 0.75 of full strength, the red OD of pure-eosin pixels stays below beta: the paper's rule (all
    channels) drops them all and the eosin vector leans towards haematoxylin; the 'any' rule keeps them."""
    c, _ = concentrations(seed=1)
    src = compose(c, S_B, scale=(1.3, 0.75))
    paper = macenko_estimate(src, pixel_rule="all")
    anyrule = macenko_estimate(src, pixel_rule="any")
    assert angle_deg(paper.matrix[1], S_B[1]) > 10
    assert angle_deg(anyrule.matrix[1], S_B[1]) < 2 and angle_deg(anyrule.matrix[0], S_B[0]) < 2
    with pytest.raises(ValueError):
        macenko_estimate(src, pixel_rule="some")


@pytest.mark.parametrize("rule,scale", [("all", (1.3, 1.0)), ("any", (1.3, 0.75))])
def test_macenko_normalisation_maps_source_stain_onto_target(rule, scale):
    c, tissue = concentrations(seed=1)
    target = MacenkoNormalizer(pixel_rule=rule).fit(compose(concentrations(seed=2)[0], S_A))   # same law of concentrations
    src = compose(c, S_B, scale=scale)                                                          # other stain and intensity
    out = target.apply(src)
    expect = compose(c, S_A)
    assert out.dtype == np.uint8 and out.shape == src.shape
    assert np.abs(out[tissue].astype(int) - expect[tissue].astype(int)).mean() < 4.0
    assert (out[~tissue] >= 253).all()                                              # glass stays white


def test_estimate_once_apply_to_tiles_is_consistent():
    c, _ = concentrations(seed=3)
    img = compose(c, S_B)
    for norm in (MacenkoNormalizer().fit(compose(concentrations(seed=4)[0], S_A)),
                 ReinhardNormalizer().fit(compose(concentrations(seed=4)[0], S_A))):
        src = norm.estimate(img)                                  # e.g. once per slide
        whole = norm.apply(img, src)
        tile = norm.apply(img[40:90, 50:120], src)
        assert (tile == whole[40:90, 50:120]).all()


def test_macenko_separate_gives_concentrations():
    c, tissue = concentrations(seed=5)
    stain = MacenkoStain(S_A, np.array([2.0, 2.0]))
    h, e = macenko_separate(compose(c, S_A), stain)
    assert np.abs(h[tissue] - c[..., 0][tissue]).mean() < 0.02 and np.abs(e[tissue] - c[..., 1][tissue]).mean() < 0.02


def test_reinhard_matches_target_moments_on_tissue_and_keeps_glass():
    c, tissue = concentrations(seed=6)
    norm = ReinhardNormalizer().fit(compose(concentrations(seed=7)[0], S_A))
    src = compose(c, S_B, scale=(1.2, 0.8))
    out = norm.apply(src)
    got = reinhard_estimate(out[tissue])
    assert np.abs(got.mean - norm.target.mean).max() < 1.5
    assert np.abs(got.std / norm.target.std - 1).max() < 0.1
    assert (out[~tissue] == src[~tissue]).all()                       # preserve_background (default)
    raw = ReinhardNormalizer(preserve_background=False).fit(compose(concentrations(seed=7)[0], S_A)).apply(src)
    assert (raw[tissue] == out[tissue]).mean() > 0.95                 # tissue (OD >= beta) is the same either way


def test_too_little_stain_raises():
    white = np.full((64, 64, 3), 250, np.uint8)
    for norm in (MacenkoNormalizer(), ReinhardNormalizer()):
        with pytest.raises(StainError):
            norm.estimate(white)
    with pytest.raises(RuntimeError):
        MacenkoNormalizer().apply(white)                              # no target fitted


def test_serialisation_and_factory():
    c, _ = concentrations(seed=8)
    tgt, src = compose(c, S_A), compose(concentrations(seed=9)[0], S_B)
    for name in ("macenko", "reinhard"):
        norm = get_normalizer(name).fit(tgt)
        d = json.loads(json.dumps(norm.to_dict()))
        again = get_normalizer(d)
        assert type(again) is type(norm) and d["method"] == name
        assert np.abs(again.apply(src).astype(int) - norm.apply(src).astype(int)).max() <= 1
    with pytest.raises(ValueError):
        get_normalizer("vahadane")


def test_pooled_sources():
    c, _ = concentrations(seed=10)
    img = compose(c, S_A)
    a = macenko_estimate([img[:80], img[80:]])
    b = macenko_estimate(img)
    assert np.allclose(a.matrix, b.matrix, atol=1e-6)
    assert np.allclose(macenko_estimate(img.reshape(-1, 3)).matrix, b.matrix, atol=1e-6)

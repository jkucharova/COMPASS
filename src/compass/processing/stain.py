# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Stain separation and normalisation for H&E images.

Two normalisation methods, each split into **estimation** (the stain statistics of a source) and **application**
(normalising an image given those statistics), so the source statistics can be estimated once per slide, per staining
batch or per dataset, from pooled tissue pixels, and applied to every tile. Estimating from each tile separately (what
``normalise(image)`` does when no source statistics are given) forces every tile towards the same colour moments or the
same maximal stain concentration, which removes real differences between tissue types (fat, mucus, stroma, tumour).

* **Macenko** (M. Macenko et al., "A method for normalizing histology slides for quantitative analysis", IEEE ISBI 2009,
  doi:10.1109/ISBI.2009.5193250). Optical density ``OD = -log(I / white)``; pixels whose OD is at least ``beta`` in all
  three channels are kept (the paper's rule for discarding transparent pixels); the plane of the two largest principal
  directions of their OD is found; the stain vectors are the directions at the ``alpha`` and ``100 - alpha`` percentiles of
  the angle within that plane; haematoxylin is the one with the larger red OD component. ``pixel_rule="any"`` keeps pixels
  whose OD reaches ``beta`` in at least one channel instead (the convention of staintools and others): the paper's rule
  drops faint pure-eosin pixels, whose red OD is small, and then the eosin vector is estimated from mixed pixels only and
  leans towards haematoxylin (tested: about 16 degrees off on synthetic tissue with eosin at 0.75 of full strength). Concentrations are the
  non-negative least-squares-like solution of ``OD = C S`` (least squares, then clipped at 0); normalisation rescales each
  stain's concentrations by the ratio of the target's and the source's 99th percentiles and recomposes with the target's
  stain vectors.
* **Reinhard** (E. Reinhard et al., "Color transfer between images", IEEE CG&A 21(5), 2001). Per-channel mean and standard
  deviation matched to the target's. The paper uses Ruderman's l-alpha-beta space; this module uses CIE-Lab (scikit-image,
  float), as most pathology implementations do. Statistics are computed on tissue pixels only (OD above ``beta`` in at
  least one channel), so glass does not pull the means; by default the background keeps its colour (a soft blend weighted
  by optical density), so glass is not tinted.

The white level is explicit (``white``, default 255: the value of an unstained pixel); there is no brightness
standardisation. All images are H x W x 3 RGB (uint8 or float in 0..255); pixel sets are N x 3.

Fitted statistics serialise with ``to_dict()``/``from_dict()`` (plain lists and floats), so a target can be stored in JSON
and become part of a cache identity.
"""

from __future__ import annotations

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

__all__ = ["rgb2he", "rgb2od", "od2rgb", "StainError",
           "MacenkoStain", "macenko_estimate", "PIXEL_RULES", "macenko_concentrations", "macenko_separate", "MacenkoNormalizer",
           "ReinhardStats", "reinhard_estimate", "ReinhardNormalizer",
           "get_normalizer", "METHODS"]

from dataclasses import dataclass
import numpy as np
from skimage.exposure import rescale_intensity

# Colour-deconvolution matrix, following
# http://web.hku.hk/~ccsigma/color-deconv/color-deconv.html
_HE_DECONV = np.array([[ 1.92129515,  1.00941672, -2.34107612],
                       [-2.34500192,  0.47155124,  2.65616872],
                       [ 1.21495282, -0.99544467,  0.2459345 ]])

MIN_PIXELS = 100            # stained pixels needed to estimate stain statistics


class StainError(ValueError):
    """Stain statistics cannot be estimated (too few stained pixels, degenerate input)."""


def rgb2he(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the Haematoxylin and Eosin signal intensities and the
    residual of an RGB H&E image by colour deconvolution (fixed matrix).

    Args:
        img: H x W x 3 RGB image.

    Returns:
        three H x W float arrays, each rescaled to [0, 1]: H, E and the
        background/residual component.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 RGB image, got {img.shape}")

    od = -np.log((img + 1.0) / img.max())          # optical density
    heb = od.reshape(-1, 3) @ _HE_DECONV.T          # (H*W, 3)
    heb = heb.reshape(img.shape)

    return (rescale_intensity(heb[..., 0], out_range=(0, 1)),
            rescale_intensity(heb[..., 1], out_range=(0, 1)),
            rescale_intensity(heb[..., 2], out_range=(0, 1)))


# ---- optical density ---------------------------------------------------------------------------------------------------
def rgb2od(rgb: np.ndarray, white: float = 255.0) -> np.ndarray:
    """Optical density ``-log(I / white)`` per channel (float32), I clipped to [1, white] so OD is finite and >= 0."""
    i = np.clip(np.asarray(rgb, dtype=np.float32), 1.0, white)
    return -np.log(i / np.float32(white))


def od2rgb(od: np.ndarray, white: float = 255.0) -> np.ndarray:
    """RGB uint8 from optical density, clipped to [0, 255] (no wrap-around)."""
    i = np.float32(white) * np.exp(-np.maximum(np.asarray(od, dtype=np.float32), 0.0))
    return np.clip(np.rint(i), 0, 255).astype(np.uint8)


def _pixels(source, max_pixels: int | None, seed: int) -> np.ndarray:
    """N x 3 float32 pixels from an image, an N x 3 array or an iterable of either; optionally subsampled."""
    if isinstance(source, np.ndarray):
        parts = [source]
    else:
        parts = list(source)
    out = []
    for p in parts:
        p = np.asarray(p)
        if p.ndim == 3 and p.shape[2] == 3:
            p = p.reshape(-1, 3)
        elif not (p.ndim == 2 and p.shape[1] == 3):
            raise ValueError(f"expected H x W x 3 images or N x 3 pixels, got {p.shape}")
        out.append(p.astype(np.float32, copy=False))
    if not out:
        raise StainError("no pixels given")
    px = np.concatenate(out) if len(out) > 1 else out[0]
    if max_pixels and len(px) > max_pixels:
        px = px[np.random.default_rng(seed).choice(len(px), max_pixels, replace=False)]
    return px


def _check_image(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 RGB image, got {img.shape}")
    return img


# ---- Macenko -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MacenkoStain:
    """Stain statistics of a source or target: unit OD vectors of H and E (rows of ``matrix``, 2 x 3) and the 99th
    percentile of each stain's concentration (``max_conc``)."""
    matrix: np.ndarray
    max_conc: np.ndarray

    def to_dict(self) -> dict:
        return {"matrix": np.asarray(self.matrix, float).round(8).tolist(),
                "max_conc": np.asarray(self.max_conc, float).round(8).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "MacenkoStain":
        return cls(np.asarray(d["matrix"], dtype=np.float64).reshape(2, 3),
                   np.asarray(d["max_conc"], dtype=np.float64).reshape(2))


def macenko_concentrations(od: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Stain concentrations (N x 2) of OD pixels (N x 3) for stain vectors ``matrix`` (2 x 3): least squares, clipped at 0."""
    return np.maximum(np.asarray(od, np.float64) @ np.linalg.pinv(np.asarray(matrix, np.float64)), 0.0)


PIXEL_RULES = ("all", "any")


def macenko_estimate(source, beta: float = 0.15, alpha: float = 1.0, white: float = 255.0,
                     max_pixels: int | None = 2_000_000, seed: int = 0, pixel_rule: str = "all") -> MacenkoStain:
    """Stain vectors and concentration maxima of ``source`` (an image, N x 3 pixels, or several pooled).

    ``pixel_rule``: a pixel is used when its OD is >= ``beta`` in ``"all"`` channels (the paper) or in ``"any"`` channel.

    Raises:
        StainError: fewer than ``MIN_PIXELS`` pixels pass the rule, or the stain plane is degenerate.
    """
    if pixel_rule not in PIXEL_RULES:
        raise ValueError(f"pixel_rule must be one of {PIXEL_RULES}")
    od = rgb2od(_pixels(source, max_pixels, seed), white).astype(np.float64)
    keep = (od >= beta).all(axis=1) if pixel_rule == "all" else (od >= beta).any(axis=1)
    od = od[keep]
    if len(od) < MIN_PIXELS:
        raise StainError(f"{len(od)} stained pixels (OD >= {beta} in {pixel_rule} channels); at least {MIN_PIXELS} needed")
    w, v = np.linalg.eigh(np.cov(od, rowvar=False))
    plane = v[:, [2, 1]]                                   # the two largest principal directions
    plane *= np.where(plane.sum(axis=0) < 0, -1.0, 1.0)     # point into positive OD, so angles do not wrap
    if w[1] <= 1e-12 * max(w[2], 1e-300):
        raise StainError("stained pixels span less than a plane: cannot separate two stains")
    t = od @ plane
    phi = np.arctan2(t[:, 1], t[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100.0 - alpha])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([v1, v2] if v1[0] > v2[0] else [v2, v1])   # haematoxylin: the larger red OD component
    he /= np.linalg.norm(he, axis=1, keepdims=True)
    conc = macenko_concentrations(od, he)
    max_conc = np.percentile(conc, 99, axis=0)
    if (max_conc <= 0).any():
        raise StainError(f"a stain has no concentration in the stained pixels (99th percentiles {max_conc})")
    return MacenkoStain(he, max_conc)


def macenko_separate(img: np.ndarray, stain: MacenkoStain, white: float = 255.0) -> tuple[np.ndarray, np.ndarray]:
    """H and E concentration maps (H x W float32, not rescaled) of ``img`` for the given stain vectors."""
    img = _check_image(img)
    c = macenko_concentrations(rgb2od(img, white).reshape(-1, 3), stain.matrix).astype(np.float32)
    return c[:, 0].reshape(img.shape[:2]), c[:, 1].reshape(img.shape[:2])


class MacenkoNormalizer:
    """Macenko normalisation towards a fitted target.

        norm = MacenkoNormalizer().fit(target_images)
        src = norm.estimate(pixels_of_a_slide)        # once per slide (or dataset)
        out = norm.apply(tile, src)                   # every tile of it
    """

    method = "macenko"

    def __init__(self, beta: float = 0.15, alpha: float = 1.0, white: float = 255.0, pixel_rule: str = "all"):
        if pixel_rule not in PIXEL_RULES:
            raise ValueError(f"pixel_rule must be one of {PIXEL_RULES}")
        self.beta, self.alpha, self.white, self.pixel_rule = float(beta), float(alpha), float(white), pixel_rule
        self.target: MacenkoStain | None = None

    def estimate(self, source, max_pixels: int | None = 2_000_000, seed: int = 0) -> MacenkoStain:
        return macenko_estimate(source, self.beta, self.alpha, self.white, max_pixels, seed, self.pixel_rule)

    def fit(self, target, max_pixels: int | None = 2_000_000, seed: int = 0) -> "MacenkoNormalizer":
        self.target = self.estimate(target, max_pixels, seed)
        return self

    def apply(self, img: np.ndarray, source: MacenkoStain | None = None) -> np.ndarray:
        """``img`` normalised to the target (uint8); ``source`` estimated from ``img`` itself when not given."""
        if self.target is None:
            raise RuntimeError("fit a target first (or load one with from_dict)")
        img = _check_image(img)
        source = source or self.estimate(img)
        c = macenko_concentrations(rgb2od(img, self.white).reshape(-1, 3), source.matrix)
        c *= (self.target.max_conc / source.max_conc)[None, :]
        return od2rgb(c @ self.target.matrix, self.white).reshape(img.shape)

    normalise = apply

    def to_dict(self) -> dict:
        return {"method": self.method, "beta": self.beta, "alpha": self.alpha, "white": self.white,
                "pixel_rule": self.pixel_rule, "target": self.target.to_dict() if self.target is not None else None}

    @classmethod
    def from_dict(cls, d: dict) -> "MacenkoNormalizer":
        n = cls(d["beta"], d["alpha"], d["white"], d.get("pixel_rule", "all"))
        n.target = MacenkoStain.from_dict(d["target"]) if d.get("target") else None
        return n


# ---- Reinhard ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ReinhardStats:
    """Per-channel mean and standard deviation in CIE-Lab of the tissue pixels of a source or target."""
    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> dict:
        return {"mean": np.asarray(self.mean, float).round(8).tolist(), "std": np.asarray(self.std, float).round(8).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ReinhardStats":
        return cls(np.asarray(d["mean"], np.float64).reshape(3), np.asarray(d["std"], np.float64).reshape(3))


def _rgb2lab(px: np.ndarray, white: float) -> np.ndarray:
    from skimage.color import rgb2lab
    rgb = np.clip(np.asarray(px, np.float64) / white, 0.0, 1.0)
    return rgb2lab(rgb.reshape(-1, 1, 3)).reshape(-1, 3)


def _lab2rgb(lab: np.ndarray, white: float) -> np.ndarray:
    from skimage.color import lab2rgb
    rgb = lab2rgb(np.asarray(lab, np.float64).reshape(-1, 1, 3)).reshape(-1, 3)
    return np.clip(rgb * white, 0.0, 255.0)


def _tissue(px: np.ndarray, beta: float, white: float) -> np.ndarray:
    """Pixels whose OD reaches ``beta`` in at least one channel (not glass)."""
    return (rgb2od(px, white) >= beta).any(axis=1)


def reinhard_estimate(source, beta: float = 0.15, white: float = 255.0, max_pixels: int | None = 2_000_000,
                      seed: int = 0) -> ReinhardStats:
    """CIE-Lab mean and standard deviation of the tissue pixels of ``source`` (image(s) or N x 3 pixels)."""
    px = _pixels(source, max_pixels, seed)
    px = px[_tissue(px, beta, white)]
    if len(px) < MIN_PIXELS:
        raise StainError(f"{len(px)} tissue pixels (OD >= {beta} in some channel); at least {MIN_PIXELS} needed")
    lab = _rgb2lab(px, white)
    std = lab.std(axis=0)
    if (std <= 1e-6).any():
        raise StainError(f"a Lab channel is constant on the tissue pixels (std {std})")
    return ReinhardStats(lab.mean(axis=0), std)


class ReinhardNormalizer:
    """Reinhard colour transfer towards a fitted target (statistics on tissue pixels only).

    ``preserve_background``: pixels are blended with their original colour by a weight that rises from 0 (OD 0, glass) to
    1 (OD >= ``beta`` in some channel), so glass keeps its colour; False applies the transfer to every pixel (the paper).
    """

    method = "reinhard"

    def __init__(self, beta: float = 0.15, white: float = 255.0, preserve_background: bool = True):
        self.beta, self.white, self.preserve_background = float(beta), float(white), bool(preserve_background)
        self.target: ReinhardStats | None = None

    def estimate(self, source, max_pixels: int | None = 2_000_000, seed: int = 0) -> ReinhardStats:
        return reinhard_estimate(source, self.beta, self.white, max_pixels, seed)

    def fit(self, target, max_pixels: int | None = 2_000_000, seed: int = 0) -> "ReinhardNormalizer":
        self.target = self.estimate(target, max_pixels, seed)
        return self

    def apply(self, img: np.ndarray, source: ReinhardStats | None = None) -> np.ndarray:
        if self.target is None:
            raise RuntimeError("fit a target first (or load one with from_dict)")
        img = _check_image(img)
        source = source or self.estimate(img)
        px = img.reshape(-1, 3).astype(np.float64)
        lab = _rgb2lab(px, self.white)
        lab = (lab - source.mean) * (self.target.std / source.std) + self.target.mean
        out = _lab2rgb(lab, self.white)
        if self.preserve_background:
            w = np.clip(rgb2od(px, self.white).max(axis=1) / self.beta, 0.0, 1.0)[:, None]
            out = w * out + (1.0 - w) * px
        return np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(img.shape)

    normalise = apply

    def to_dict(self) -> dict:
        return {"method": self.method, "beta": self.beta, "white": self.white,
                "preserve_background": self.preserve_background,
                "target": self.target.to_dict() if self.target is not None else None}

    @classmethod
    def from_dict(cls, d: dict) -> "ReinhardNormalizer":
        n = cls(d["beta"], d["white"], d.get("preserve_background", True))
        n.target = ReinhardStats.from_dict(d["target"]) if d.get("target") else None
        return n


# ---- factory -----------------------------------------------------------------------------------------------------------
METHODS = {"macenko": MacenkoNormalizer, "reinhard": ReinhardNormalizer}


def get_normalizer(method: str | dict, **kwargs):
    """A normaliser by name (``"macenko"``, ``"reinhard"``, with constructor keywords), or rebuilt from ``to_dict()``."""
    if isinstance(method, dict):
        name = str(method.get("method", "")).lower()
        if name not in METHODS:
            raise ValueError(f"unknown stain normalisation method {name!r}; one of {', '.join(METHODS)}")
        return METHODS[name].from_dict(method)
    name = str(method).lower()
    if name not in METHODS:
        raise ValueError(f"unknown stain normalisation method {name!r}; one of {', '.join(METHODS)}")
    return METHODS[name](**kwargs)

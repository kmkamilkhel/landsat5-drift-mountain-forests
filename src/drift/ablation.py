"""Correction variants for the ablation: per-image c, constant c, the c(theta_z) curve with and without the
robust (Tukey biweight) step, and land-cover strata without the tree-cover density classes.

topocorr 0.1.0 has no switch for the robust step (proposed as topocorr issue #22). The variant without it uses
:func:`fit_curve`, a copy of ``topocorr.stack.fit_curve`` with that switch; with ``robust=True`` it reproduces topocorr's
curves exactly (checked in notebook 26). It is used through :func:`unweighted_fit`, which swaps the function inside
``topocorr.stack`` only while a model is fitted.
"""

from __future__ import annotations

import contextlib

import numpy as np
from topocorr import stack as S

from . import cvcorrect as C


def fit_curve(zenith, c, var_c, degree: int = 2, *, iterations: int = 50, robust: bool = True) -> S.Curve:
    """``topocorr.stack.fit_curve`` with a switch for the Tukey biweight step (robust=False: inverse-variance weights
    1 / (var_c + tau^2) only, tau^2 still by Paule-Mandel)."""
    z = np.asarray(zenith, dtype="float64")
    y = np.asarray(c, dtype="float64")
    v = np.asarray(var_c, dtype="float64")
    deg = S.effective_degree(z, int(degree))
    if z.size <= deg + 1:
        deg = max(0, z.size - 2)
    x = np.vander((z - S.CENTER) / S.SCALE, deg + 1, increasing=True)
    w_rob = np.ones_like(y)
    tau2 = 0.0
    beta = np.zeros(deg + 1)
    for _ in range(iterations):
        w = w_rob / (v + tau2 + 1e-12)
        xtw = x.T * w
        beta_new = np.linalg.lstsq(xtw @ x, xtw @ y, rcond=None)[0]
        r = y - x @ beta_new
        tau2 = S._between_image_variance(r, v, (w_rob > 0).astype(float), deg + 1)
        if robust:
            u = r / np.sqrt(v + tau2 + 1e-12)
            s = max(S._mad(u, w_rob), 1e-6)
            t = u / (S.TUKEY * s)
            w_rob = np.where(np.abs(t) < 1, (1 - t * t) ** 2, 0.0)
        if np.allclose(beta_new, beta, rtol=0, atol=1e-9):
            beta = beta_new
            break
        beta = beta_new
    w = w_rob / (v + tau2 + 1e-12)
    xtw = x.T * w
    cov = np.linalg.pinv(xtw @ x)
    used = w_rob > 0
    return S.Curve(coef=tuple(float(b) for b in beta), cov=tuple(tuple(float(e) for e in row) for row in cov),
                   zmin=float(z[used].min()) if used.any() else float(z.min()),
                   zmax=float(z[used].max()) if used.any() else float(z.max()),
                   n_images=int(z.size), n_outliers=int((~used).sum()), tau=float(np.sqrt(tau2)))  # fmt: skip


@contextlib.contextmanager
def unweighted_fit():
    """Fit stack models without the robust step inside this block."""
    original = S.fit_curve
    S.fit_curve = lambda *a, **k: fit_curve(*a, robust=False, **k)
    try:
        yield
    finally:
        S.fit_curve = original


def landcover_strata(d: dict) -> dict:
    """Tile dict whose tree strata ignore tree-cover density (cover codes 11-13 merged into 10)."""
    codes = d["pts"]["stratum"].astype(int)
    cover, k = codes // 10, codes % 10
    merged = np.where(np.isin(cover, (11, 12, 13)), 10 * 10 + k, codes)
    out = dict(d)
    out["pts"] = dict(d["pts"], stratum=merged.astype(float))
    return out


def variants() -> dict:
    """name -> callable(tile dict) returning (corrected bands, corrected mask), all cross-validated over the folds."""

    def unweighted(d):
        with unweighted_fit():
            return C.corrected_cv(d, "scsc-stack")

    return {
        "per-image c": lambda d: C.corrected_cv(d, "scsc-image"),
        "constant c": lambda d: C.corrected_cv(d, "scsc-stack", degree=0),
        "c(theta_z)": lambda d: C.corrected_cv(d, "scsc-stack"),
        "c(theta_z) unweighted": unweighted,
        "c(theta_z) land cover": lambda d: C.corrected_cv(landcover_strata(d), "scsc-stack"),
    }


def parameters(model: S.StackModel) -> int:
    """Number of fitted curve coefficients in a stack model (all bands and strata with a curve)."""
    return int(sum(len(cv.coef) for band in model.curves.values() for cv in band.values()))


def fallbacks(model: S.StackModel, band: str = "nir") -> tuple[int, int]:
    """Tree strata (cover codes 10-13) whose own curve failed and that use the pooled land-cover curve, and all tree
    strata."""
    used = model.used[band]
    trees = [c for c in used if c // 10 in (10, 11, 12, 13)]
    return int(sum(1 for c in trees if used[c] is not None and used[c] != c)), len(trees)

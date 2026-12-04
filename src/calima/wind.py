"""Optical anemometry: wind velocity from wavefront-sensor slope maps.

Under the Taylor frozen-flow hypothesis a turbulent layer translates rigidly
with the wind. Slope maps recorded ``dt`` apart are therefore shifted copies
of each other; the peak of their spatial cross-correlation gives the layer
velocity. This is the single-layer core of SLODAR / SCIDAR-style wind
profiling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

__all__ = ["WindEstimate", "slope_cross_correlation", "estimate_wind"]


@dataclass(frozen=True)
class WindEstimate:
    vx: float
    vy: float
    peak: float

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    @property
    def direction(self) -> float:
        """Direction the wind blows towards, degrees CCW from +x."""
        return float(np.rad2deg(np.arctan2(self.vy, self.vx)) % 360)


def _prepare(maps: Array) -> Array:
    maps = np.array(maps, dtype=np.float64)
    for c in range(maps.shape[0]):
        m = ~np.isnan(maps[c])
        maps[c][m] -= maps[c][m].mean()
    return maps


def slope_cross_correlation(a: Array, b: Array, max_shift: int) -> Array:
    """Normalised cross-correlation C[sy, sx] = <a(r) b(r + s)> over valid overlap.

    ``a`` and ``b`` are ``(2, n, n)`` slope maps (NaN = invalid). Both slope
    components contribute. Output shape ``(2*max_shift+1, 2*max_shift+1)``.
    """
    a = _prepare(a)
    b = _prepare(b)
    n = a.shape[-1]
    size = 2 * max_shift + 1
    out = np.full((size, size), np.nan)
    norm = np.sqrt(np.nanmean(a**2) * np.nanmean(b**2))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("slope maps have no signal")
    for iy, sy in enumerate(range(-max_shift, max_shift + 1)):
        for ix, sx in enumerate(range(-max_shift, max_shift + 1)):
            ya = slice(max(0, -sy), min(n, n - sy))
            xa = slice(max(0, -sx), min(n, n - sx))
            yb = slice(max(0, sy), min(n, n + sy))
            xb = slice(max(0, sx), min(n, n + sx))
            prod = a[:, ya, xa] * b[:, yb, xb]
            if np.isfinite(prod).sum() >= 8:
                out[iy, ix] = np.nanmean(prod) / norm
    return out


def _gaussian_subpixel(cm: float, c0: float, cp: float) -> float:
    """Three-point Gaussian peak interpolation (falls back to parabolic)."""
    if min(cm, c0, cp) > 0:
        lm, l0, lp = np.log(cm), np.log(c0), np.log(cp)
        den = lm - 2 * l0 + lp
    else:
        lm, l0, lp = cm, c0, cp
        den = cm - 2 * c0 + cp
    if not np.isfinite(den) or den >= 0:
        return 0.0
    return float(np.clip(0.5 * (lm - lp) / den, -0.5, 0.5))


def _peak(corr: Array) -> tuple[float, float, float, bool]:
    """Sub-pixel peak (sx, sy, height, on_border) of a correlation map."""
    k = corr.shape[0] // 2
    filled = np.where(np.isfinite(corr), corr, -np.inf)
    iy, ix = np.unravel_index(np.argmax(filled), corr.shape)
    border = iy in (0, corr.shape[0] - 1) or ix in (0, corr.shape[1] - 1)
    fy = fx = 0.0
    if not border:
        fy = _gaussian_subpixel(corr[iy - 1, ix], corr[iy, ix], corr[iy + 1, ix])
        fx = _gaussian_subpixel(corr[iy, ix - 1], corr[iy, ix], corr[iy, ix + 1])
    return ix - k + fx, iy - k + fy, float(corr[iy, ix]), border


def estimate_wind(
    frames: Sequence[Array],
    dt: float,
    pitch: float,
    lags: Sequence[int] = (1, 2, 4, 8),
    max_shift: int = 5,
) -> WindEstimate:
    """Estimate ground-layer wind velocity from a sequence of slope maps.

    The correlation peak is located for several frame lags; the velocity is
    the least-squares slope of peak displacement versus time delay. Using
    several lags averages out the sub-aperture "pixel-locking" bias of any
    single sub-pixel peak estimate. Lags whose peak hits the search border
    (layer moved too far) are discarded.

    Parameters
    ----------
    frames:
        Sequence of ``(2, n, n)`` slope maps sampled every ``dt`` seconds.
    dt:
        Frame interval [s].
    pitch:
        Sub-aperture size [m].
    lags:
        Frame lags to correlate.
    max_shift:
        Search radius in sub-apertures.
    """
    taus: list[float] = []
    sxs: list[float] = []
    sys_: list[float] = []
    peaks: list[float] = []

    def fit() -> tuple[float, float]:
        tau = np.asarray(taus)
        w = np.asarray(peaks).clip(1e-6)
        denom = np.sum(w * tau**2)
        return (
            float(np.sum(w * tau * np.asarray(sxs)) / denom),
            float(np.sum(w * tau * np.asarray(sys_)) / denom),
        )

    for lag in sorted(lags):
        if lag < 1 or len(frames) <= lag:
            continue
        tau = lag * dt
        if taus:
            # Predict where the peak should be from the shorter lags; skip lags
            # whose true peak would leave the search window (aliasing risk).
            vx, vy = fit()
            px, py = vx * tau / pitch, vy * tau / pitch
            if max(abs(px), abs(py)) > max_shift - 1:
                break
        acc = sum(slope_cross_correlation(frames[i], frames[i + lag], max_shift) for i in range(len(frames) - lag)) / (
            len(frames) - lag
        )
        sx, sy, height, border = _peak(acc)
        if border or (taus and np.hypot(sx - px, sy - py) > 1.0):
            continue
        taus.append(tau)
        sxs.append(sx * pitch)
        sys_.append(sy * pitch)
        peaks.append(height)
    if not taus:
        raise ValueError("no usable lag: increase max_shift or reduce lags/dt")
    vx, vy = fit()
    return WindEstimate(vx, vy, float(np.mean(peaks)))

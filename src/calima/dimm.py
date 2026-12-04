"""Differential Image Motion Monitor (DIMM).

A DIMM observes one star through two small apertures (diameter ``d``)
separated by a baseline ``B``. Telescope shake moves both images together
and cancels in their *difference*; the variance of the differential motion
depends only on the turbulence, which makes the DIMM the reference seeing
monitor at observatories worldwide.

Response coefficients follow Tokovinin (2002, PASP 114, 1156) for Z-tilt
(least-squares wavefront tilt), which is what :meth:`DIMM.tilts` measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

RAD_TO_ARCSEC = 180.0 / np.pi * 3600.0

__all__ = ["DIMM", "DimmResult", "response_coefficients", "seeing_arcsec", "RAD_TO_ARCSEC"]


def response_coefficients(baseline: float, diameter: float) -> tuple[float, float]:
    """Longitudinal and transverse Z-tilt response coefficients (K_l, K_t)."""
    b = baseline / diameter
    if b <= 1:
        raise ValueError("baseline must exceed the aperture diameter")
    k_l = 0.364 * (1 - 0.532 * b ** (-1 / 3) - 0.024 * b ** (-7 / 3))
    k_t = 0.364 * (1 - 0.798 * b ** (-1 / 3) + 0.018 * b ** (-7 / 3))
    return k_l, k_t


def seeing_arcsec(r0: float | Array, wavelength: float = 500e-9) -> float | Array:
    """Seeing FWHM of a long exposure, 0.98 lambda / r0, in arcseconds."""
    return 0.98 * wavelength / np.asarray(r0) * RAD_TO_ARCSEC


@dataclass(frozen=True)
class DimmResult:
    r0: float
    r0_longitudinal: float
    r0_transverse: float
    seeing: float
    n_samples: int


@dataclass
class DIMM:
    """Two-aperture DIMM acting on sampled phase screens.

    Parameters
    ----------
    diameter:
        Sub-aperture diameter ``d`` in metres.
    baseline:
        Centre-to-centre separation ``B`` in metres (along x).
    wavelength:
        Effective wavelength in metres.
    centroid_noise:
        RMS centroid noise per aperture and axis in radians (on sky).
    """

    diameter: float = 0.08
    baseline: float = 0.25
    wavelength: float = 500e-9
    centroid_noise: float = 0.0
    k_l: float = field(init=False)
    k_t: float = field(init=False)

    def __post_init__(self) -> None:
        self.k_l, self.k_t = response_coefficients(self.baseline, self.diameter)

    def _aperture(self, dx: float) -> tuple[NDArray[np.bool_], Array, Array, int]:
        n = int(np.ceil(self.diameter / dx)) + 2
        c = (np.arange(n) - (n - 1) / 2) * dx
        yy, xx = np.meshgrid(c, c, indexing="ij")
        mask = np.hypot(xx, yy) <= self.diameter / 2
        x = xx[mask]
        y = yy[mask]
        return mask, x - x.mean(), y - y.mean(), n

    def tilts(self, screen: Array, dx: float, centre: tuple[int, int]) -> Array:
        """Z-tilt angles (x, y) [rad] of one aperture centred at pixel ``centre``."""
        mask, x, y, n = self._aperture(dx)
        r0, c0 = centre[0] - n // 2, centre[1] - n // 2
        if r0 < 0 or c0 < 0 or r0 + n > screen.shape[0] or c0 + n > screen.shape[1]:
            raise ValueError("aperture falls outside the screen")
        ph = screen[r0 : r0 + n, c0 : c0 + n][mask]
        ph = ph - ph.mean()
        gx = (x * ph).sum() / (x * x).sum()
        gy = (y * ph).sum() / (y * y).sum()
        return np.array([gx, gy]) * self.wavelength / (2 * np.pi)

    def differential_motion(
        self,
        screen: Array,
        dx: float,
        n_pairs: int = 4,
        rng: np.random.Generator | int | None = None,
    ) -> Array:
        """Sample differential motion for ``n_pairs`` well-separated aperture pairs.

        Returns an array of shape ``(n_pairs, 2)``: (longitudinal, transverse)
        differential angles in radians, including centroid noise.
        """
        rng = np.random.default_rng(rng)
        n = screen.shape[0]
        sep = int(round(self.baseline / dx))
        margin = int(np.ceil(self.diameter / dx)) + 2
        span = n - 2 * margin - sep
        if span <= 0:
            raise ValueError("screen too small for this DIMM geometry")
        rows = np.linspace(margin, n - margin, n_pairs + 2)[1:-1].astype(int)
        out = np.empty((n_pairs, 2))
        for i, row in enumerate(rows):
            col = margin + (i * span) // max(n_pairs, 1)
            a = self.tilts(screen, dx, (row, col))
            b = self.tilts(screen, dx, (row, col + sep))
            if self.centroid_noise > 0:
                a = a + rng.normal(0, self.centroid_noise, 2)
                b = b + rng.normal(0, self.centroid_noise, 2)
            out[i] = b - a
        return out

    def estimate(self, motion: Array) -> DimmResult:
        """Estimate r0 from an ``(N, 2)`` array of differential motions."""
        motion = np.asarray(motion, dtype=np.float64)
        if motion.ndim != 2 or motion.shape[1] != 2 or len(motion) < 2:
            raise ValueError("motion must have shape (N >= 2, 2)")
        noise_var = 2 * self.centroid_noise**2
        var = motion.var(axis=0, ddof=1) - noise_var
        var = np.clip(var, 1e-30, None)
        lam, d = self.wavelength, self.diameter
        r0_l = float((self.k_l * lam**2 * d ** (-1 / 3) / var[0]) ** (3 / 5))
        r0_t = float((self.k_t * lam**2 * d ** (-1 / 3) / var[1]) ** (3 / 5))
        r0 = float(np.sqrt(r0_l * r0_t))
        return DimmResult(r0, r0_l, r0_t, float(seeing_arcsec(r0, lam)), len(motion))

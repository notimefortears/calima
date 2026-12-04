"""Shack-Hartmann wavefront sensor model.

Two measurement modes:

``geometric``
    Least-squares plane fit of the phase over the illuminated pixels of each
    sub-aperture (Z-tilt). Linear, noise-free, fast.
``diffractive``
    Each sub-aperture field is propagated to its focal plane with an FFT; the
    spot centroid (G-tilt) is converted back to a phase gradient. Supports
    photon (Poisson) and read (Gaussian) noise.

Slopes are returned as mean phase gradients in rad/m. Multiply by
``wavelength / (2 pi)`` to obtain angles of arrival in radians.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .zernike import pupil_grid

Array = NDArray[np.float64]
Mode = Literal["geometric", "diffractive"]

__all__ = ["ShackHartmann"]


@dataclass
class ShackHartmann:
    """Square-grid Shack-Hartmann sensor.

    Parameters
    ----------
    n_sub:
        Sub-apertures across the pupil.
    pupil_px:
        Phase samples across the pupil; must be a multiple of ``n_sub``.
    pupil_diameter:
        Physical pupil diameter in metres.
    pupil_mask:
        Optional boolean illumination mask; defaults to a circular pupil.
    min_illumination:
        Minimum illuminated fraction for a sub-aperture to be valid.
    pad:
        Zero-padding factor of the focal-plane FFT (diffractive mode).
    """

    n_sub: int
    pupil_px: int
    pupil_diameter: float
    pupil_mask: NDArray[np.bool_] | None = None
    min_illumination: float = 0.5
    pad: int = 4
    px_per_sub: int = field(init=False)
    dx: float = field(init=False)
    valid: NDArray[np.bool_] = field(init=False)
    illumination: Array = field(init=False)

    def __post_init__(self) -> None:
        if self.n_sub < 1 or self.pupil_px % self.n_sub:
            raise ValueError("pupil_px must be a positive multiple of n_sub")
        if self.pupil_diameter <= 0:
            raise ValueError("pupil_diameter must be positive")
        self.px_per_sub = self.pupil_px // self.n_sub
        self.dx = self.pupil_diameter / self.pupil_px
        if self.pupil_mask is None:
            self.pupil_mask = pupil_grid(self.pupil_px)[2]
        if self.pupil_mask.shape != (self.pupil_px, self.pupil_px):
            raise ValueError("pupil_mask shape must be (pupil_px, pupil_px)")
        frac = self._subaps(self.pupil_mask.astype(np.float64)).mean(axis=(2, 3))
        self.illumination = frac
        self.valid = frac >= self.min_illumination
        p = self.px_per_sub
        local = (np.arange(p) - (p - 1) / 2) * self.dx
        self._ly, self._lx = np.meshgrid(local, local, indexing="ij")

    # ------------------------------------------------------------------ utils
    @property
    def pitch(self) -> float:
        """Sub-aperture size in metres."""
        return self.pupil_diameter / self.n_sub

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    def _subaps(self, image: Array) -> Array:
        """Reshape ``(N, N)`` into ``(n_sub, n_sub, p, p)``."""
        n, p = self.n_sub, self.px_per_sub
        return image.reshape(n, p, n, p).transpose(0, 2, 1, 3)

    def _check(self, phase: Array) -> None:
        if phase.shape != (self.pupil_px, self.pupil_px):
            raise ValueError(f"phase must have shape ({self.pupil_px}, {self.pupil_px})")

    # ------------------------------------------------------------- geometric
    def _geometric(self, phase: Array) -> tuple[Array, Array]:
        w = self._subaps(self.pupil_mask.astype(np.float64))
        ph = self._subaps(phase)
        sw = w.sum(axis=(2, 3))
        sw_safe = np.where(sw > 0, sw, 1.0)
        mx = (w * self._lx).sum(axis=(2, 3)) / sw_safe
        my = (w * self._ly).sum(axis=(2, 3)) / sw_safe
        mp = (w * ph).sum(axis=(2, 3)) / sw_safe
        x = self._lx - mx[..., None, None]
        y = self._ly - my[..., None, None]
        p = ph - mp[..., None, None]
        sxx = (w * x * x).sum(axis=(2, 3))
        syy = (w * y * y).sum(axis=(2, 3))
        sxy = (w * x * y).sum(axis=(2, 3))
        sxp = (w * x * p).sum(axis=(2, 3))
        syp = (w * y * p).sum(axis=(2, 3))
        det = sxx * syy - sxy**2
        det = np.where(np.abs(det) > 0, det, np.inf)
        gx = (syy * sxp - sxy * syp) / det
        gy = (sxx * syp - sxy * sxp) / det
        return gx, gy

    # ----------------------------------------------------------- diffractive
    def spot_images(
        self,
        phase: Array,
        photons: float | None = None,
        read_noise: float = 0.0,
        rng: np.random.Generator | int | None = None,
    ) -> Array:
        """Focal-plane spot images, shape ``(n_sub, n_sub, pad*p, pad*p)``."""
        self._check(phase)
        rng = np.random.default_rng(rng)
        p, m = self.px_per_sub, self.pad * self.px_per_sub
        field_ = self._subaps(self.pupil_mask * np.exp(1j * phase))
        padded = np.zeros((self.n_sub, self.n_sub, m, m), dtype=np.complex128)
        padded[..., :p, :p] = field_
        img = np.abs(np.fft.fftshift(np.fft.fft2(padded), axes=(2, 3))) ** 2
        if photons is not None:
            total = img.sum(axis=(2, 3), keepdims=True)
            img = rng.poisson(img / np.where(total > 0, total, 1.0) * photons).astype(np.float64)
        if read_noise > 0:
            img = img + rng.normal(0.0, read_noise, img.shape)
        return img

    def _diffractive(self, phase: Array, **noise: object) -> tuple[Array, Array]:
        img = np.clip(self.spot_images(phase, **noise), 0.0, None)  # type: ignore[arg-type]
        m = img.shape[-1]
        k = np.arange(m) - m // 2
        tot = img.sum(axis=(2, 3))
        tot = np.where(tot > 0, tot, 1.0)
        cx = (img.sum(axis=2) * k).sum(axis=-1) / tot
        cy = (img.sum(axis=3) * k).sum(axis=-1) / tot
        scale = 2 * np.pi / (m * self.dx)
        return cx * scale, cy * scale

    # ------------------------------------------------------------------ API
    def slope_maps(self, phase: Array, mode: Mode = "geometric", **noise: object) -> Array:
        """Slopes on the full grid, shape ``(2, n_sub, n_sub)``; NaN where invalid."""
        self._check(phase)
        if mode == "geometric":
            gx, gy = self._geometric(phase)
        elif mode == "diffractive":
            gx, gy = self._diffractive(phase, **noise)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        out = np.stack([gx, gy]).astype(np.float64)
        out[:, ~self.valid] = np.nan
        return out

    def slopes(self, phase: Array, mode: Mode = "geometric", **noise: object) -> Array:
        """Measurement vector ``[sx..., sy...]`` over valid sub-apertures [rad/m]."""
        maps = self.slope_maps(phase, mode, **noise)
        return np.concatenate([maps[0][self.valid], maps[1][self.valid]])

"""Atmospheric phase screens.

Implements the FFT phase-screen method with Lane et al. (1992) subharmonic
compensation for the low spatial frequencies the FFT grid under-samples, plus
a Taylor frozen-flow layer that translates a periodic screen with the wind.

All phases are in radians at the wavelength for which ``r0`` is specified.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

Array = NDArray[np.float64]

__all__ = [
    "von_karman_psd",
    "phase_structure_function_theory",
    "fft_phase_screen",
    "FrozenFlowLayer",
]


def von_karman_psd(f: Array, r0: float, L0: float | None = None) -> Array:
    """Von Kármán phase power spectral density [rad^2 m^2].

    Parameters
    ----------
    f:
        Spatial frequency magnitude in cycles per metre.
    r0:
        Fried parameter in metres.
    L0:
        Outer scale in metres. ``None`` gives the pure Kolmogorov spectrum.
    """
    if r0 <= 0:
        raise ValueError("r0 must be positive")
    f0_sq = 0.0 if L0 is None else (1.0 / L0) ** 2
    with np.errstate(divide="ignore"):
        return 0.023 * r0 ** (-5.0 / 3.0) * (np.asarray(f) ** 2 + f0_sq) ** (-11.0 / 6.0)


def phase_structure_function_theory(r: Array, r0: float) -> Array:
    """Kolmogorov phase structure function D(r) = 6.88 (r / r0)^(5/3) [rad^2]."""
    return 6.88 * (np.asarray(r) / r0) ** (5.0 / 3.0)


def _complex_normal(rng: np.random.Generator, shape: tuple[int, ...]) -> NDArray[np.complex128]:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _subharmonics(n: int, dx: float, r0: float, L0: float | None, rng: np.random.Generator) -> Array:
    """Three levels of 3x3 subharmonics (Lane, Glindemann & Dainty 1992)."""
    size = n * dx
    x = (np.arange(n) - n / 2) * dx
    low = np.zeros((n, n), dtype=np.complex128)
    for p in (1, 2, 3):
        df = 1.0 / (3**p * size)
        fx = np.array([-1.0, 0.0, 1.0]) * df
        fxx, fyy = np.meshgrid(fx, fx)
        psd = von_karman_psd(np.hypot(fxx, fyy), r0, L0)
        psd[1, 1] = 0.0
        cn = _complex_normal(rng, (3, 3)) * np.sqrt(psd) * df
        # exp(i2pi(fx x + fy y)) is separable: build it as an outer product.
        # cn[i, j] pairs fy = fx[i] with fx = fx[j] (meshgrid convention).
        e = np.exp(2j * np.pi * np.outer(fx, x))  # (3, n)
        low += np.einsum("ij,iy,jx->yx", cn, e, e)
    low_r = low.real
    return low_r - low_r.mean()


def fft_phase_screen(
    n: int,
    dx: float,
    r0: float,
    L0: float | None = None,
    *,
    subharmonics: bool = True,
    rng: np.random.Generator | int | None = None,
) -> Array:
    """Generate an ``n x n`` turbulent phase screen [rad].

    Parameters
    ----------
    n:
        Grid size in pixels.
    dx:
        Pixel pitch in metres.
    r0:
        Fried parameter in metres (at the wavelength the phase refers to).
    L0:
        Outer scale in metres, ``None`` for Kolmogorov.
    subharmonics:
        Add low-order subharmonics. Disable to obtain an exactly periodic
        screen (required for seamless frozen-flow wrapping).
    rng:
        Seed or generator for reproducibility.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    if dx <= 0:
        raise ValueError("dx must be positive")
    rng = np.random.default_rng(rng)
    df = 1.0 / (n * dx)
    fx = np.fft.fftfreq(n, dx)
    fxx, fyy = np.meshgrid(fx, fx)
    psd = von_karman_psd(np.hypot(fxx, fyy), r0, L0)
    psd[0, 0] = 0.0
    cn = _complex_normal(rng, (n, n)) * np.sqrt(psd) * df
    screen = np.fft.ifft2(cn).real * n * n
    if subharmonics:
        screen = screen + _subharmonics(n, dx, r0, L0, rng)
    return screen - screen.mean()


@dataclass
class FrozenFlowLayer:
    """A single turbulent layer translated by the wind (Taylor hypothesis).

    The underlying screen is periodic (no subharmonics), so it can be
    sampled at any offset with wrap-around and no seams.
    """

    r0: float
    dx: float
    velocity: tuple[float, float]
    size: int = 512
    L0: float | None = 30.0
    seed: int | None = None
    screen: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.screen = fft_phase_screen(self.size, self.dx, self.r0, self.L0, subharmonics=False, rng=self.seed)

    def window(self, t: float, n: int) -> Array:
        """Return the ``n x n`` phase seen by a fixed pupil at time ``t`` [s].

        A feature located at ``x`` at ``t = 0`` is found at ``x + v t``.
        """
        if n > self.size:
            raise ValueError("window larger than the layer")
        vx, vy = self.velocity
        ox = -vx * t / self.dx
        oy = -vy * t / self.dx
        idx = np.arange(n, dtype=np.float64)
        yy, xx = np.meshgrid(idx + oy, idx + ox, indexing="ij")
        return map_coordinates(self.screen, [yy, xx], order=3, mode="grid-wrap")

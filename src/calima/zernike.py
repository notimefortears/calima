"""Zernike polynomials in Noll ordering, orthonormal over the unit disk."""

from __future__ import annotations

from math import factorial

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

__all__ = ["noll_to_nm", "zernike_radial", "zernike", "pupil_grid", "zernike_basis", "ZERNIKE_NAMES"]

ZERNIKE_NAMES = {
    1: "piston",
    2: "tip",
    3: "tilt",
    4: "defocus",
    5: "oblique astigmatism",
    6: "vertical astigmatism",
    7: "vertical coma",
    8: "horizontal coma",
    9: "vertical trefoil",
    10: "oblique trefoil",
    11: "primary spherical",
}


def noll_to_nm(j: int) -> tuple[int, int]:
    """Convert a Noll index (starting at 1) into radial/azimuthal orders (n, m)."""
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n = 0
    j1 = j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m = (-1) ** j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0))
    return n, m


def zernike_radial(n: int, m: int, rho: Array) -> Array:
    """Radial polynomial R_n^|m|(rho)."""
    m = abs(m)
    if (n - m) % 2:
        return np.zeros_like(rho)
    out = np.zeros_like(rho, dtype=np.float64)
    for k in range((n - m) // 2 + 1):
        coef = (-1) ** k * factorial(n - k) / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
        out += coef * rho ** (n - 2 * k)
    return out


def zernike(j: int, rho: Array, theta: Array) -> Array:
    """Noll-normalised Zernike polynomial Z_j (unit RMS over the unit disk)."""
    n, m = noll_to_nm(j)
    radial = zernike_radial(n, m, rho)
    if m == 0:
        return np.sqrt(n + 1) * radial
    norm = np.sqrt(2 * (n + 1))
    if m > 0:
        return norm * radial * np.cos(m * theta)
    return norm * radial * np.sin(-m * theta)


def pupil_grid(n_px: int, obscuration: float = 0.0) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Polar coordinates over an ``n_px`` square grid and the circular pupil mask.

    Pixel centres are normalised so the pupil edge sits at rho = 1.
    """
    c = (np.arange(n_px) - (n_px - 1) / 2) / (n_px / 2)
    xx, yy = np.meshgrid(c, c)
    rho = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    mask = (rho <= 1.0) & (rho >= obscuration)
    return rho, theta, mask


def zernike_basis(j_max: int, n_px: int, obscuration: float = 0.0) -> tuple[Array, NDArray[np.bool_]]:
    """Stack of Z_1 .. Z_jmax sampled on the pupil (zero outside).

    Returns
    -------
    basis:
        Array of shape ``(j_max, n_px, n_px)``.
    mask:
        Boolean pupil mask of shape ``(n_px, n_px)``.
    """
    rho, theta, mask = pupil_grid(n_px, obscuration)
    basis = np.zeros((j_max, n_px, n_px))
    for j in range(1, j_max + 1):
        basis[j - 1] = np.where(mask, zernike(j, rho, theta), 0.0)
    return basis, mask

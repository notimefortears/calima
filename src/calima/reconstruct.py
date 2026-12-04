"""Modal (Zernike) least-squares wavefront reconstruction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .wfs import Mode, ShackHartmann
from .zernike import zernike_basis

Array = NDArray[np.float64]

__all__ = ["ModalReconstructor"]


class ModalReconstructor:
    """Reconstruct Zernike coefficients from Shack-Hartmann slopes.

    The interaction matrix ``D`` is calibrated by "poking" each Zernike mode
    through the sensor model, exactly as on a real AO bench. The
    reconstructor is its truncated pseudo-inverse.

    Parameters
    ----------
    wfs:
        The sensor model.
    j_max:
        Highest Noll index reconstructed (piston, j = 1, is never sensed).
    mode:
        Sensor mode used for calibration; should match the measurement mode.
    poke:
        Calibration amplitude in rad RMS (small keeps diffractive mode linear).
    rcond:
        Relative singular-value cutoff for the pseudo-inverse.
    """

    def __init__(
        self,
        wfs: ShackHartmann,
        j_max: int = 21,
        mode: Mode = "geometric",
        poke: float = 0.1,
        rcond: float = 1e-3,
    ) -> None:
        if j_max < 2:
            raise ValueError("j_max must be >= 2")
        self.wfs = wfs
        self.j_max = j_max
        self.mode: Mode = mode
        self.basis, self.mask = zernike_basis(j_max, wfs.pupil_px)
        cols = []
        for j in range(2, j_max + 1):
            plus = wfs.slopes(poke * self.basis[j - 1], mode)
            minus = wfs.slopes(-poke * self.basis[j - 1], mode)
            cols.append((plus - minus) / (2 * poke))
        self.interaction = np.stack(cols, axis=1)
        u, s, vt = np.linalg.svd(self.interaction, full_matrices=False)
        self.singular_values = s
        keep = s > rcond * s[0]
        self.reconstructor = (vt[keep].T / s[keep]) @ u[:, keep].T

    @property
    def noll_indices(self) -> NDArray[np.int64]:
        return np.arange(2, self.j_max + 1)

    def condition_number(self) -> float:
        return float(self.singular_values[0] / self.singular_values[-1])

    def coefficients(self, slopes: Array) -> Array:
        """Zernike coefficients for Noll 2..j_max [rad RMS]."""
        return self.reconstructor @ slopes

    def phase(self, coeffs: Array) -> Array:
        """Phase map built from coefficients for Noll 2..j_max."""
        return np.tensordot(coeffs, self.basis[1:], axes=1)

    def project(self, phase: Array) -> Array:
        """Ground-truth Zernike projection of a phase map (for validation)."""
        m = self.mask
        return np.array([np.mean(phase[m] * self.basis[j - 1][m]) for j in range(2, self.j_max + 1)])

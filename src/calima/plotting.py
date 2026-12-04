"""Figures for the CLI and README (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pipeline import NightRecord  # noqa: E402
from .reconstruct import ModalReconstructor  # noqa: E402

__all__ = ["plot_night", "plot_wavefront"]


def _col(records: list[NightRecord], name: str) -> np.ndarray:
    return np.array([getattr(r, name) for r in records])


def plot_night(records: list[NightRecord], path: str | Path) -> Path:
    """Four-panel night summary: seeing, wind, turbulence timescales, weather."""
    h = _col(records, "hour")
    fig, ax = plt.subplots(4, 1, figsize=(10, 11), sharex=True, constrained_layout=True)

    ax[0].plot(h, _col(records, "seeing_true"), "-", lw=2, label="truth (Cn² model)")
    ax[0].plot(h, _col(records, "seeing_dimm"), "o", ms=4, label="DIMM estimate")
    ax[0].set_ylabel("seeing FWHM [arcsec]")
    ax[0].set_title("calima: simulated night at a mountain observatory")
    ax[0].legend()

    ax[1].plot(h, _col(records, "ground_wind"), "-", lw=2, label="anemometer")
    ax[1].plot(h, _col(records, "wind_optical"), "s", ms=4, label="optical (Shack-Hartmann)")
    ax[1].set_ylabel("ground wind [m/s]")
    ax[1].legend()

    ax[2].plot(h, _col(records, "tau0_ms"), "-", label="τ0 [ms]")
    ax[2].plot(h, _col(records, "theta0"), "--", label="θ0 [arcsec]")
    ax[2].set_ylabel("AO timescales")
    ax[2].legend()

    ax[3].plot(h, _col(records, "temperature"), "-", label="T [°C]")
    ax3b = ax[3].twinx()
    ax3b.plot(h, _col(records, "jet_wind"), ":", color="tab:red", label="jet wind [m/s]")
    ax[3].set_ylabel("temperature [°C]")
    ax3b.set_ylabel("jet wind [m/s]")
    ax[3].set_xlabel("hours since sunset")
    for a in ax:
        a.grid(alpha=0.3)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_wavefront(
    phase: np.ndarray,
    slope_maps: np.ndarray,
    recon: ModalReconstructor,
    coeffs: np.ndarray,
    path: str | Path,
) -> Path:
    """Input phase, measured slopes, reconstruction, residual and modal spectrum."""
    mask = recon.mask
    true = np.where(mask, phase - phase[mask].mean(), np.nan)
    rec = np.where(mask, recon.phase(coeffs), np.nan)
    res = true - rec
    res -= np.nanmean(res)
    vmax = np.nanmax(np.abs(true))

    fig = plt.figure(figsize=(13, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)
    panels = [(true, "turbulent phase [rad]"), (rec, f"reconstruction (j ≤ {recon.j_max})"), (res, "residual")]
    for k, (img, title) in enumerate(panels):
        a = fig.add_subplot(gs[0, k])
        im = a.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        a.set_title(f"{title}\nRMS {np.nanstd(img):.2f} rad")
        a.axis("off")
        fig.colorbar(im, ax=a, shrink=0.8)

    a = fig.add_subplot(gs[0, 3])
    n = slope_maps.shape[-1]
    yy, xx = np.mgrid[0:n, 0:n]
    a.quiver(xx, yy, slope_maps[0], slope_maps[1], color="k")
    a.set_aspect("equal")
    a.set_title("Shack-Hartmann slopes")
    a.axis("off")

    a = fig.add_subplot(gs[1, :])
    j = recon.noll_indices
    truth = recon.project(phase)
    a.bar(j - 0.2, np.abs(truth), 0.4, label="true projection")
    a.bar(j + 0.2, np.abs(coeffs), 0.4, label="reconstructed")
    a.set_xlabel("Noll index j")
    a.set_ylabel("|a_j| [rad RMS]")
    a.set_yscale("log")
    a.legend()
    a.grid(alpha=0.3)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path

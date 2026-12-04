"""End-to-end site-monitoring simulation.

For every weather-station record of a night:

1. weather -> Cn^2(h) -> ground-truth r0, seeing, theta0, tau0
2. a simulated DIMM observes phase screens drawn at that r0 and estimates
   the seeing back from differential image motion (with centroid noise)
3. a simulated Shack-Hartmann sensor watches the ground layer blow across
   the pupil and recovers the wind vector optically (frozen-flow
   cross-correlation), to be compared with the station anemometer
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .atmosphere import WeatherSample, profile_from_weather, synthetic_night
from .dimm import DIMM, RAD_TO_ARCSEC
from .phase_screen import FrozenFlowLayer, fft_phase_screen
from .wfs import ShackHartmann
from .wind import estimate_wind

__all__ = ["NightConfig", "NightRecord", "simulate_night", "write_csv"]


@dataclass
class NightConfig:
    hours: float = 10.0
    step_minutes: float = 15.0
    seed: int = 42
    wavelength: float = 500e-9
    # DIMM
    dimm_diameter: float = 0.08
    dimm_baseline: float = 0.25
    centroid_noise_arcsec: float = 0.02
    screens_per_sample: int = 10
    pairs_per_screen: int = 6
    screen_px: int = 512
    screen_dx: float = 0.005
    # Optical anemometer (Shack-Hartmann)
    telescope_diameter: float = 1.0
    n_sub: int = 16
    pupil_px: int = 128
    frame_dt: float = 0.005
    frames: int = 16
    max_shift: int = 5


@dataclass(frozen=True)
class NightRecord:
    hour: float
    ground_wind: float
    wind_direction: float
    temperature: float
    dT_dz: float
    jet_wind: float
    r0_true: float
    seeing_true: float
    theta0: float
    tau0_ms: float
    ground_fraction: float
    r0_dimm: float
    seeing_dimm: float
    wind_optical: float
    wind_direction_optical: float


def _dimm_measure(cfg: NightConfig, dimm: DIMM, r0: float, rng: np.random.Generator) -> tuple[float, float]:
    motion = np.concatenate(
        [
            dimm.differential_motion(
                fft_phase_screen(cfg.screen_px, cfg.screen_dx, r0, rng=rng),
                cfg.screen_dx,
                n_pairs=cfg.pairs_per_screen,
                rng=rng,
            )
            for _ in range(cfg.screens_per_sample)
        ]
    )
    res = dimm.estimate(motion)
    return res.r0, res.seeing


def _optical_wind(cfg: NightConfig, wfs: ShackHartmann, sample: WeatherSample, seed: int) -> tuple[float, float]:
    layer = FrozenFlowLayer(r0=0.15, dx=wfs.dx, velocity=sample.wind_vector, seed=seed)
    frames = [wfs.slope_maps(layer.window(k * cfg.frame_dt, wfs.pupil_px)) for k in range(cfg.frames)]
    est = estimate_wind(frames, cfg.frame_dt, wfs.pitch, max_shift=cfg.max_shift)
    return est.speed, est.direction


def simulate_night(
    cfg: NightConfig | None = None,
    weather: list[WeatherSample] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[NightRecord]:
    """Run the full pipeline and return one record per weather sample."""
    cfg = cfg or NightConfig()
    rng = np.random.default_rng(cfg.seed)
    weather = weather or synthetic_night(cfg.hours, cfg.step_minutes, rng)
    dimm = DIMM(
        cfg.dimm_diameter,
        cfg.dimm_baseline,
        cfg.wavelength,
        centroid_noise=cfg.centroid_noise_arcsec / RAD_TO_ARCSEC,
    )
    wfs = ShackHartmann(cfg.n_sub, cfg.pupil_px, cfg.telescope_diameter)
    records = []
    for i, w in enumerate(weather):
        prof = profile_from_weather(w)
        r0 = prof.r0(cfg.wavelength)
        r0_dimm, seeing_dimm = _dimm_measure(cfg, dimm, r0, rng)
        v_opt, dir_opt = _optical_wind(cfg, wfs, w, seed=int(rng.integers(2**31)))
        records.append(
            NightRecord(
                hour=w.hour,
                ground_wind=w.ground_wind,
                wind_direction=w.wind_direction,
                temperature=w.temperature,
                dT_dz=w.dT_dz,
                jet_wind=w.jet_wind,
                r0_true=r0,
                seeing_true=prof.seeing(cfg.wavelength),
                theta0=prof.theta0(cfg.wavelength),
                tau0_ms=prof.tau0(cfg.wavelength) * 1e3,
                ground_fraction=prof.ground_fraction(),
                r0_dimm=r0_dimm,
                seeing_dimm=seeing_dimm,
                wind_optical=v_opt,
                wind_direction_optical=dir_opt,
            )
        )
        if progress:
            progress(i + 1, len(weather))
    return records


def write_csv(records: list[NightRecord], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in records]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" for k, v in row.items()})
    return path

"""Command-line interface: ``calima night | wfs | profile``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .atmosphere import WeatherSample, profile_from_weather


def _cmd_night(args: argparse.Namespace) -> int:
    from .pipeline import NightConfig, simulate_night, write_csv
    from .plotting import plot_night

    cfg = NightConfig(hours=args.hours, step_minutes=args.step, seed=args.seed)

    def progress(i: int, n: int) -> None:
        print(f"\r  simulating {i}/{n} weather records", end="", file=sys.stderr, flush=True)

    records = simulate_night(cfg, progress=progress)
    print(file=sys.stderr)
    out = Path(args.out)
    csv_path = write_csv(records, out / "night.csv")
    png_path = plot_night(records, out / "night.png")

    s_true = np.array([r.seeing_true for r in records])
    s_dimm = np.array([r.seeing_dimm for r in records])
    w_true = np.array([r.ground_wind for r in records])
    w_opt = np.array([r.wind_optical for r in records])
    print(f"records            : {len(records)}")
    print(f"median seeing      : {np.median(s_true):.2f} arcsec (truth)  {np.median(s_dimm):.2f} (DIMM)")
    print(f"DIMM seeing error  : {np.mean(np.abs(s_dimm / s_true - 1)) * 100:.1f} % mean abs")
    print(f"optical wind error : {np.sqrt(np.mean((w_opt - w_true) ** 2)):.2f} m/s RMS")
    print(f"wrote {csv_path} and {png_path}")
    return 0


def _cmd_wfs(args: argparse.Namespace) -> int:
    from .phase_screen import fft_phase_screen
    from .plotting import plot_wavefront
    from .reconstruct import ModalReconstructor
    from .wfs import ShackHartmann

    wfs = ShackHartmann(args.n_sub, args.n_sub * args.px_per_sub, args.diameter)
    recon = ModalReconstructor(wfs, j_max=args.j_max, mode=args.mode)
    screen = fft_phase_screen(wfs.pupil_px, wfs.dx, args.r0, L0=args.L0, rng=args.seed)
    noise = {"photons": args.photons, "rng": args.seed} if args.mode == "diffractive" else {}
    maps = wfs.slope_maps(screen, args.mode, **noise)
    slopes = np.concatenate([maps[0][wfs.valid], maps[1][wfs.valid]])
    coeffs = recon.coefficients(slopes)
    path = plot_wavefront(screen, maps, recon, coeffs, Path(args.out) / "wavefront.png")
    truth = recon.project(screen)
    err = np.sqrt(np.sum((coeffs - truth) ** 2) / np.sum(truth**2))
    print(f"valid sub-apertures : {wfs.n_valid}/{args.n_sub**2}")
    print(f"interaction matrix  : {recon.interaction.shape}, cond = {recon.condition_number():.1f}")
    print(f"modal error         : {err * 100:.1f} % (relative, Noll 2..{args.j_max})")
    print(f"wrote {path}")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    w = WeatherSample(0.0, args.wind, 0.0, args.temperature, args.dTdz, args.jet)
    p = profile_from_weather(w)
    print(f"r0      : {p.r0(args.wavelength) * 100:.1f} cm @ {args.wavelength * 1e9:.0f} nm")
    print(f"seeing  : {p.seeing(args.wavelength):.2f} arcsec")
    print(f"theta0  : {p.theta0(args.wavelength):.2f} arcsec")
    print(f"tau0    : {p.tau0(args.wavelength) * 1e3:.2f} ms")
    print(f"ground  : {p.ground_fraction() * 100:.0f} % of turbulence below 500 m")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="calima", description="Atmospheric seeing & wavefront-sensing toolkit")
    p.add_argument("--version", action="version", version=f"calima {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("night", help="simulate a full night of site monitoring")
    n.add_argument("--hours", type=float, default=10.0)
    n.add_argument("--step", type=float, default=15.0, help="minutes between weather records")
    n.add_argument("--seed", type=int, default=42)
    n.add_argument("--out", default="results")
    n.set_defaults(func=_cmd_night)

    w = sub.add_parser("wfs", help="Shack-Hartmann measurement + Zernike reconstruction demo")
    w.add_argument("--r0", type=float, default=0.15)
    w.add_argument("--L0", type=float, default=25.0)
    w.add_argument("--diameter", type=float, default=1.0)
    w.add_argument("--n-sub", type=int, default=16)
    w.add_argument("--px-per-sub", type=int, default=8)
    w.add_argument("--j-max", type=int, default=45)
    w.add_argument("--mode", choices=["geometric", "diffractive"], default="diffractive")
    w.add_argument("--photons", type=float, default=2000.0, help="photons per sub-aperture")
    w.add_argument("--seed", type=int, default=7)
    w.add_argument("--out", default="results")
    w.set_defaults(func=_cmd_wfs)

    pr = sub.add_parser("profile", help="turbulence parameters for one weather reading")
    pr.add_argument("--wind", type=float, default=5.0, help="ground wind [m/s]")
    pr.add_argument("--jet", type=float, default=30.0, help="jet-stream wind [m/s]")
    pr.add_argument("--dTdz", type=float, default=-0.05, help="temperature gradient [K/m]")
    pr.add_argument("--temperature", type=float, default=8.0)
    pr.add_argument("--wavelength", type=float, default=500e-9)
    pr.set_defaults(func=_cmd_profile)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

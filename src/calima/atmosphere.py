"""From weather-station data to optical turbulence.

Maps surface/upper-air weather (ground wind, jet-stream wind, temperature
gradient) to a Cn^2(h) profile using a site-scaled Hufnagel-Valley model and
a Bufton wind profile, then integrates the classical turbulence parameters:

* Fried parameter r0 and seeing
* isoplanatic angle theta0
* coherence time tau0

The weather -> ground-layer mapping is an *empirical, illustrative* model,
not a calibrated site model; it is isolated in :func:`ground_layer_strength`
so it can be replaced by a fit to real station + DIMM data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .dimm import RAD_TO_ARCSEC

Array = NDArray[np.float64]

__all__ = [
    "WeatherSample",
    "TurbulenceProfile",
    "hufnagel_valley",
    "bufton_wind",
    "ground_layer_strength",
    "profile_from_weather",
    "synthetic_night",
]


@dataclass(frozen=True)
class WeatherSample:
    """One weather-station record.

    Attributes
    ----------
    hour:
        Hours since sunset.
    ground_wind:
        10 m wind speed [m/s].
    wind_direction:
        Direction the wind blows *towards*, degrees from +x (east), CCW.
    temperature:
        Air temperature [deg C].
    dT_dz:
        Near-ground vertical temperature gradient [K/m]; negative = unstable.
    jet_wind:
        Wind speed at ~200 hPa from a forecast/radiosonde [m/s].
    """

    hour: float
    ground_wind: float
    wind_direction: float
    temperature: float
    dT_dz: float
    jet_wind: float

    @property
    def wind_vector(self) -> tuple[float, float]:
        a = np.deg2rad(self.wind_direction)
        return float(self.ground_wind * np.cos(a)), float(self.ground_wind * np.sin(a))


def hufnagel_valley(h: Array, v_rms: float = 21.0, A: float = 1.7e-14, boundary: float = 2.7e-16) -> Array:
    """Hufnagel-Valley Cn^2 profile [m^-2/3] at height ``h`` above ground [m]."""
    h = np.asarray(h, dtype=np.float64)
    return (
        0.00594 * (v_rms / 27.0) ** 2 * (1e-5 * h) ** 10 * np.exp(-h / 1000.0)
        + boundary * np.exp(-h / 1500.0)
        + A * np.exp(-h / 100.0)
    )


def bufton_wind(h: Array, v_ground: float, v_jet: float, h_jet: float = 9400.0, width: float = 4800.0) -> Array:
    """Bufton wind-speed profile [m/s] peaking at the jet-stream altitude."""
    h = np.asarray(h, dtype=np.float64)
    return v_ground + (v_jet - v_ground) * np.exp(-(((h - h_jet) / width) ** 2))


def ground_layer_strength(ground_wind: float, dT_dz: float, base: float = 2.0e-15) -> float:
    """Empirical ground-layer Cn^2 amplitude A [m^-2/3].

    Turbulence near the ground grows with mechanical shear (wind) and with
    thermal instability (|dT/dz|). Coefficients are illustrative.
    """
    shear = 1.0 + (ground_wind / 10.0) ** 2
    thermal = 1.0 + 8.0 * abs(dT_dz)
    return base * shear * thermal


@dataclass(frozen=True)
class TurbulenceProfile:
    heights: Array
    cn2: Array
    wind: Array

    def _int(self, y: Array) -> float:
        return float(np.trapezoid(y, self.heights))

    def r0(self, wavelength: float = 500e-9, zenith_deg: float = 0.0) -> float:
        """Fried parameter [m]."""
        k = 2 * np.pi / wavelength
        sec = 1.0 / np.cos(np.deg2rad(zenith_deg))
        return (0.423 * k**2 * sec * self._int(self.cn2)) ** (-3 / 5)

    def seeing(self, wavelength: float = 500e-9, zenith_deg: float = 0.0) -> float:
        """Seeing FWHM [arcsec]."""
        return 0.98 * wavelength / self.r0(wavelength, zenith_deg) * RAD_TO_ARCSEC

    def theta0(self, wavelength: float = 500e-9) -> float:
        """Isoplanatic angle at zenith [arcsec]."""
        k = 2 * np.pi / wavelength
        rad = (2.914 * k**2 * self._int(self.cn2 * self.heights ** (5 / 3))) ** (-3 / 5)
        return rad * RAD_TO_ARCSEC

    def effective_wind(self) -> float:
        """Turbulence-weighted wind speed v_bar_5/3 [m/s]."""
        return (self._int(self.cn2 * np.abs(self.wind) ** (5 / 3)) / self._int(self.cn2)) ** (3 / 5)

    def tau0(self, wavelength: float = 500e-9) -> float:
        """Coherence time [s]: 0.314 r0 / v_bar."""
        return 0.314 * self.r0(wavelength) / self.effective_wind()

    def ground_fraction(self, below: float = 500.0) -> float:
        """Fraction of the integrated Cn^2 below ``below`` metres."""
        m = self.heights <= below
        return float(np.trapezoid(self.cn2[m], self.heights[m]) / self._int(self.cn2))


def profile_from_weather(sample: WeatherSample, h_max: float = 25_000.0, n: int = 4000) -> TurbulenceProfile:
    """Build a Cn^2 + wind profile for one weather record."""
    h = np.linspace(0.0, h_max, n)
    v_rms = 0.8 * sample.jet_wind
    cn2 = hufnagel_valley(
        h,
        v_rms=v_rms,
        A=ground_layer_strength(sample.ground_wind, sample.dT_dz),
        boundary=5e-17,
    )
    wind = bufton_wind(h, max(sample.ground_wind, 0.5), sample.jet_wind)
    return TurbulenceProfile(h, cn2, wind)


def synthetic_night(
    hours: float = 10.0,
    step_minutes: float = 10.0,
    rng: np.random.Generator | int | None = None,
) -> list[WeatherSample]:
    """A plausible night of weather at a high mountain site.

    Ground wind follows a smooth random walk with a gust episode; the
    atmosphere cools and stabilises after sunset; the jet stream drifts.
    """
    rng = np.random.default_rng(rng)
    t = np.arange(0.0, hours + 1e-9, step_minutes / 60.0)
    k = len(t)

    def smooth_noise(scale: float, corr: int) -> Array:
        w = rng.normal(0.0, scale, k + 2 * corr)
        kern = np.hanning(2 * corr + 1)
        return np.convolve(w, kern / kern.sum(), mode="same")[corr : corr + k]

    gust_centre = rng.uniform(0.35, 0.75) * hours
    gust = 6.0 * np.exp(-(((t - gust_centre) / 0.8) ** 2))
    ground = np.clip(4.0 + gust + 2.5 * smooth_noise(1.0, 6), 0.3, None)
    direction = (rng.uniform(0, 360) + 25.0 * np.cumsum(smooth_noise(0.15, 4))) % 360
    temperature = 9.0 - 0.45 * t + smooth_noise(0.6, 5)
    dT_dz = -0.15 * np.exp(-t / 1.5) + 0.02 + 0.05 * smooth_noise(1.0, 5)
    jet = np.clip(rng.uniform(20, 40) + 3.0 * t / hours * rng.normal() + 4.0 * smooth_noise(1.0, 8), 5, None)
    return [
        WeatherSample(
            float(t[i]), float(ground[i]), float(direction[i]), float(temperature[i]), float(dT_dz[i]), float(jet[i])
        )
        for i in range(k)
    ]

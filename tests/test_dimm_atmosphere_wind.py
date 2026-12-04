import numpy as np
import pytest

from calima.atmosphere import WeatherSample, hufnagel_valley, profile_from_weather, synthetic_night
from calima.dimm import DIMM, RAD_TO_ARCSEC, response_coefficients, seeing_arcsec
from calima.phase_screen import FrozenFlowLayer, fft_phase_screen
from calima.pipeline import NightConfig, simulate_night, write_csv
from calima.wfs import ShackHartmann
from calima.wind import estimate_wind


# ----------------------------------------------------------------- DIMM
@pytest.mark.parametrize("r0", [0.07, 0.15])
def test_dimm_recovers_r0(r0):
    dimm = DIMM(diameter=0.08, baseline=0.25)
    dx = 0.005
    motion = np.concatenate(
        [dimm.differential_motion(fft_phase_screen(512, dx, r0, rng=100 + k), dx, n_pairs=6) for k in range(40)]
    )
    est = dimm.estimate(motion)
    assert est.r0 == pytest.approx(r0, rel=0.2)


def test_dimm_noise_is_debiased():
    dimm = DIMM(centroid_noise=0.05 / RAD_TO_ARCSEC)
    rng = np.random.default_rng(0)
    r0 = 0.1
    k_l, k_t = response_coefficients(dimm.baseline, dimm.diameter)
    sig = np.sqrt(np.array([k_l, k_t]) * dimm.wavelength**2 * dimm.diameter ** (-1 / 3) * r0 ** (-5 / 3))
    motion = rng.normal(0, np.sqrt(sig**2 + 2 * dimm.centroid_noise**2), (20000, 2))
    assert dimm.estimate(motion).r0 == pytest.approx(r0, rel=0.03)


def test_longitudinal_response_exceeds_transverse():
    k_l, k_t = response_coefficients(0.25, 0.08)
    assert k_l > k_t > 0


def test_seeing_formula():
    assert seeing_arcsec(0.1) == pytest.approx(1.01, abs=0.01)


# ----------------------------------------------------------- atmosphere
def test_profile_parameters_are_physical():
    p = profile_from_weather(WeatherSample(0, 5.0, 0, 8, -0.05, 30))
    assert 0.03 < p.r0() < 0.3
    assert p.r0(2.2e-6) == pytest.approx(p.r0() * (2.2e-6 / 500e-9) ** 1.2, rel=1e-9)
    assert 0.5 < p.tau0() * 1e3 < 20
    assert 0.5 < p.theta0() < 5
    assert 0 < p.ground_fraction() < 1


def test_more_wind_means_worse_seeing():
    calm = profile_from_weather(WeatherSample(0, 2.0, 0, 8, 0.0, 25))
    windy = profile_from_weather(WeatherSample(0, 14.0, 0, 8, 0.0, 25))
    assert windy.seeing() > calm.seeing()
    assert windy.tau0() < calm.tau0()


def test_hv_profile_positive_and_decreasing_near_ground():
    c = hufnagel_valley(np.array([0.0, 100.0, 1000.0]))
    assert np.all(c > 0) and c[0] > c[1] > c[2]


def test_synthetic_night_shape():
    night = synthetic_night(hours=4, step_minutes=30, rng=0)
    assert len(night) == 9
    assert all(s.ground_wind > 0 for s in night)


# ------------------------------------------------------------------ wind
@pytest.mark.parametrize("velocity", [(6.0, -3.0), (-2.0, 8.0), (12.0, 5.0), (-15.0, -10.0)])
def test_optical_wind_estimate(velocity):
    wfs = ShackHartmann(n_sub=16, pupil_px=128, pupil_diameter=1.0)
    layer = FrozenFlowLayer(r0=0.15, dx=wfs.dx, velocity=velocity, seed=3)
    dt = 0.005
    frames = [wfs.slope_maps(layer.window(k * dt, wfs.pupil_px)) for k in range(16)]
    est = estimate_wind(frames, dt, wfs.pitch)
    assert np.hypot(est.vx - velocity[0], est.vy - velocity[1]) < 0.08 * np.hypot(*velocity)


# -------------------------------------------------------------- pipeline
def test_pipeline_smoke(tmp_path):
    cfg = NightConfig(hours=0.5, step_minutes=15, screens_per_sample=4, frames=6, seed=1)
    records = simulate_night(cfg)
    assert len(records) == 3
    for r in records:
        assert r.r0_dimm == pytest.approx(r.r0_true, rel=0.5)
    out = write_csv(records, tmp_path / "night.csv")
    assert out.read_text().count("\n") == 4

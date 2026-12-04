import numpy as np
import pytest

from calima.phase_screen import (
    FrozenFlowLayer,
    fft_phase_screen,
    phase_structure_function_theory,
    von_karman_psd,
)


def test_screen_is_reproducible_and_zero_mean():
    a = fft_phase_screen(64, 0.01, 0.1, rng=3)
    b = fft_phase_screen(64, 0.01, 0.1, rng=3)
    np.testing.assert_array_equal(a, b)
    assert abs(a.mean()) < 1e-10


def test_structure_function_matches_kolmogorov():
    """Ensemble D(r) must follow 6.88 (r/r0)^(5/3) within FFT-method accuracy."""
    r0, n, dx = 0.1, 256, 0.01
    lags = np.array([2, 4, 8, 16])
    d = np.zeros(len(lags))
    n_screens = 30
    for k in range(n_screens):
        s = fft_phase_screen(n, dx, r0, rng=k)
        for i, lag in enumerate(lags):
            d[i] += 0.5 * (np.mean((s[:, lag:] - s[:, :-lag]) ** 2) + np.mean((s[lag:] - s[:-lag]) ** 2))
    ratio = d / n_screens / phase_structure_function_theory(lags * dx, r0)
    assert np.all((ratio > 0.72) & (ratio < 1.1)), ratio


def test_subharmonics_add_low_order_power():
    r0, n, dx = 0.1, 128, 0.01
    var_sh = np.mean([fft_phase_screen(n, dx, r0, rng=k).var() for k in range(20)])
    var_no = np.mean([fft_phase_screen(n, dx, r0, subharmonics=False, rng=k).var() for k in range(20)])
    assert var_sh > 1.3 * var_no


def test_outer_scale_reduces_low_frequency_power():
    f = np.array([0.01, 0.1])
    assert np.all(von_karman_psd(f, 0.1, L0=10.0) < von_karman_psd(f, 0.1))


@pytest.mark.parametrize("bad", [dict(r0=0), dict(dx=-1), dict(n=1)])
def test_invalid_inputs(bad):
    kw = dict(n=16, dx=0.01, r0=0.1) | bad
    with pytest.raises(ValueError):
        fft_phase_screen(**kw)


def test_frozen_flow_translates_with_wind():
    layer = FrozenFlowLayer(r0=0.1, dx=0.01, velocity=(10.0, 0.0), size=128, seed=1)
    w0 = layer.window(0.0, 64)
    w1 = layer.window(0.03, 64)  # 0.3 m = 30 px to the right
    np.testing.assert_allclose(w1[:, 30:], w0[:, :-30], atol=1e-8)

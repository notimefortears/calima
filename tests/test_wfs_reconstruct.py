import numpy as np
import pytest

from calima.reconstruct import ModalReconstructor
from calima.wfs import ShackHartmann
from calima.zernike import zernike_basis


@pytest.fixture(scope="module")
def wfs():
    return ShackHartmann(n_sub=10, pupil_px=80, pupil_diameter=1.0)


def test_pure_tilt_gives_uniform_slopes(wfs):
    g = 3.0  # rad/m
    x = (np.arange(wfs.pupil_px) - wfs.pupil_px / 2) * wfs.dx
    phase = np.tile(g * x, (wfs.pupil_px, 1))
    geo = wfs.slope_maps(phase, "geometric")
    np.testing.assert_allclose(geo[0][wfs.valid], g, rtol=1e-9)
    np.testing.assert_allclose(geo[1][wfs.valid], 0.0, atol=1e-9)
    # Diffractive centroids are exact only for fully illuminated lenslets;
    # vignetted edge lenslets show the well-known truncation bias, which the
    # reconstructor absorbs through calibration.
    full = wfs.illumination == 1.0
    dif = wfs.slope_maps(phase, "diffractive")
    np.testing.assert_allclose(dif[0][full], g, rtol=0.03)
    np.testing.assert_allclose(dif[1][full], 0.0, atol=0.05)


def test_geometric_reconstruction_is_exact_in_span(wfs):
    rng = np.random.default_rng(0)
    recon = ModalReconstructor(wfs, j_max=15)
    basis, _ = zernike_basis(15, wfs.pupil_px)
    a = rng.normal(0, 0.5, 14)
    phase = np.tensordot(a, basis[1:], axes=1)
    np.testing.assert_allclose(recon.coefficients(wfs.slopes(phase)), a, atol=1e-8)


def test_diffractive_reconstruction_with_photon_noise(wfs):
    rng = np.random.default_rng(1)
    recon = ModalReconstructor(wfs, j_max=15, mode="diffractive")
    basis, _ = zernike_basis(15, wfs.pupil_px)
    a = rng.normal(0, 0.4, 14)
    phase = np.tensordot(a, basis[1:], axes=1)
    est = recon.coefficients(wfs.slopes(phase, "diffractive", photons=5000, rng=2))
    assert np.linalg.norm(est - a) / np.linalg.norm(a) < 0.15


def test_invalid_subapertures_are_nan(wfs):
    maps = wfs.slope_maps(np.zeros((wfs.pupil_px, wfs.pupil_px)))
    assert np.isnan(maps[:, ~wfs.valid]).all()
    assert np.isfinite(maps[:, wfs.valid]).all()
    assert not wfs.valid[0, 0] and wfs.valid[5, 5]


def test_rejects_bad_geometry():
    with pytest.raises(ValueError):
        ShackHartmann(n_sub=7, pupil_px=80, pupil_diameter=1.0)
    s = ShackHartmann(n_sub=8, pupil_px=64, pupil_diameter=1.0)
    with pytest.raises(ValueError):
        s.slopes(np.zeros((10, 10)))

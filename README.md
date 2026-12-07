# calima

**Atmospheric seeing monitoring and wavefront sensing in Python, from a weather station reading to the wavefront.**

[![CI](https://github.com/notimefortears/calima/actions/workflows/ci.yml/badge.svg)](https://github.com/notimefortears/calima/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

*Calima* is the warm, dusty haze that blows over the Canary Islands from the Sahara.
On those nights, telescope image quality depends on the air, and this project models that air.

`calima` is a tested, physics-based toolkit that simulates the full measurement chain of an
observatory **site monitor**. It starts with weather-station data, builds an optical turbulence profile from it,
simulates the turbulent wavefront, and then recovers the atmosphere again with simulated optical sensors:

| Sensor | What it measures | How |
|---|---|---|
| **DIMM** (Differential Image Motion Monitor) | seeing, Fried parameter r0 | variance of differential tilt between two sub-apertures |
| **Shack-Hartmann WFS** | wavefront shape (Zernike modes) | lenslet spot centroids → modal least-squares reconstruction |
| **Optical anemometer** | wind velocity of the turbulent layer | space-time cross-correlation of slope maps (frozen flow) |

![Simulated night](docs/images/night.png)

*One simulated night. **Top:** the seeing the DIMM measures closely follows the ground truth computed from the Cn² profile.
**Second panel:** the Shack-Hartmann sensor recovers the wind speed **optically** and matches the station anemometer, gust included.*

---

## Highlights

- **Phase screens:** FFT von Kármán / Kolmogorov screens with Lane subharmonics, plus seamless
  Taylor frozen-flow layers. Validated against the theoretical structure function `D(r) = 6.88 (r/r0)^(5/3)`.
- **Zernike polynomials:** Noll-ordered and orthonormal over the pupil (orthonormality is tested).
- **Shack-Hartmann sensor:** *geometric* mode (Z-tilt plane fit) and *diffractive* mode (FFT spot
  images, Poisson photon noise, read noise, centroiding = G-tilt). Vignetted sub-apertures are handled.
- **Modal reconstructor:** the interaction matrix is calibrated by poking modes, as on a real AO bench,
  with an SVD-truncated pseudo-inverse.
- **DIMM:** Tokovinin (2002) response coefficients, with longitudinal and transverse estimators and
  centroid-noise de-biasing.
- **Weather → turbulence:** a site-scaled Hufnagel–Valley Cn²(h) and Bufton wind profile, integrated to
  **r0, seeing, θ0 (isoplanatic angle) and τ0 (coherence time)**, the parameters an AO system is designed around.
- **Optical anemometry:** multi-lag correlation tracking with outlier rejection that predicts each lag from the shorter ones,
  which removes sub-aperture pixel-locking bias.
- **Engineering:** typed, documented API; 40 pytest tests, most of them checked against physical theory; ruff; GitHub Actions CI; a CLI.

## Results (default config, seed 42)

| Quantity | Result |
|---|---|
| DIMM seeing vs. truth | **6.5 %** mean absolute error over 41 records (statistical, 60 samples/record) |
| Optical wind vs. anemometer | **0.11 m/s** RMS over a 3–10 m/s night |
| Wind estimator range (tests) | 1–18 m/s, any direction, error < 8 % |
| Zernike reconstruction (16×16 SH, j ≤ 45, 2000 photons/lenslet) | **7.4 %** relative modal error, cond(D) = 15 |
| Phase structure function vs. Kolmogorov | within 0.78–0.94 for separations 2–16 px (documented FFT-method limit) |

![Wavefront reconstruction](docs/images/wavefront.png)

*Shack-Hartmann measurement of a von Kármán wavefront (r0 = 15 cm, D = 1 m), reconstructed on 44 Zernike modes.
The residual is the high-order turbulence the sensor cannot see (fitting error).*

## Quickstart

```bash
git clone https://github.com/notimefortears/calima.git
cd calima
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

### CLI

```bash
calima profile --wind 8 --jet 35 --dTdz -0.1   # turbulence parameters from one weather reading
calima wfs --r0 0.12 --j-max 36 --out results  # Shack-Hartmann + Zernike reconstruction figure
calima night --hours 10 --out results          # full night: CSV + 4-panel figure
```

```text
$ calima profile
r0      : 11.0 cm @ 500 nm
seeing  : 0.92 arcsec
theta0  : 1.31 arcsec
tau0    : 2.72 ms
ground  : 62 % of turbulence below 500 m
```

### Python API

```python
import numpy as np
from calima import DIMM, ShackHartmann, ModalReconstructor, fft_phase_screen

# Seeing from a simulated DIMM
dimm = DIMM(diameter=0.08, baseline=0.25)
motion = np.concatenate([
    dimm.differential_motion(fft_phase_screen(512, 0.005, r0=0.10, rng=k), 0.005)
    for k in range(50)
])
print(dimm.estimate(motion))          # DimmResult(r0≈0.10, seeing≈1.0", ...)

# Wavefront sensing
wfs = ShackHartmann(n_sub=16, pupil_px=128, pupil_diameter=1.0)
recon = ModalReconstructor(wfs, j_max=36, mode="diffractive")
phase = fft_phase_screen(128, wfs.dx, r0=0.15, rng=1)
coeffs = recon.coefficients(wfs.slopes(phase, "diffractive", photons=1000))
```

## Architecture

```mermaid
flowchart LR
    W["Weather station<br/>wind, dT/dz, jet stream"] --> A["atmosphere.py<br/>Cn²(h), wind(h)"]
    A -->|"r0, θ0, τ0 truth"| P["phase_screen.py<br/>FFT + subharmonics<br/>frozen flow"]
    P --> D["dimm.py<br/>differential tilt"]
    P --> S["wfs.py<br/>Shack-Hartmann"]
    S --> R["reconstruct.py<br/>Zernike modal LSQ"]
    S --> V["wind.py<br/>slope cross-correlation"]
    D --> O["pipeline.py<br/>CSV + figures"]
    V --> O
    A --> O
```

| Module | Responsibility |
|---|---|
| `phase_screen.py` | von Kármán PSD, FFT + subharmonic screens, frozen-flow layer |
| `zernike.py` | Noll indexing, radial polynomials, pupil basis |
| `wfs.py` | Shack-Hartmann sensor (geometric / diffractive, noise) |
| `reconstruct.py` | interaction matrix, SVD reconstructor, projections |
| `dimm.py` | DIMM geometry, response coefficients, r0 estimator |
| `atmosphere.py` | weather records, Cn² and wind profiles, integrated parameters |
| `wind.py` | optical anemometry by multi-lag correlation |
| `pipeline.py` | end-to-end night simulation |
| `cli.py`, `plotting.py` | command line and figures |

See **[docs/THEORY.md](docs/THEORY.md)** for the physics and equations, and
**[docs/VALIDATION.md](docs/VALIDATION.md)** for how each model is checked.

## Limitations (stated up front)

- The **weather → ground-layer Cn²** mapping (`ground_layer_strength`) is an illustrative empirical
  model. It has **not** been fitted to real site data, and it is isolated in one function so it can be replaced.
- FFT screens with three subharmonic levels still under-represent the structure function by about 10–20 %
  at large separations and near the Nyquist limit. This is a known property of the method.
- The optical anemometer assumes a **single** dominant layer. Multi-layer profiling (SLODAR) needs two
  guide stars and is on the roadmap.
- The wind estimator has a resolution floor of about 0.5 m/s with the default frame rate and lags.

## Roadmap

- [ ] Fit the weather → seeing model on public DIMM and weather archives, and add a seeing **nowcast** (gradient boosting with uncertainty)
- [ ] Multi-layer SLODAR profiling with two guide stars
- [ ] Pyramid and curvature wavefront sensors, plus phase-diversity / phase-retrieval reconstruction
- [ ] GPU backend (CuPy) for large screens
- [ ] Closed-loop AO simulation (integrator controller, deformable-mirror influence functions, Strehl)

## References

1. Fried, D. L. (1966). Optical resolution through a randomly inhomogeneous medium. *JOSA* 56, 1372.
2. Noll, R. J. (1976). Zernike polynomials and atmospheric turbulence. *JOSA* 66, 207.
3. Lane, Glindemann & Dainty (1992). Simulation of a Kolmogorov phase screen. *Waves in Random Media* 2, 209.
4. Sarazin, M. & Roddier, F. (1990). The ESO differential image motion monitor. *A&A* 227, 294.
5. Tokovinin, A. (2002). From differential image motion to seeing. *PASP* 114, 1156.
6. Schmidt, J. D. (2010). *Numerical Simulation of Optical Wave Propagation*. SPIE Press.
7. Hardy, J. W. (1998). *Adaptive Optics for Astronomical Telescopes*. Oxford University Press.

## License

MIT. See [LICENSE](LICENSE).

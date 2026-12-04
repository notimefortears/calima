# Validation

Simulation code is only useful if it is right. Every model in `calima` is checked against an
independent reference (closed-form theory, an exact identity, or a known input), and each check is an
automated test in `tests/`.

| Model | Check | Tolerance | Test |
|---|---|---|---|
| Phase screen | ensemble structure function vs. `6.88 (r/r0)^(5/3)` at 2–16 px | ratio 0.72–1.10 | `test_structure_function_matches_kolmogorov` |
| Phase screen | subharmonics add low-order variance | > 1.3× | `test_subharmonics_add_low_order_power` |
| Phase screen | finite L0 lowers low-frequency PSD | strict | `test_outer_scale_reduces_low_frequency_power` |
| Frozen flow | a 0.03 s step at 10 m/s gives an exact 30 px translation | 1e-8 | `test_frozen_flow_translates_with_wind` |
| Zernike | Noll (n, m) table | exact | `test_noll_ordering` |
| Zernike | Gram matrix over the pupil = identity | 0.02 | `test_basis_is_orthonormal_over_pupil` |
| Shack-Hartmann | pure tilt gives uniform slopes (geometric) | 1e-9 | `test_pure_tilt_gives_uniform_slopes` |
| Shack-Hartmann | pure tilt (diffractive, fully lit lenslets) | 3 % | same |
| Reconstructor | modes in its span recovered exactly (geometric) | 1e-8 | `test_geometric_reconstruction_is_exact_in_span` |
| Reconstructor | diffractive with 5000 photons/lenslet | < 15 % rel. | `test_diffractive_reconstruction_with_photon_noise` |
| DIMM | r0 recovered from simulated screens, r0 = 7 and 15 cm | 20 % | `test_dimm_recovers_r0` |
| DIMM | noise de-biasing with known σ_n, 20k samples | 3 % | `test_dimm_noise_is_debiased` |
| Atmosphere | r0 ∝ λ^(6/5) | 1e-9 | `test_profile_parameters_are_physical` |
| Atmosphere | more wind gives worse seeing and shorter τ0 | strict | `test_more_wind_means_worse_seeing` |
| Wind | 4 velocities from 6.7 to 18 m/s in all quadrants | < 8 % vector error | `test_optical_wind_estimate` |
| Pipeline | end-to-end smoke test and CSV schema | n/a | `test_pipeline_smoke` |

## Measured structure-function accuracy

Averaged over 40 screens with r0 = 10 cm and subharmonics on:

| Grid | 1 px | 2 px | 4 px | 8 px | 16 px | 32 px | 64 px |
|---|---|---|---|---|---|---|---|
| 256 × 1 cm | 0.84 | 0.87 | 0.86 | 0.83 | 0.78 | n/a | n/a |
| 1024 × 2.5 mm | 0.89 | 0.94 | 0.94 | 0.92 | 0.90 | 0.88 | 0.84 |

The 1 px deficit comes from the spectrum cut off above Nyquist. The large-separation deficit comes from
low-frequency power that three subharmonic levels do not fully restore. Both are known properties of the
FFT method (Schmidt 2010, ch. 9). They do not affect the DIMM, which recovers r0 to within its
statistical error, because differential tilt over B = 25 cm is dominated by mid frequencies.

## Reproducing the README numbers

```bash
calima night --out results       # seeing and wind accuracy
calima wfs --out results         # modal reconstruction error
pytest -v                        # the table above
```

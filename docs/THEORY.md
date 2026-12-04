# Theory

This note sums up the physics `calima` implements, with the equations exactly as the code uses them.
Phases are in radians at wavelength λ (default 500 nm) and k = 2π/λ.

## 1. Optical turbulence

Small temperature fluctuations in turbulent air cause refractive-index fluctuations. Their strength
at height *h* is the **refractive-index structure constant** Cn²(h) [m⁻²ᐟ³].

### Fried parameter and seeing

```
r0 = [ 0.423 k² sec(ζ) ∫ Cn²(h) dh ]^(-3/5)
seeing (FWHM) = 0.98 λ / r0
```

r0 is the aperture diameter over which the wavefront RMS error is about 1 rad. It scales as λ^(6/5),
so infrared seeing is better. `TurbulenceProfile.r0` integrates the profile with the trapezoid rule.

### Isoplanatic angle and coherence time

```
θ0 = [ 2.914 k² ∫ Cn²(h) h^(5/3) dh ]^(-3/5)
τ0 = 0.314 r0 / v̄,    v̄ = [ ∫ Cn² |v|^(5/3) dh / ∫ Cn² dh ]^(3/5)
```

θ0 sets the field of view an AO correction is valid over. τ0 sets the bandwidth an AO loop needs.
High-altitude turbulence hurts θ0, and fast wind hurts τ0.

### Profile model

The profile is a site-scaled **Hufnagel–Valley** model:

```
Cn²(h) = 0.00594 (v_rms/27)² (1e-5 h)^10 e^(-h/1000)  +  B e^(-h/1500)  +  A e^(-h/100)
```

- `v_rms = 0.8 × jet-stream wind` drives the tropopause layer.
- `B = 5e-17` is a reduced boundary-layer term, typical of a mountain site above the inversion.
- `A` is the **ground layer**, set from weather by `ground_layer_strength`:
  `A = 2e-15 (1 + (v_ground/10)²) (1 + 8|dT/dz|)`. Wind shear and thermal instability both increase
  near-ground turbulence. This mapping is illustrative and has not been fitted to site data.

The wind profile is **Bufton**'s: `v(h) = v_g + (v_jet − v_g) exp(−((h − 9400)/4800)²)`.

## 2. Phase screens

The von Kármán phase PSD (f in cycles/m) is:

```
Φ(f) = 0.023 r0^(-5/3) (f² + 1/L0²)^(-11/6)
```

**FFT method.** Draw complex white noise `c(f) ~ CN(0, 2)`, weight it by `√Φ(f) Δf`, inverse-FFT it and keep the
real part. Every frequency is a multiple of `Δf = 1/(N dx)`, so the large scales, which hold most of
the power of a Kolmogorov spectrum, are under-sampled.

**Subharmonics (Lane et al. 1992).** Add three levels of 3×3 sub-grid frequencies at `Δf/3^p` and
synthesise them directly. The code builds the plane waves as outer products, so the cost is O(N²).

**Validation.** The phase structure function `D(r) = ⟨[φ(x+r) − φ(x)]²⟩ = 6.88 (r/r0)^(5/3)` for
Kolmogorov turbulence. See [VALIDATION.md](VALIDATION.md).

**Frozen flow.** Taylor's hypothesis says a layer translates rigidly at wind velocity **v**, so
`φ(x, t) = φ(x − v t, 0)`. `FrozenFlowLayer` samples a *periodic* screen (no subharmonics) with
cubic-spline interpolation and wrap-around, which gives sub-pixel motion with no seams.

## 3. Zernike polynomials

The code uses Noll's ordering and normalisation: `Z_j = √(n+1) R_n^m(ρ)` for m = 0, and
`√(2(n+1)) R_n^|m|(ρ) cos/sin(|m|θ)` otherwise. The functions are orthonormal in the mean over the unit disk.
Even j takes cos and odd j takes sin.

## 4. Shack-Hartmann sensor

A lenslet array divides the pupil into `n_sub × n_sub` sub-apertures. Each lenslet forms a spot whose
displacement is proportional to the local wavefront tilt.

- **Geometric mode** fits a least-squares plane to the phase over the illuminated pixels (Z-tilt).
  The fit is solved in closed form, vectorised over all lenslets, and partial illumination is supported.
- **Diffractive mode** propagates the sub-aperture field `P e^{iφ}` to its focal plane with an FFT,
  zero-padded by `pad`. A spot shift of *s* pixels gives `∂φ/∂x = 2π s / (pad · p · dx)`. The centroid
  measures G-tilt (mean gradient). Photon noise is Poisson and read noise is Gaussian.

The sensor returns slopes in rad/m. Multiply by λ/2π to convert them to angles.

## 5. Modal reconstruction

The code pokes each Zernike mode ±a and records the slopes, which gives the interaction matrix `D` (2·n_valid × n_modes).
The reconstructor is the truncated SVD pseudo-inverse `R = V Σ⁻¹ Uᵀ` with singular values below
`rcond · σ_max` discarded. Calibrating in the same mode the sensor measures in absorbs systematic
effects such as centroid truncation bias on vignetted lenslets.

## 6. DIMM

The two apertures (diameter d, separation B, b = B/d) see the same telescope shake, which cancels
in the *differential* motion. For Z-tilt (Tokovinin 2002):

```
σ²_{l,t} = K_{l,t} λ² r0^(-5/3) d^(-1/3)
K_l = 0.364 (1 − 0.532 b^(-1/3) − 0.024 b^(-7/3))     (along the baseline)
K_t = 0.364 (1 − 0.798 b^(-1/3) + 0.018 b^(-7/3))     (perpendicular)
```

Centroid noise of σ_n per aperture adds `2σ_n²` to each differential variance. The estimator subtracts
this term before it inverts for r0. The two axes give independent estimates, and their geometric mean is reported.

## 7. Optical anemometry

Under frozen flow, slope maps taken τ apart are shifted copies of each other. For each lag τ the code:

1. computes the normalised cross-correlation `C(s) = ⟨S_t(r) · S_{t+τ}(r+s)⟩` over valid overlapping
   lenslets, using both slope components, averaged over all frame pairs;
2. locates the peak with 3-point Gaussian sub-pixel interpolation;
3. predicts the next lag's peak position from the velocity fitted so far. Lags whose peak would leave the
   search window, or whose measurement disagrees with the prediction by more than one lenslet, are rejected.
   This prevents aliasing onto spurious peaks.

The velocity is the weighted least-squares slope of displacement against τ. Fitting several lags averages out the
pixel-locking bias that any single sub-pixel peak estimate has.

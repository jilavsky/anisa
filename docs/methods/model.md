(model)=
# The model

Anisa computes the small-angle scattering of populations of spheroids whose symmetry axes follow
an orientation distribution, for any number of measured directions of Q. The physics is that of
Igor AnisoSAS; its bugs and ad hoc numerics are fixed (Anisa does not aim to reproduce Igor's
numbers, only its physics). Units: Q in Å⁻¹, intensity in cm⁻¹ (absolute), radii in Å,
contrast Δρ in cm⁻² (not squared).

(model-geometry)=
## Geometry

A **direction** is the unit vector of Q in the sample frame, given by α_Q (polar angle from the
sample normal z) and ω_Q (azimuth from x). A **particle** is a spheroid with semi-axes
(R, R, βR): β < 1 oblate (discs, cracks), β > 1 prolate (needles), β = 1 a sphere; β is limited
to 0.01–100. Its symmetry axis points along (α, ω). With η the angle between the axis and Q,
X = cos η = sin α_Q sin α cos(ω − ω_Q) + cos α_Q cos α (Allen, eq. 1), and the spheroid looks
like a sphere of radius R·K with K(β, X) = √(1 + (β² − 1)X²).

(model-orientation)=
## Orientation distribution

The axes follow P(α, ω) = p(α) · b(ω), normalised over α ∈ [0°, 90°] and ω ∈ [0°, 360°) (axes
are undirected). Parametric forms (as in Igor): p(α) = par3 + |cos(α − par1)|^par2 and
b(ω) = par3 + |cos((ω − par1)/2)|^par2, where par1 is the peak, par2 the sharpness (0 =
isotropic) and par3 an isotropic floor. Or a table of bin values. The weights are normalised on
the integration grid, which is refined automatically for sharp distributions.

(model-intensity)=
## Intensity of one direction

For one population (Allen, eq. 3),

$$
I(Q) = 10^{8}\,\phi \sum_r \frac{v_r}{V_r} \sum_k W_k\, F_r\big(Q, K(\beta, X_k)\big)
\quad [\mathrm{cm}^{-1}],
$$

with φ the volume fraction, v_r the volume shares of the radius classes (Σ v_r = 1), V_r their
volumes, W_k the orientation weights (Σ W = 1) and F the single-particle cross section. The
populations add; each direction adds its own constant background.

(model-formulas)=
## Cross sections: formulas 4c, 4a, 4b

- **4c, diffraction limit** (default, fastest):
  F = V² Δρ² [3(sin x − x cos x)/x³]² with x = Q R K. The wavelength drops out, and Δρ only
  scales the intensity, exactly like φ (so Δρ is not fitted with 4c).
- **4a, with refraction, integral**: f = i k R² K ∫₀¹ J₀(Q R K ξ)(1 − exp[i β ν₀ √(1 − ξ²)/K]) ξ dξ,
  F = |f|², with k = 2π/λ and ν₀ = 2RΔρλ. Evaluated by Gauss–Legendre quadrature.
- **4b, with refraction, series**: Σₘ (iβν₀/K)ᵐ 2^{m/2} Γ(1 + m/2) J₁₊ₘ/₂(x)/x^{1+m/2}.

All three accept a size distribution (Igor allowed one only with 4c). With 4a / 4b, Δρ sets the
refraction and can be fitted.

(model-sizes)=
## Size distributions

Irena's types: Gauss, log-normal, Schulz–Zimm, LSW and Ardell, as volume or number
distributions, with R as the location parameter. Their parameters (width, min size, σ(log),
Ardell m) can be fitted. The distribution is volume-weighted in the intensity, so φ is
conserved for broad distributions (an Igor bug, fixed).

(model-interference)=
## Interference

Optionally per population, Irena's factor 1 / (1 + pack · 3j₁(Qη)/(Qη)) with the distance η and
the packing `pack` ≤ 11.6 (above it the factor turns negative).

(model-numerics)=
## Numerics

The orientation weights are binned onto K nodes once, so each Q point costs a short dot
product; with formula 4c and a size distribution the size and orientation densities are
convolved in ln(R·K). Q is split into bands, each computed at the resolution its own largest Q
needs, and the building blocks are cached, so a fit recomputes only what its parameter changes.
Every resolution has a cap, and every cap warns: see {doc}`../guides/accuracy`.

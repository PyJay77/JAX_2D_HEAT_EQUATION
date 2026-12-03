# Physics-Informed Neural Network for the 2D Transient Heat Equation

A **Physics-Informed Neural Network (PINN)**, implemented from scratch in [JAX](https://github.com/google/jax), that solves the transient two-dimensional heat equation with volumetric heat generation. The network is trained purely on the physics (no labelled data) and its prediction is validated against a classical implicit finite-difference solver.

The whole pipeline — geometry, non-dimensionalisation, collocation-point sampling, the fully hand-written MLP, automatic-differentiation residuals, adaptive loss balancing, training, and verification — lives in [`2D_Heat_PINN.ipynb`](2D_Heat_PINN.ipynb).

---

## 1. Physical problem

We model the temperature field `T(x, y, t)` in a square slab subject to internal heat generation, governed by the transient heat equation:

```
ρ·c_p · ∂T/∂t  =  k·(∂²T/∂x² + ∂²T/∂y²)  +  q(x, y)
```

or, introducing the thermal diffusivity `α = k / (ρ·c_p)`:

```
∂T/∂t  =  α·(T_xx + T_yy)  +  q(x, y) / (ρ·c_p)
```

### Geometry and material

| Quantity | Symbol | Value | Unit |
|---|---|---|---|
| Domain width | `Lx` | 5 | m |
| Domain height | `Ly` | 5 | m |
| Final time | `T` | 3600 | s |
| Thermal conductivity | `k` | 10 | W/m/K |
| Density | `ρ` | 2500 | kg/m³ |
| Specific heat | `c_p` | 1500 | J/kg/K |
| Thermal diffusivity | `α = k/(ρ·c_p)` | ≈ 2.67 × 10⁻⁶ | m²/s |

The slab occupies `x ∈ [-Lx/2, Lx/2]`, `y ∈ [-Ly/2, Ly/2]`.

### Heat source

A Gaussian volumetric source centred on the domain:

```
q(x, y) = q₀ · exp( -(x² + y²) / (2·σ²) ),   q₀ = 6.25 × 10⁴ W/m³,  σ = 1
```

### Initial and boundary conditions

- **Initial condition:** `T(x, y, 0) = 25 °C` everywhere.
- **Dirichlet boundary conditions:** all four edges (west / east / south / north) held at `25 °C`.

The slab therefore starts uniform and cold; the Gaussian source heats the core while the clamped edges keep draining heat, driving the system toward a steady profile.

---

## 2. Non-dimensionalisation and normalisation

Feeding raw metres, seconds and kelvin to a neural network is a bad idea: the inputs span very different scales and `tanh` activations saturate. Everything is therefore mapped onto normalised coordinates and a normalised temperature before it ever touches the network.

### Space and time → `[-1, 1]` and `[0, 1]`

```
ε = 2·x / Lx        ∈ [-1, 1]
η = 2·y / Ly        ∈ [-1, 1]
τ =   t / T         ∈ [ 0, 1]
```

So the network always sees inputs of order unity, which is exactly what `tanh` layers and Xavier-style initialisation expect.

### Temperature → dimensionless `θ`

```
θ = (T - T_ref) / ΔT
```

with `T_ref = T_initial = 25 °C`. The **temperature scale `ΔT`** is chosen automatically as the larger of two physically meaningful rises:

```
ΔT = max(  T_max - T_ref ,  q₀·T / (ρ·c_p)  )
```

- `T_max - T_ref` is the boundary-driven temperature span (here 0, since all edges sit at the initial temperature);
- `q₀·T / (ρ·c_p)` is the **adiabatic temperature rise** produced by the source over the full time window.

For this case the source dominates, giving `ΔT ≈ 60 K`. Normalising by the *expected* physical rise keeps `θ` of order unity throughout training — this is what makes the different loss terms comparable and the optimisation well-conditioned.

### The non-dimensional PDE

Substituting the changes of variable into the heat equation and multiplying through by `T/ΔT` yields a clean non-dimensional form:

```
∂θ/∂τ  =  c_x · ∂²θ/∂ε²  +  c_y · ∂²θ/∂η²  +  c_q · q(ε, η)
```

where the coefficients are pre-computed once:

```
c_x = 4·α·T / Lx²        ( ≈ 1.54 × 10⁻³ )
c_y = 4·α·T / Ly²        ( ≈ 1.54 × 10⁻³ )
c_q = T / (ρ·c_p·ΔT)     ( ≈ 1.60 × 10⁻⁵ )
```

The source is likewise rewritten in normalised coordinates (`x = Lx·ε/2`, `y = Ly·η/2`):

```
q(ε, η) = q₀ · exp( -( (Lx²/4)·ε² + (Ly²/4)·η² ) / (2·σ²) )
```

The network predicts `θ(ε, η, τ)`; the physical temperature is recovered on output as `T = T_ref + ΔT·θ`.

---

## 3. Method

### 3.1 Neural network

A plain fully-connected MLP written by hand (weights stored in a dictionary, no high-level NN library):

- **Input:** `(ε, η, τ)` — 3 neurons
- **Hidden:** 8 layers × 80 neurons, `tanh` activation
- **Output:** `θ` — 1 neuron
- **Initialisation:** Xavier/Glorot-style, `W ~ N(0, 2/(n_in + n_out))`, biases at zero

### 3.2 Collocation points

Instead of a mesh, the physics is enforced on randomly sampled points, **re-drawn fresh at every epoch** (a form of stochastic collocation that improves coverage and generalisation):

| Set | Count | Where |
|---|---|---|
| Domain (PDE residual) | 15 000 | interior `(ε, η, τ)` |
| Initial condition | 10 000 | `τ = 0` plane |
| Boundary conditions | 5 000 × 4 edges | `ε = ±1` / `η = ±1` |

Points are generated with JAX's splittable PRNG keys, one independent stream per set and per edge.

### 3.3 Loss function

The PINN is trained by minimising a weighted sum of three mean-squared-error terms, all expressed on the normalised problem:

```
L = w_pde · ‖ R_pde ‖²  +  w_bc · ‖ θ − θ_bc ‖²  +  w_ic · ‖ θ − θ_ic ‖²
```

- **PDE residual** `R_pde = ∂θ/∂τ − (c_x·θ_εε + c_y·θ_ηη) − c_q·q(ε, η)`, evaluated via **automatic differentiation** (`jax.grad` for `∂τ`, `jax.hessian` for the second derivatives) — no finite differences inside the network.
- **Boundary loss:** mismatch between the network and the clamped edge temperatures.
- **Initial loss:** mismatch between the network at `τ = 0` and the initial condition.

### 3.4 Adaptive loss balancing

The three terms naturally live on very different magnitudes, so a fixed weighting would let one dominate. A lightweight self-balancing scheme runs every 250 epochs: it tracks the running mean of each loss term, rescales the weights so that each term contributes comparably (`w ← mean_term / mean(mean_terms)`), and blends the update into the current weights with a 0.5 exponential moving average. This keeps PDE, BC and IC learning at roughly the same pace without any manual tuning.

### 3.5 Optimisation

- **Optimiser:** Adam (via [Optax](https://github.com/google-deepmind/optax))
- **Learning rate:** exponential decay, `1e-3` initial, decay rate `0.9` every `1000` steps
- **Gradient clipping:** global-norm clip at `1.0`
- **Epochs:** 10 000
- **Performance:** the single training step is `jit`-compiled; point sampling is also compiled and kept outside the gradient step.

Trained weights, optimiser state and configuration are checkpointed to [`pinn_checkpoint.pkl`](pinn_checkpoint.pkl) so the model can be reloaded and re-evaluated without retraining.

---

## 4. Validation: implicit finite differences

To check the PINN against a trusted reference, the same problem is solved with a classical **implicit (backward-Euler) finite-difference scheme** on a `100 × 100 × 100` space–time grid:

- A sparse pentadiagonal system is assembled for the 2D Laplacian (`scipy.sparse`).
- Dirichlet rows are overwritten to pin the boundary temperatures.
- Each time step is solved with a sparse direct solver (`spsolve`).

The backward-Euler scheme is unconditionally stable, which makes it a solid ground truth for comparison. The PINN is then evaluated on the *same* grid and the two fields are compared point-by-point.

---

## 5. Results

The PINN reproduces the finite-difference solution to **well under 1 °C** over a temperature field that rises from 25 °C to roughly 84 °C — a sub-1.5 % relative error at the final time.

| t [s] | Tmax FD [°C] | Tmax PINN [°C] | max\|error\| [°C] | RMSE [°C] | rel. L2 [%] |
|------:|------:|------:|------:|------:|------:|
| 364  | 31.05 | 31.11 | 0.696 | 0.172 | 8.10 |
| 909  | 40.10 | 40.14 | 0.739 | 0.185 | 3.49 |
| 1782 | 54.54 | 54.50 | 0.824 | 0.208 | 2.00 |
| 3600 | 84.39 | 84.34 | 0.913 | 0.247 | 1.18 |

```
Max error on boundary conditions : 9.13 × 10⁻¹ °C
Max error on initial condition   : 7.26 × 10⁻¹ °C
Max global error                 : 9.13 × 10⁻¹ °C
```

The relative L2 error is largest early on — when the temperature rise is still tiny and the denominator small — and steadily drops as the field develops.

### Temperature maps: FD vs PINN vs error

Side-by-side temperature fields from the finite-difference solver (left), the PINN (centre) and their difference (right), at four instants.

![FD vs PINN vs error maps](figs/01_maps_fd_pinn_error.png)

### Error vs time

Absolute error (max and RMSE) and relative L2 error of the temperature rise over the full simulation.

![Error vs time](figs/02_error_vs_time.png)

### Centre and maximum temperature vs time

Temperature history at the domain centre and the domain-wide maximum — PINN (dashed) tracks FD (solid) throughout the transient.

![Centre and max temperature vs time](figs/03_centre_and_max_vs_time.png)

### Temperature profiles

Cross-sectional profiles through the centre lines, FD (solid) vs PINN (dashed), at several times.

![Temperature profiles](figs/04_profiles.png)

### PDE residual

Spatial map of the trained PINN's PDE residual (log₁₀ scale) — a direct, data-free measure of how well the learned field satisfies the governing equation.

![PDE residual](figs/05_pde_residual.png)

---

## 6. Repository layout

```
2D_HEAT/
├── 2D_Heat_PINN.ipynb     # full notebook: model, training, FD validation, plots
├── pinn_checkpoint.pkl     # trained weights + optimiser state + config
├── figs/                   # generated figures (shown above)
└── READ_ME.md
```

## 7. Running it

The notebook requires `jax`, `jaxlib`, `optax`, `numpy`, `scipy` and `matplotlib`.

```bash
pip install jax jaxlib optax numpy scipy matplotlib
jupyter notebook 2D_Heat_PINN.ipynb
```

Training is configured to run on CPU out of the box. To re-use the trained model without retraining, skip the training cell and load `pinn_checkpoint.pkl` from the *Loading parameters* section.

---

## 8. Key takeaways

- A from-scratch MLP in JAX, trained **only on physics** (no simulation data), recovers a transient 2D heat field to sub-1 °C accuracy.
- Careful **non-dimensionalisation** — normalising coordinates to `[-1, 1]`/`[0, 1]` and temperature by the physically-motivated adiabatic rise `ΔT` — is what makes the problem well-conditioned for a neural network.
- **Automatic differentiation** supplies exact PDE residuals; **adaptive loss weighting** keeps the PDE, boundary and initial losses balanced without manual tuning.
- An independent **implicit finite-difference solver** confirms the result quantitatively.

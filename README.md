# Physics-Informed Neural Network for the 2D Transient Heat Equation

A **Physics-Informed Neural Network (PINN)**, implemented from scratch in [JAX](https://github.com/google/jax), that solves the transient two-dimensional heat equation with volumetric heat generation. The network is trained purely on the physics (no labelled data) and its prediction is validated against a classical implicit finite-difference solver.

The whole pipeline — geometry, non-dimensionalisation, collocation-point sampling, the fully hand-written MLP, automatic-differentiation residuals, adaptive loss balancing, training, and verification — lives in [`2D_Heat_PINN.ipynb`](2D_Heat_PINN.ipynb).

---

## 1. Physical problem

We model the temperature field $T(x, y, t)$ in a square slab subject to internal heat generation, governed by the transient heat equation:

$$\rho\, c_p \, \frac{\partial T}{\partial t} \;=\; k\left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + q(x, y)$$

or, introducing the thermal diffusivity $\alpha = k / (\rho\, c_p)$:

$$\frac{\partial T}{\partial t} \;=\; \alpha\left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{q(x, y)}{\rho\, c_p}$$

### Geometry and material

| Quantity | Symbol | Value | Unit |
|---|---|---|---|
| Domain width | `Lx` | 5 | m |
| Domain height | `Ly` | 5 | m |
| Final time | `T` | 3600 | s |
| Thermal conductivity | `k` | 10 | W/m/K |
| Density | `ρ` | 2500 | kg/m³ |
| Specific heat | `c_p` | 1500 | J/kg/K |
| Thermal diffusivity | $\alpha = k/(\rho c_p)$ | ≈ 2.67 × 10⁻⁶ | m²/s |

The slab occupies $x \in [-L_x/2,\ L_x/2]$, $y \in [-L_y/2,\ L_y/2]$.

### Heat source

A Gaussian volumetric source centred on the domain:

$$q(x, y) = q_0 \, \exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \qquad q_0 = 6.25 \times 10^4 \ \text{W/m}^3, \quad \sigma = 1$$

### Initial and boundary conditions

- **Initial condition:** $T(x, y, 0) = 25\,°\text{C}$ everywhere.
- **Dirichlet boundary conditions:** all four edges (west / east / south / north) held at `25 °C`.

The slab therefore starts uniform and cold; the Gaussian source heats the core while the clamped edges keep draining heat, driving the system toward a steady profile.

---

## 2. Non-dimensionalisation and normalisation

Feeding raw metres, seconds and kelvin to a neural network is a bad idea: the inputs span very different scales and `tanh` activations saturate. Everything is therefore mapped onto normalised coordinates and a normalised temperature before it ever touches the network.

### Space and time → $[-1, 1]$ and $[0, 1]$

$$\varepsilon = \frac{2x}{L_x} \in [-1, 1], \qquad \eta = \frac{2y}{L_y} \in [-1, 1], \qquad \tau = \frac{t}{T} \in [0, 1]$$

So the network always sees inputs of order unity, which is exactly what `tanh` layers and Xavier-style initialisation expect.

### Temperature → dimensionless $\theta$

$$\theta = \frac{T - T_{\text{ref}}}{\Delta T}$$

with $T_{\text{ref}} = T_{\text{initial}} = 25\,°\text{C}$. The **temperature scale $\Delta T$** is chosen automatically as the larger of two physically meaningful rises:

$$\Delta T = \max\!\left(\, T_{\max} - T_{\text{ref}}, \ \ \frac{q_0\, T}{\rho\, c_p} \,\right)$$

- $T_{\max} - T_{\text{ref}}$ is the boundary-driven temperature span (here 0, since all edges sit at the initial temperature);
- $q_0\, T / (\rho\, c_p)$ is the **adiabatic temperature rise** produced by the source over the full time window.

For this case the source dominates, giving $\Delta T \approx 60\,\text{K}$. Normalising by the *expected* physical rise keeps $\theta$ of order unity throughout training — this is what makes the different loss terms comparable and the optimisation well-conditioned.

### The non-dimensional PDE

Substituting the changes of variable into the heat equation and multiplying through by $T/\Delta T$ yields a clean non-dimensional form:

$$\frac{\partial \theta}{\partial \tau} \;=\; c_x\, \frac{\partial^2 \theta}{\partial \varepsilon^2} \;+\; c_y\, \frac{\partial^2 \theta}{\partial \eta^2} \;+\; c_q\, q(\varepsilon, \eta)$$

where the coefficients are pre-computed once:

$$c_x = \frac{4\alpha T}{L_x^2} \approx 1.54 \times 10^{-3}, \qquad c_y = \frac{4\alpha T}{L_y^2} \approx 1.54 \times 10^{-3}, \qquad c_q = \frac{T}{\rho\, c_p\, \Delta T} \approx 1.60 \times 10^{-5}$$

The source is likewise rewritten in normalised coordinates ($x = L_x \varepsilon / 2$, $y = L_y \eta / 2$):

$$q(\varepsilon, \eta) = q_0 \, \exp\!\left(-\frac{(L_x^2/4)\,\varepsilon^2 + (L_y^2/4)\,\eta^2}{2\sigma^2}\right)$$

The network predicts $\theta(\varepsilon, \eta, \tau)$; the physical temperature is recovered on output as $T = T_{\text{ref}} + \Delta T\, \theta$.

---

## 3. Method

### 3.1 Neural network

A plain fully-connected MLP written by hand (weights stored in a dictionary, no high-level NN library):

- **Input:** $(\varepsilon, \eta, \tau)$ — 3 neurons
- **Hidden:** 8 layers × 80 neurons, `tanh` activation
- **Output:** $\theta$ — 1 neuron
- **Initialisation:** Xavier/Glorot-style, $W \sim \mathcal{N}\!\left(0,\ \tfrac{2}{n_{\text{in}} + n_{\text{out}}}\right)$, biases at zero

### 3.2 Collocation points

Instead of a mesh, the physics is enforced on randomly sampled points, **re-drawn fresh at every epoch** (a form of stochastic collocation that improves coverage and generalisation):

| Set | Count | Where |
|---|---|---|
| Domain (PDE residual) | 15 000 | interior $(\varepsilon, \eta, \tau)$ |
| Initial condition | 10 000 | $\tau = 0$ plane |
| Boundary conditions | 5 000 × 4 edges | $\varepsilon = \pm 1$ / $\eta = \pm 1$ |

Points are generated with JAX's splittable PRNG keys, one independent stream per set and per edge.

### 3.3 Loss function

The PINN is trained by minimising a weighted sum of three mean-squared-error terms, all expressed on the normalised problem:

$$\mathcal{L} = w_{\text{pde}}\, \lVert R_{\text{pde}} \rVert^2 \;+\; w_{\text{bc}}\, \lVert \theta - \theta_{\text{bc}} \rVert^2 \;+\; w_{\text{ic}}\, \lVert \theta - \theta_{\text{ic}} \rVert^2$$

- **PDE residual**, evaluated via **automatic differentiation** (`jax.grad` for $\partial_\tau$, `jax.hessian` for the second derivatives) — no finite differences inside the network:

$$R_{\text{pde}} = \frac{\partial \theta}{\partial \tau} - \left(c_x\, \frac{\partial^2\theta}{\partial\varepsilon^2} + c_y\, \frac{\partial^2\theta}{\partial\eta^2}\right) - c_q\, q(\varepsilon, \eta)$$

- **Boundary loss:** mismatch between the network and the clamped edge temperatures.
- **Initial loss:** mismatch between the network at $\tau = 0$ and the initial condition.

### 3.4 Adaptive loss balancing

The three terms naturally live on very different magnitudes, so a fixed weighting would let one dominate. A lightweight self-balancing scheme runs every 250 epochs: it tracks the running mean of each loss term, rescales the weights so that each term contributes comparably ($w \leftarrow \overline{\text{term}} \,/\, \text{mean}(\overline{\text{terms}})$), and blends the update into the current weights with a 0.5 exponential moving average. This keeps PDE, BC and IC learning at roughly the same pace without any manual tuning.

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
└── README.md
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

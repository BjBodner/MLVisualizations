# KL Divergence Visualizations for Gaussian Distributions

This folder contains Python scripts for visualizing the Kullback-Leibler (KL) divergence between Gaussian distributions.

## Overview

KL divergence D_KL(P||Q) measures how one probability distribution P differs from a reference distribution Q. For Gaussian distributions:

```
D_KL(P||Q) = log(σ_Q/σ_P) + (σ_P² + (μ_P - μ_Q)²) / (2σ_Q²) - 1/2
```

Where:
- P ~ N(μ_P, σ_P²)
- Q ~ N(μ_Q, σ_Q²)

## Scripts

### 1. `static_comparison.py`
Creates static visualizations comparing two Gaussian distributions and displaying their KL divergence.

**Features:**
- Side-by-side comparison of distributions P and Q
- Displays calculated KL divergence value
- Shows interpretation and properties of KL divergence
- Multiple example scenarios included

**Usage:**
```python
python static_comparison.py
```

Or import as a module:
```python
from static_comparison import visualize_gaussian_kl

kl = visualize_gaussian_kl(mu_p=0, sigma_p=1, mu_q=2, sigma_q=1.5)
```

---

### 2. `kl_heatmap.py`
Creates heatmap visualizations showing how KL divergence varies with distribution parameters.

**Features:**
- 2D heatmaps in both linear and log scales
- Shows KL divergence as a function of μ_Q and σ_Q
- Demonstrates asymmetry: D_KL(P||Q) ≠ D_KL(Q||P)
- Includes contour lines for easier interpretation

**Usage:**
```python
python kl_heatmap.py
```

Or import functions:
```python
from kl_heatmap import create_kl_heatmap, create_asymmetry_comparison

create_kl_heatmap(mu_p=0, sigma_p=1)
create_asymmetry_comparison()
```

---

### 3. `kl_surface_3d.py`
Creates interactive 3D surface plots of KL divergence.

**Features:**
- 3D surface plots from multiple viewing angles
- Wireframe visualizations with contour projections
- Dual distribution surfaces showing both P and Q varying
- Shows the KL divergence landscape in 3D space

**Usage:**
```python
python kl_surface_3d.py
```

Or import functions:
```python
from kl_surface_3d import create_3d_surface_mean_std, create_3d_wireframe

create_3d_surface_mean_std(mu_p=0, sigma_p=1)
create_3d_wireframe(mu_p=0, sigma_p=1)
```

---

### 4. `animated_gif.py` ⭐
Creates animated GIF visualizations showing how KL divergence evolves over time.

**Features:**
- **Morphing animation**: Shows Q transforming from one state to another
- **Circular morph**: Q's mean moves in a circle around P
- **Convergence animation**: Shows Q converging to P (KL → 0)
- Real-time KL divergence tracking
- Multiple synchronized subplots

**Usage:**
```python
python animated_gif.py
```

This will generate three GIF files:
- `kl_divergence_morph.gif`
- `kl_divergence_circular.gif`
- `kl_divergence_convergence.gif`

Or create custom animations:
```python
from animated_gif import create_morphing_distribution_gif

create_morphing_distribution_gif(
    output_path='my_animation.gif',
    mu_p=0, sigma_p=1,
    mu_q_start=-3, mu_q_end=3,
    n_frames=60, fps=10
)
```

## Dependencies

All scripts require:
```
numpy
matplotlib
scipy
```

The animation script additionally requires:
```
pillow  # For GIF generation
```

Install all dependencies:
```bash
pip install numpy matplotlib scipy pillow
```

## Key Concepts

### Properties of KL Divergence
1. **Non-negativity**: D_KL(P||Q) ≥ 0
2. **Zero iff equal**: D_KL(P||Q) = 0 if and only if P = Q
3. **Asymmetry**: D_KL(P||Q) ≠ D_KL(Q||P) in general
4. **Not a metric**: Doesn't satisfy triangle inequality

### Interpretation
- Measures the "information lost" when Q is used to approximate P
- In bits (if using log base 2) or nats (if using natural log)
- Used in variational inference, model selection, and information theory

## Examples

### Quick Start
```python
# Static comparison
from static_comparison import visualize_gaussian_kl
kl = visualize_gaussian_kl(mu_p=0, sigma_p=1, mu_q=2, sigma_q=1.5)

# Heatmap
from kl_heatmap import create_kl_heatmap
create_kl_heatmap(mu_p=0, sigma_p=1)

# 3D visualization
from kl_surface_3d import create_3d_surface_mean_std
create_3d_surface_mean_std(mu_p=0, sigma_p=1)

# Create animation
from animated_gif import create_convergence_gif
create_convergence_gif(output_path='convergence.gif')
```

## Output

All scripts can save their visualizations:
- Static plots: PNG format (via `save_path` parameter)
- Animations: GIF format (via `output_path` parameter)

## Author & License

Part of the MLVisualizations package.

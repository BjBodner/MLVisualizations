"""
KL Divergence Visualizations for Gaussian Distributions

This package provides various visualization tools for understanding
Kullback-Leibler divergence between Gaussian distributions.
"""

from .static_comparison import kl_divergence_gaussian, visualize_gaussian_kl
from .kl_heatmap import create_kl_heatmap, create_asymmetry_comparison
from .kl_surface_3d import (
    create_3d_surface_mean_std,
    create_3d_wireframe,
    create_dual_distribution_surface
)
from .animated_gif import (
    create_morphing_distribution_gif,
    create_circular_morph_gif,
    create_convergence_gif
)

__version__ = '1.0.0'
__all__ = [
    # Core function
    'kl_divergence_gaussian',
    # Static visualizations
    'visualize_gaussian_kl',
    # Heatmaps
    'create_kl_heatmap',
    'create_asymmetry_comparison',
    # 3D visualizations
    'create_3d_surface_mean_std',
    'create_3d_wireframe',
    'create_dual_distribution_surface',
    # Animations
    'create_morphing_distribution_gif',
    'create_circular_morph_gif',
    'create_convergence_gif',
]

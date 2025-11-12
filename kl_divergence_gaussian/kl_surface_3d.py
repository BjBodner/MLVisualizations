"""
3D surface plot visualization of KL divergence between Gaussian distributions.

This script creates interactive 3D surface plots showing how KL divergence
varies with the parameters of the distributions.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm


def kl_divergence_gaussian(mu_p, sigma_p, mu_q, sigma_q):
    """
    Calculate KL divergence between two Gaussian distributions.

    Args:
        mu_p: Mean of distribution P
        sigma_p: Standard deviation of distribution P
        mu_q: Mean of distribution Q
        sigma_q: Standard deviation of distribution Q

    Returns:
        KL divergence value
    """
    return (np.log(sigma_q / sigma_p) +
            (sigma_p**2 + (mu_p - mu_q)**2) / (2 * sigma_q**2) - 0.5)


def create_3d_surface_mean_std(mu_p=0, sigma_p=1, mu_q_range=(-5, 5),
                                sigma_q_range=(0.1, 3), resolution=100, save_path=None):
    """
    Create a 3D surface plot showing KL divergence as a function of mu_q and sigma_q.

    Args:
        mu_p: Mean of distribution P (fixed)
        sigma_p: Standard deviation of distribution P (fixed)
        mu_q_range: Range of mu_q values to explore (tuple)
        sigma_q_range: Range of sigma_q values to explore (tuple)
        resolution: Number of points in each dimension
        save_path: Path to save the figure (optional)
    """
    # Create grid
    mu_q_vals = np.linspace(mu_q_range[0], mu_q_range[1], resolution)
    sigma_q_vals = np.linspace(sigma_q_range[0], sigma_q_range[1], resolution)
    MU_Q, SIGMA_Q = np.meshgrid(mu_q_vals, sigma_q_vals)

    # Calculate KL divergence
    KL = np.zeros_like(MU_Q)
    for i in range(resolution):
        for j in range(resolution):
            KL[i, j] = kl_divergence_gaussian(mu_p, sigma_p, MU_Q[i, j], SIGMA_Q[i, j])

    # Create figure with two viewing angles
    fig = plt.figure(figsize=(18, 7))

    # First view
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(MU_Q, SIGMA_Q, KL, cmap=cm.viridis,
                             linewidth=0, antialiased=True, alpha=0.9)
    ax1.set_xlabel('μ_Q (Mean of Q)', fontsize=11, labelpad=10)
    ax1.set_ylabel('σ_Q (Std Dev of Q)', fontsize=11, labelpad=10)
    ax1.set_zlabel('KL Divergence', fontsize=11, labelpad=10)
    ax1.set_title(f'D_KL(P||Q) where P=N({mu_p},{sigma_p}²)\nView 1',
                  fontsize=13, fontweight='bold', pad=20)
    ax1.view_init(elev=25, azim=45)
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)

    # Second view (different angle)
    ax2 = fig.add_subplot(122, projection='3d')
    surf2 = ax2.plot_surface(MU_Q, SIGMA_Q, KL, cmap=cm.plasma,
                             linewidth=0, antialiased=True, alpha=0.9)
    ax2.set_xlabel('μ_Q (Mean of Q)', fontsize=11, labelpad=10)
    ax2.set_ylabel('σ_Q (Std Dev of Q)', fontsize=11, labelpad=10)
    ax2.set_zlabel('KL Divergence', fontsize=11, labelpad=10)
    ax2.set_title(f'D_KL(P||Q) where P=N({mu_p},{sigma_p}²)\nView 2',
                  fontsize=13, fontweight='bold', pad=20)
    ax2.view_init(elev=25, azim=225)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def create_3d_wireframe(mu_p=0, sigma_p=1, mu_q_range=(-4, 4),
                        sigma_q_range=(0.2, 3), resolution=50, save_path=None):
    """
    Create a 3D wireframe plot of KL divergence.

    Args:
        mu_p: Mean of distribution P (fixed)
        sigma_p: Standard deviation of distribution P (fixed)
        mu_q_range: Range of mu_q values to explore (tuple)
        sigma_q_range: Range of sigma_q values to explore (tuple)
        resolution: Number of points in each dimension
        save_path: Path to save the figure (optional)
    """
    # Create grid
    mu_q_vals = np.linspace(mu_q_range[0], mu_q_range[1], resolution)
    sigma_q_vals = np.linspace(sigma_q_range[0], sigma_q_range[1], resolution)
    MU_Q, SIGMA_Q = np.meshgrid(mu_q_vals, sigma_q_vals)

    # Calculate KL divergence
    KL = np.zeros_like(MU_Q)
    for i in range(resolution):
        for j in range(resolution):
            KL[i, j] = kl_divergence_gaussian(mu_p, sigma_p, MU_Q[i, j], SIGMA_Q[i, j])

    # Create figure
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Create wireframe
    ax.plot_wireframe(MU_Q, SIGMA_Q, KL, color='blue', alpha=0.6, linewidth=0.8)

    # Add contour projections
    offset_z = KL.min() - (KL.max() - KL.min()) * 0.1
    ax.contour(MU_Q, SIGMA_Q, KL, zdir='z', offset=offset_z, cmap=cm.viridis, alpha=0.7)

    ax.set_xlabel('μ_Q (Mean of Q)', fontsize=12, labelpad=10)
    ax.set_ylabel('σ_Q (Std Dev of Q)', fontsize=12, labelpad=10)
    ax.set_zlabel('KL Divergence', fontsize=12, labelpad=10)
    ax.set_title(f'KL Divergence Wireframe: D_KL(P||Q)\nP = N({mu_p}, {sigma_p}²)',
                fontsize=14, fontweight='bold', pad=20)

    ax.view_init(elev=30, azim=60)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def create_dual_distribution_surface(mu_p=0, sigma_p=1, resolution=80, save_path=None):
    """
    Create a 3D surface showing KL divergence for both P and Q varying.

    This creates a visualization where we vary both distributions' means while
    keeping their standard deviations fixed.

    Args:
        mu_p: Initial mean of distribution P
        sigma_p: Standard deviation of P (fixed)
        resolution: Number of points in each dimension
        save_path: Path to save the figure (optional)
    """
    # Create grid for both means
    mu_range = (-5, 5)
    mu_p_vals = np.linspace(mu_range[0], mu_range[1], resolution)
    mu_q_vals = np.linspace(mu_range[0], mu_range[1], resolution)
    MU_P, MU_Q = np.meshgrid(mu_p_vals, mu_q_vals)

    # Calculate KL divergence (keeping sigmas fixed)
    sigma_q = sigma_p  # Keep sigma the same for both
    KL = np.zeros_like(MU_P)
    for i in range(resolution):
        for j in range(resolution):
            KL[i, j] = kl_divergence_gaussian(MU_P[i, j], sigma_p, MU_Q[i, j], sigma_q)

    # Create figure
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Create surface with gradient coloring
    surf = ax.plot_surface(MU_P, MU_Q, KL, cmap=cm.coolwarm,
                          linewidth=0, antialiased=True, alpha=0.9)

    # Add diagonal line where mu_p = mu_q (where KL = 0)
    diag_mu = np.linspace(mu_range[0], mu_range[1], 50)
    diag_kl = np.zeros_like(diag_mu)
    ax.plot(diag_mu, diag_mu, diag_kl, 'r-', linewidth=3, label='μ_P = μ_Q (KL=0)')

    ax.set_xlabel('μ_P (Mean of P)', fontsize=12, labelpad=10)
    ax.set_ylabel('μ_Q (Mean of Q)', fontsize=12, labelpad=10)
    ax.set_zlabel('KL Divergence', fontsize=12, labelpad=10)
    ax.set_title(f'D_KL(P||Q) with varying means\nσ_P = σ_Q = {sigma_p}',
                fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=10)

    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    ax.view_init(elev=25, azim=45)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


if __name__ == "__main__":
    print("Creating 3D surface plot (mean and std variation)...")
    create_3d_surface_mean_std(mu_p=0, sigma_p=1, mu_q_range=(-5, 5),
                               sigma_q_range=(0.1, 3), resolution=80)

    print("\n" + "="*70)
    print("Creating 3D wireframe plot...")
    create_3d_wireframe(mu_p=0, sigma_p=1, resolution=40)

    print("\n" + "="*70)
    print("Creating dual distribution surface (both means varying)...")
    create_dual_distribution_surface(mu_p=0, sigma_p=1, resolution=80)

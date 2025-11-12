"""
Heatmap visualization of KL divergence between Gaussian distributions.

This script creates a heatmap showing how KL divergence changes as the
parameters of the second distribution (Q) vary, while keeping P fixed.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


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


def create_kl_heatmap(mu_p=0, sigma_p=1, mu_q_range=(-5, 5), sigma_q_range=(0.1, 3),
                      resolution=100, save_path=None):
    """
    Create a heatmap of KL divergence values.

    Args:
        mu_p: Mean of distribution P (fixed)
        sigma_p: Standard deviation of distribution P (fixed)
        mu_q_range: Range of mu_q values to explore (tuple)
        sigma_q_range: Range of sigma_q values to explore (tuple)
        resolution: Number of points in each dimension
        save_path: Path to save the figure (optional)
    """
    # Create grid of parameter values
    mu_q_vals = np.linspace(mu_q_range[0], mu_q_range[1], resolution)
    sigma_q_vals = np.linspace(sigma_q_range[0], sigma_q_range[1], resolution)
    MU_Q, SIGMA_Q = np.meshgrid(mu_q_vals, sigma_q_vals)

    # Calculate KL divergence for each combination
    KL = np.zeros_like(MU_Q)
    for i in range(resolution):
        for j in range(resolution):
            KL[i, j] = kl_divergence_gaussian(mu_p, sigma_p, MU_Q[i, j], SIGMA_Q[i, j])

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Left plot: Linear scale heatmap
    im1 = ax1.contourf(MU_Q, SIGMA_Q, KL, levels=30, cmap='viridis')
    ax1.contour(MU_Q, SIGMA_Q, KL, levels=10, colors='white', alpha=0.3, linewidths=0.5)
    ax1.plot(mu_p, sigma_p, 'r*', markersize=20, label=f'P: N({mu_p}, {sigma_p}²)',
             markeredgecolor='white', markeredgewidth=1.5)
    ax1.set_xlabel('μ_Q (Mean of Q)', fontsize=12)
    ax1.set_ylabel('σ_Q (Std Dev of Q)', fontsize=12)
    ax1.set_title('KL Divergence: D_KL(P||Q) - Linear Scale', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('KL Divergence', fontsize=11)

    # Right plot: Log scale heatmap
    # Add small epsilon to avoid log(0)
    KL_log = np.maximum(KL, 1e-10)
    im2 = ax2.contourf(MU_Q, SIGMA_Q, KL_log, levels=30, cmap='plasma',
                       norm=LogNorm(vmin=KL_log.min(), vmax=KL_log.max()))
    ax2.contour(MU_Q, SIGMA_Q, KL_log, levels=10, colors='white', alpha=0.3, linewidths=0.5)
    ax2.plot(mu_p, sigma_p, 'r*', markersize=20, label=f'P: N({mu_p}, {sigma_p}²)',
             markeredgecolor='white', markeredgewidth=1.5)
    ax2.set_xlabel('μ_Q (Mean of Q)', fontsize=12)
    ax2.set_ylabel('σ_Q (Std Dev of Q)', fontsize=12)
    ax2.set_title('KL Divergence: D_KL(P||Q) - Log Scale', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('KL Divergence (log scale)', fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()

    # Print some statistics
    print(f"\nKL Divergence Statistics:")
    print(f"  Minimum: {KL.min():.6f} at μ_Q={mu_q_vals[np.unravel_index(KL.argmin(), KL.shape)[1]]:.2f}, "
          f"σ_Q={sigma_q_vals[np.unravel_index(KL.argmin(), KL.shape)[0]]:.2f}")
    print(f"  Maximum: {KL.max():.6f} at μ_Q={mu_q_vals[np.unravel_index(KL.argmax(), KL.shape)[1]]:.2f}, "
          f"σ_Q={sigma_q_vals[np.unravel_index(KL.argmax(), KL.shape)[0]]:.2f}")
    print(f"  Mean: {KL.mean():.6f}")
    print(f"  Median: {np.median(KL):.6f}")


def create_asymmetry_comparison(mu_p=0, sigma_p=1, mu_q=2, sigma_q=1.5, save_path=None):
    """
    Create a visualization showing the asymmetry of KL divergence.

    Shows both D_KL(P||Q) and D_KL(Q||P) as heatmaps.
    """
    resolution = 100
    mu_range = (-5, 5)
    sigma_range = (0.1, 3)

    mu_vals = np.linspace(mu_range[0], mu_range[1], resolution)
    sigma_vals = np.linspace(sigma_range[0], sigma_range[1], resolution)
    MU, SIGMA = np.meshgrid(mu_vals, sigma_vals)

    # Calculate KL divergence in both directions
    KL_PQ = np.zeros_like(MU)  # D_KL(P||Q)
    KL_QP = np.zeros_like(MU)  # D_KL(Q||P)

    for i in range(resolution):
        for j in range(resolution):
            KL_PQ[i, j] = kl_divergence_gaussian(mu_p, sigma_p, MU[i, j], SIGMA[i, j])
            KL_QP[i, j] = kl_divergence_gaussian(MU[i, j], SIGMA[i, j], mu_p, sigma_p)

    # Create figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

    # D_KL(P||Q)
    im1 = ax1.contourf(MU, SIGMA, KL_PQ, levels=30, cmap='viridis')
    ax1.plot(mu_p, sigma_p, 'r*', markersize=20, markeredgecolor='white', markeredgewidth=1.5)
    ax1.set_xlabel('μ (Mean)', fontsize=12)
    ax1.set_ylabel('σ (Std Dev)', fontsize=12)
    ax1.set_title(f'D_KL(P||Q) where P=N({mu_p},{sigma_p}²)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    plt.colorbar(im1, ax=ax1, label='KL Divergence')

    # D_KL(Q||P)
    im2 = ax2.contourf(MU, SIGMA, KL_QP, levels=30, cmap='viridis')
    ax2.plot(mu_p, sigma_p, 'r*', markersize=20, markeredgecolor='white', markeredgewidth=1.5)
    ax2.set_xlabel('μ (Mean)', fontsize=12)
    ax2.set_ylabel('σ (Std Dev)', fontsize=12)
    ax2.set_title(f'D_KL(Q||P) where P=N({mu_p},{sigma_p}²)', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(im2, ax=ax2, label='KL Divergence')

    # Difference: |D_KL(P||Q) - D_KL(Q||P)|
    diff = np.abs(KL_PQ - KL_QP)
    im3 = ax3.contourf(MU, SIGMA, diff, levels=30, cmap='RdYlBu_r')
    ax3.plot(mu_p, sigma_p, 'r*', markersize=20, markeredgecolor='white', markeredgewidth=1.5)
    ax3.set_xlabel('μ (Mean)', fontsize=12)
    ax3.set_ylabel('σ (Std Dev)', fontsize=12)
    ax3.set_title('Asymmetry: |D_KL(P||Q) - D_KL(Q||P)|', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    plt.colorbar(im3, ax=ax3, label='Absolute Difference')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


if __name__ == "__main__":
    print("Creating KL divergence heatmap...")
    create_kl_heatmap(mu_p=0, sigma_p=1, mu_q_range=(-5, 5), sigma_q_range=(0.1, 3))

    print("\n" + "="*70)
    print("Creating asymmetry comparison...")
    create_asymmetry_comparison(mu_p=0, sigma_p=1)

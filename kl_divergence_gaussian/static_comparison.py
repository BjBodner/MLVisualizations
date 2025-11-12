"""
Static comparison of two Gaussian distributions with KL divergence visualization.

This script visualizes two Gaussian distributions P and Q, and displays
their KL divergence D_KL(P||Q).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


def kl_divergence_gaussian(mu_p, sigma_p, mu_q, sigma_q):
    """
    Calculate KL divergence between two Gaussian distributions.

    D_KL(P||Q) = log(sigma_q/sigma_p) + (sigma_p^2 + (mu_p - mu_q)^2) / (2*sigma_q^2) - 1/2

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


def visualize_gaussian_kl(mu_p=0, sigma_p=1, mu_q=2, sigma_q=1.5, save_path=None):
    """
    Create a static visualization comparing two Gaussian distributions.

    Args:
        mu_p: Mean of distribution P (default: 0)
        sigma_p: Standard deviation of distribution P (default: 1)
        mu_q: Mean of distribution Q (default: 2)
        sigma_q: Standard deviation of distribution Q (default: 1.5)
        save_path: Path to save the figure (optional)
    """
    # Calculate KL divergence
    kl_div = kl_divergence_gaussian(mu_p, sigma_p, mu_q, sigma_q)

    # Generate x values
    x_min = min(mu_p - 4*sigma_p, mu_q - 4*sigma_q)
    x_max = max(mu_p + 4*sigma_p, mu_q + 4*sigma_q)
    x = np.linspace(x_min, x_max, 1000)

    # Calculate probability densities
    p = norm.pdf(x, mu_p, sigma_p)
    q = norm.pdf(x, mu_q, sigma_q)

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left plot: Distribution comparison
    ax1.plot(x, p, 'b-', linewidth=2, label=f'P: N({mu_p}, {sigma_p}²)')
    ax1.plot(x, q, 'r-', linewidth=2, label=f'Q: N({mu_q}, {sigma_q}²)')
    ax1.fill_between(x, p, alpha=0.3, color='blue')
    ax1.fill_between(x, q, alpha=0.3, color='red')
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('Probability Density', fontsize=12)
    ax1.set_title('Gaussian Distributions Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Right plot: KL divergence information
    ax2.axis('off')
    info_text = f"""
    KL Divergence: D_KL(P||Q)

    Distribution P (Blue):
        μ = {mu_p}
        σ = {sigma_p}

    Distribution Q (Red):
        μ = {mu_q}
        σ = {sigma_q}

    KL Divergence:
        D_KL(P||Q) = {kl_div:.4f}

    Interpretation:
    • Measures how P differs from Q
    • Always non-negative
    • Zero when P = Q
    • Asymmetric: D_KL(P||Q) ≠ D_KL(Q||P)
    """
    ax2.text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center',
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()

    return kl_div


if __name__ == "__main__":
    # Example 1: Default parameters
    print("Example 1: Default parameters")
    kl1 = visualize_gaussian_kl()
    print(f"KL Divergence: {kl1:.4f}\n")

    # Example 2: Similar distributions (low KL divergence)
    print("Example 2: Similar distributions")
    kl2 = visualize_gaussian_kl(mu_p=0, sigma_p=1, mu_q=0.5, sigma_q=1.1)
    print(f"KL Divergence: {kl2:.4f}\n")

    # Example 3: Very different distributions (high KL divergence)
    print("Example 3: Very different distributions")
    kl3 = visualize_gaussian_kl(mu_p=0, sigma_p=0.5, mu_q=5, sigma_q=2)
    print(f"KL Divergence: {kl3:.4f}\n")

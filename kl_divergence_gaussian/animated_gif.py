"""
Animated GIF visualization of KL divergence between Gaussian distributions.

This script creates animated GIFs showing how KL divergence changes as
distribution parameters evolve over time.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import norm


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


def create_morphing_distribution_gif(output_path='kl_divergence_morph.gif',
                                     mu_p=0, sigma_p=1,
                                     mu_q_start=-3, mu_q_end=3,
                                     sigma_q_start=0.5, sigma_q_end=2,
                                     n_frames=60, fps=10):
    """
    Create a GIF showing one distribution morphing while the other stays fixed.

    Args:
        output_path: Path to save the GIF
        mu_p: Mean of distribution P (fixed)
        sigma_p: Standard deviation of distribution P (fixed)
        mu_q_start: Starting mean of distribution Q
        mu_q_end: Ending mean of distribution Q
        sigma_q_start: Starting std dev of distribution Q
        sigma_q_end: Ending std dev of distribution Q
        n_frames: Number of frames in the animation
        fps: Frames per second
    """
    # Create parameter trajectories
    mu_q_traj = np.linspace(mu_q_start, mu_q_end, n_frames)
    sigma_q_traj = np.linspace(sigma_q_start, sigma_q_end, n_frames)

    # Set up the figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Pre-calculate x range
    x_min = min(mu_p - 4*sigma_p, mu_q_start - 4*sigma_q_start, mu_q_end - 4*sigma_q_end)
    x_max = max(mu_p + 4*sigma_p, mu_q_start + 4*sigma_q_start, mu_q_end + 4*sigma_q_end)
    x = np.linspace(x_min, x_max, 1000)

    # Calculate P (fixed)
    p = norm.pdf(x, mu_p, sigma_p)

    # Storage for KL divergence history
    kl_history = []

    def init():
        """Initialize the animation."""
        ax1.clear()
        ax2.clear()
        return []

    def animate(frame):
        """Animation function called for each frame."""
        ax1.clear()
        ax2.clear()

        # Get current Q parameters
        mu_q = mu_q_traj[frame]
        sigma_q = sigma_q_traj[frame]

        # Calculate Q and KL divergence
        q = norm.pdf(x, mu_q, sigma_q)
        kl = kl_divergence_gaussian(mu_p, sigma_p, mu_q, sigma_q)
        kl_history.append(kl)

        # Left plot: Distribution comparison
        ax1.plot(x, p, 'b-', linewidth=2.5, label=f'P: N({mu_p}, {sigma_p}²)')
        ax1.plot(x, q, 'r-', linewidth=2.5, label=f'Q: N({mu_q:.2f}, {sigma_q:.2f}²)')
        ax1.fill_between(x, p, alpha=0.3, color='blue')
        ax1.fill_between(x, q, alpha=0.3, color='red')
        ax1.set_xlabel('x', fontsize=12)
        ax1.set_ylabel('Probability Density', fontsize=12)
        ax1.set_title(f'Frame {frame+1}/{n_frames}\nKL Divergence: {kl:.4f}',
                     fontsize=13, fontweight='bold')
        ax1.legend(fontsize=11, loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, max(p.max(), q.max()) * 1.1])

        # Right plot: KL divergence over time
        frames_so_far = list(range(len(kl_history)))
        ax2.plot(frames_so_far, kl_history, 'g-', linewidth=2, marker='o', markersize=4)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3, linewidth=1)
        ax2.plot(frame, kl, 'ro', markersize=10, markeredgecolor='darkred', markeredgewidth=2)
        ax2.set_xlabel('Frame', fontsize=12)
        ax2.set_ylabel('KL Divergence', fontsize=12)
        ax2.set_title('D_KL(P||Q) Evolution', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, n_frames])

        # Set y-limit based on expected KL range
        if kl_history:
            y_margin = max(abs(max(kl_history)), abs(min(kl_history))) * 0.2
            ax2.set_ylim([min(kl_history) - y_margin, max(kl_history) + y_margin])

        plt.tight_layout()

        return []

    # Create animation
    print(f"Creating animation with {n_frames} frames...")
    anim = FuncAnimation(fig, animate, init_func=init, frames=n_frames,
                        interval=1000/fps, blit=True, repeat=True)

    # Save as GIF
    writer = PillowWriter(fps=fps)
    print(f"Saving GIF to {output_path}...")
    anim.save(output_path, writer=writer)
    print(f"GIF saved successfully!")

    plt.close()

    return output_path


def create_circular_morph_gif(output_path='kl_divergence_circular.gif',
                               mu_p=0, sigma_p=1,
                               radius=2, n_frames=60, fps=10):
    """
    Create a GIF where Q's mean moves in a circle around P.

    Args:
        output_path: Path to save the GIF
        mu_p: Mean of distribution P (fixed)
        sigma_p: Standard deviation of P (fixed)
        radius: Radius of the circular path
        n_frames: Number of frames
        fps: Frames per second
    """
    # Create circular trajectory for mu_q
    angles = np.linspace(0, 2*np.pi, n_frames)
    mu_q_traj = mu_p + radius * np.cos(angles)

    # Keep sigma_q close to sigma_p but with slight variation
    sigma_q_traj = sigma_p + 0.3 * np.sin(2*angles)

    # Set up figure
    fig = plt.figure(figsize=(16, 5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2], projection='polar')

    # Pre-calculate x range
    x_min = mu_p - radius - 4*max(sigma_p, sigma_q_traj.max())
    x_max = mu_p + radius + 4*max(sigma_p, sigma_q_traj.max())
    x = np.linspace(x_min, x_max, 1000)
    p = norm.pdf(x, mu_p, sigma_p)

    kl_history = []
    angle_history = []

    def init():
        ax1.clear()
        ax2.clear()
        ax3.clear()
        return []

    def animate(frame):
        ax1.clear()
        ax2.clear()
        ax3.clear()

        # Get current parameters
        mu_q = mu_q_traj[frame]
        sigma_q = sigma_q_traj[frame]
        angle = angles[frame]

        # Calculate Q and KL
        q = norm.pdf(x, mu_q, sigma_q)
        kl = kl_divergence_gaussian(mu_p, sigma_p, mu_q, sigma_q)
        kl_history.append(kl)
        angle_history.append(angle)

        # Left: Distributions
        ax1.plot(x, p, 'b-', linewidth=2.5, label=f'P: N({mu_p}, {sigma_p}²)')
        ax1.plot(x, q, 'r-', linewidth=2.5, label=f'Q: N({mu_q:.2f}, {sigma_q:.2f}²)')
        ax1.fill_between(x, p, alpha=0.3, color='blue')
        ax1.fill_between(x, q, alpha=0.3, color='red')
        ax1.axvline(mu_p, color='blue', linestyle='--', alpha=0.5, linewidth=1)
        ax1.axvline(mu_q, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax1.set_xlabel('x', fontsize=11)
        ax1.set_ylabel('Probability Density', fontsize=11)
        ax1.set_title(f'Distributions (Frame {frame+1}/{n_frames})', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # Middle: KL over time
        ax2.plot(range(len(kl_history)), kl_history, 'g-', linewidth=2)
        ax2.plot(frame, kl, 'ro', markersize=10)
        ax2.set_xlabel('Frame', fontsize=11)
        ax2.set_ylabel('KL Divergence', fontsize=11)
        ax2.set_title(f'D_KL(P||Q) = {kl:.4f}', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, n_frames])

        # Right: Polar plot showing position
        ax3.plot(angle_history, kl_history, 'g-', linewidth=2)
        ax3.plot(angle, kl, 'ro', markersize=10)
        ax3.set_title('KL vs Angle', fontsize=12, fontweight='bold', pad=20)
        ax3.set_theta_zero_location('E')
        ax3.set_theta_direction(1)

        plt.tight_layout()
        return []

    # Create and save animation
    print(f"Creating circular morph animation with {n_frames} frames...")
    anim = FuncAnimation(fig, animate, init_func=init, frames=n_frames,
                        interval=1000/fps, blit=True, repeat=True)

    writer = PillowWriter(fps=fps)
    print(f"Saving GIF to {output_path}...")
    anim.save(output_path, writer=writer)
    print(f"GIF saved successfully!")

    plt.close()

    return output_path


def create_convergence_gif(output_path='kl_divergence_convergence.gif',
                           mu_p=0, sigma_p=1,
                           mu_q_start=5, sigma_q_start=3,
                           n_frames=80, fps=15):
    """
    Create a GIF showing Q converging to P (KL divergence decreasing to 0).

    Args:
        output_path: Path to save the GIF
        mu_p: Mean of distribution P
        sigma_p: Standard deviation of P
        mu_q_start: Starting mean of Q
        sigma_q_start: Starting std dev of Q
        n_frames: Number of frames
        fps: Frames per second
    """
    # Create convergence trajectories (exponential decay)
    t = np.linspace(0, 1, n_frames)
    mu_q_traj = mu_p + (mu_q_start - mu_p) * np.exp(-5 * t)
    sigma_q_traj = sigma_p + (sigma_q_start - sigma_p) * np.exp(-5 * t)

    # Set up figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

    x_min = min(mu_p - 4*sigma_p, mu_q_start - 4*sigma_q_start)
    x_max = max(mu_p + 4*sigma_p, mu_q_start + 4*sigma_q_start)
    x = np.linspace(x_min, x_max, 1000)
    p = norm.pdf(x, mu_p, sigma_p)

    kl_history = []
    mu_diff_history = []
    sigma_diff_history = []

    def init():
        for ax in [ax1, ax2, ax3, ax4]:
            ax.clear()
        return []

    def animate(frame):
        for ax in [ax1, ax2, ax3, ax4]:
            ax.clear()

        # Current parameters
        mu_q = mu_q_traj[frame]
        sigma_q = sigma_q_traj[frame]

        # Calculate metrics
        q = norm.pdf(x, mu_q, sigma_q)
        kl = kl_divergence_gaussian(mu_p, sigma_p, mu_q, sigma_q)
        kl_history.append(kl)
        mu_diff_history.append(abs(mu_q - mu_p))
        sigma_diff_history.append(abs(sigma_q - sigma_p))

        # Top-left: Distributions
        ax1.plot(x, p, 'b-', linewidth=2.5, label=f'P: N({mu_p}, {sigma_p}²)')
        ax1.plot(x, q, 'r-', linewidth=2.5, label=f'Q: N({mu_q:.2f}, {sigma_q:.2f}²)')
        ax1.fill_between(x, p, alpha=0.3, color='blue')
        ax1.fill_between(x, q, alpha=0.3, color='red')
        ax1.set_title(f'Convergence: Frame {frame+1}/{n_frames}', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # Top-right: KL divergence
        ax2.plot(kl_history, 'g-', linewidth=2, marker='o', markersize=3)
        ax2.plot(frame, kl, 'ro', markersize=10)
        ax2.set_title(f'KL Divergence: {kl:.6f}', fontsize=13, fontweight='bold')
        ax2.set_xlabel('Frame', fontsize=11)
        ax2.set_ylabel('D_KL(P||Q)', fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, n_frames])

        # Bottom-left: Mean difference
        ax3.plot(mu_diff_history, 'b-', linewidth=2, marker='o', markersize=3)
        ax3.plot(frame, mu_diff_history[-1], 'ro', markersize=10)
        ax3.set_title(f'Mean Difference: {mu_diff_history[-1]:.6f}', fontsize=13, fontweight='bold')
        ax3.set_xlabel('Frame', fontsize=11)
        ax3.set_ylabel('|μ_Q - μ_P|', fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim([0, n_frames])

        # Bottom-right: Std dev difference
        ax4.plot(sigma_diff_history, 'purple', linewidth=2, marker='o', markersize=3)
        ax4.plot(frame, sigma_diff_history[-1], 'ro', markersize=10)
        ax4.set_title(f'Std Dev Difference: {sigma_diff_history[-1]:.6f}', fontsize=13, fontweight='bold')
        ax4.set_xlabel('Frame', fontsize=11)
        ax4.set_ylabel('|σ_Q - σ_P|', fontsize=11)
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim([0, n_frames])

        plt.tight_layout()
        return []

    # Create and save
    print(f"Creating convergence animation with {n_frames} frames...")
    anim = FuncAnimation(fig, animate, init_func=init, frames=n_frames,
                        interval=1000/fps, blit=True, repeat=True)

    writer = PillowWriter(fps=fps)
    print(f"Saving GIF to {output_path}...")
    anim.save(output_path, writer=writer)
    print(f"GIF saved successfully!")

    plt.close()

    return output_path


if __name__ == "__main__":
    print("="*70)
    print("Creating Morphing Distribution GIF...")
    print("="*70)
    create_morphing_distribution_gif(
        output_path='kl_divergence_morph.gif',
        mu_p=0, sigma_p=1,
        mu_q_start=-3, mu_q_end=3,
        sigma_q_start=0.5, sigma_q_end=2,
        n_frames=60, fps=10
    )

    print("\n" + "="*70)
    print("Creating Circular Morph GIF...")
    print("="*70)
    create_circular_morph_gif(
        output_path='kl_divergence_circular.gif',
        mu_p=0, sigma_p=1,
        radius=2.5,
        n_frames=60, fps=10
    )

    print("\n" + "="*70)
    print("Creating Convergence GIF...")
    print("="*70)
    create_convergence_gif(
        output_path='kl_divergence_convergence.gif',
        mu_p=0, sigma_p=1,
        mu_q_start=5, sigma_q_start=3,
        n_frames=80, fps=15
    )

    print("\n" + "="*70)
    print("All GIFs created successfully!")
    print("="*70)

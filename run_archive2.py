"""
Run Optimized SSD on the Archive (2) MATLAB datasets.

Loads LFP_BandPass.mat which contains:
  - s1, s2, s3, s4: individual source components (ground truth)
  - s: mixed signal (sum of components)

Decomposes 's' using Optimized SSD, then plots the results alongside
the ground truth components for comparison.
"""

import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
from scipy.signal import welch
import time
import os
import sys

# Import the optimized SSD from the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssd_optimized import SSD


def load_matlab_data(mat_path):
    """Load signals from the .mat file."""
    data = scipy.io.loadmat(mat_path)
    signals = {}
    for key in data:
        if not key.startswith('__'):
            signals[key] = data[key].flatten()
    return signals


def plot_decomposition(t, original, components, ground_truth, Fs, save_path=None):
    """
    Plot the SSD decomposition results vs ground truth.
    
    Parameters
    ----------
    t : array — time vector
    original : array — original mixed signal
    components : 2D array — SSD components (n_components x N)
    ground_truth : dict — ground truth signals {name: array}
    Fs : float — sampling frequency
    save_path : str — path to save the figure
    """
    n_comps = len(components)
    n_gt = len(ground_truth)
    
    fig, axes = plt.subplots(1 + n_comps + n_gt, 1, figsize=(14, 3 * (1 + n_comps + n_gt)))
    fig.suptitle('Optimized SSD Decomposition of LFP BandPass Signal', fontsize=14, fontweight='bold')
    
    # Plot original
    axes[0].plot(t, original, 'k', linewidth=0.5)
    axes[0].set_title('Original Mixed Signal (s)', fontsize=11)
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True, alpha=0.3)
    
    # Plot SSD components
    for i in range(n_comps):
        ax = axes[1 + i]
        ax.plot(t, components[i], linewidth=0.5)
        
        # Find dominant frequency of this component
        f, pxx = welch(components[i], Fs, nperseg=min(1024, len(components[i])))
        dom_freq = f[np.argmax(pxx)]
        
        ax.set_title(f'SSD Component {i+1} (dominant freq: {dom_freq:.1f} Hz)', fontsize=11)
        ax.set_ylabel('Amplitude')
        ax.grid(True, alpha=0.3)
    
    # Plot ground truth
    gt_names = sorted(ground_truth.keys())
    for i, name in enumerate(gt_names):
        ax = axes[1 + n_comps + i]
        ax.plot(t, ground_truth[name], 'r', linewidth=0.5, alpha=0.8)
        
        f, pxx = welch(ground_truth[name], Fs, nperseg=min(1024, len(ground_truth[name])))
        dom_freq = f[np.argmax(pxx)]
        
        ax.set_title(f'Ground Truth: {name} (dominant freq: {dom_freq:.1f} Hz)', fontsize=11)
        ax.set_ylabel('Amplitude')
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.close()


def plot_spectra(components, ground_truth, Fs, save_path=None):
    """Plot PSD comparison of SSD components vs ground truth."""
    n_comps = len(components)
    gt_names = sorted(ground_truth.keys())
    n_gt = len(gt_names)
    
    fig, axes = plt.subplots(max(n_comps, n_gt), 2, figsize=(14, 3 * max(n_comps, n_gt)))
    fig.suptitle('Power Spectral Density: SSD Components vs Ground Truth', fontsize=14, fontweight='bold')
    
    if max(n_comps, n_gt) == 1:
        axes = axes.reshape(1, 2)
    
    for i in range(max(n_comps, n_gt)):
        # SSD component spectrum
        if i < n_comps:
            f, pxx = welch(components[i], Fs, nperseg=min(1024, len(components[i])))
            axes[i, 0].semilogy(f, pxx, 'b', linewidth=0.8)
            axes[i, 0].set_title(f'SSD Component {i+1}', fontsize=10)
            axes[i, 0].set_ylabel('PSD')
            axes[i, 0].grid(True, alpha=0.3)
            axes[i, 0].set_xlim([0, Fs/2])
        else:
            axes[i, 0].axis('off')
        
        # Ground truth spectrum
        if i < n_gt:
            name = gt_names[i]
            f, pxx = welch(ground_truth[name], Fs, nperseg=min(1024, len(ground_truth[name])))
            axes[i, 1].semilogy(f, pxx, 'r', linewidth=0.8)
            axes[i, 1].set_title(f'Ground Truth: {name}', fontsize=10)
            axes[i, 1].set_ylabel('PSD')
            axes[i, 1].grid(True, alpha=0.3)
            axes[i, 1].set_xlim([0, Fs/2])
        else:
            axes[i, 1].axis('off')
    
    axes[-1, 0].set_xlabel('Frequency (Hz)')
    axes[-1, 1].set_xlabel('Frequency (Hz)')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.close()


def compute_correlation_matrix(components, ground_truth):
    """Compute correlation between each SSD component and each ground truth signal."""
    gt_names = sorted(ground_truth.keys())
    n_comps = len(components)
    n_gt = len(gt_names)
    
    corr_matrix = np.zeros((n_comps, n_gt))
    for i in range(n_comps):
        for j, name in enumerate(gt_names):
            corr_matrix[i, j] = np.abs(np.corrcoef(components[i], ground_truth[name])[0, 1])
    
    return corr_matrix, gt_names


def main():
    # ----- Configuration -----
    mat_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Archive (2)', 'LFP_BandPass.mat')
    Fs = 1000  # LFP data typically sampled at 1000 Hz (matches MATLAB SSD example)
    threshold = 0.01
    max_components = 10
    
    print("=" * 60)
    print("  Optimized SSD on Archive (2) MATLAB Dataset")
    print("=" * 60)
    
    # ----- Load Data -----
    print(f"\nLoading: {mat_path}")
    signals = load_matlab_data(mat_path)
    
    mixed_signal = signals['s']
    ground_truth = {k: signals[k] for k in ['s1', 's2', 's3', 's4']}
    N = len(mixed_signal)
    t = np.arange(N) / Fs
    
    print(f"  Signal length: {N} samples ({N/Fs:.2f} s)")
    print(f"  Sampling frequency: {Fs} Hz")
    print(f"  Ground truth components: {list(ground_truth.keys())}")
    
    # Print ground truth frequency info
    print("\n  Ground truth dominant frequencies:")
    for name in sorted(ground_truth.keys()):
        f, pxx = welch(ground_truth[name], Fs, nperseg=min(1024, N))
        dom_freq = f[np.argmax(pxx)]
        print(f"    {name}: {dom_freq:.1f} Hz  (std={ground_truth[name].std():.4f})")
    
    # ----- Run Optimized SSD -----
    print(f"\n{'-' * 60}")
    print(f"  Running Optimized SSD (threshold={threshold}, max_components={max_components})")
    print(f"{'-' * 60}")
    
    ssd = SSD(Fs=Fs, threshold=threshold, max_components=max_components)
    
    t_start = time.perf_counter()
    components = ssd.fit(mixed_signal)
    t_elapsed = time.perf_counter() - t_start
    
    print(f"\n  Decomposition completed in {t_elapsed:.3f} s")
    print(f"  Number of components extracted: {len(components)}")
    
    # ----- Reconstruction Error -----
    recon = np.sum(components, axis=0)
    recon_error = np.sum((recon - (mixed_signal - np.mean(mixed_signal)))**2)
    recon_error_rel = recon_error / np.sum((mixed_signal - np.mean(mixed_signal))**2)
    print(f"  Reconstruction error (relative): {recon_error_rel:.6e}")
    
    # ----- Correlation with Ground Truth -----
    print(f"\n{'-' * 60}")
    print("  Correlation Matrix (|corr| between SSD components & ground truth)")
    print(f"{'-' * 60}")
    
    corr_matrix, gt_names = compute_correlation_matrix(components, ground_truth)
    
    # Print header
    header = "          " + "  ".join(f"{name:>8s}" for name in gt_names)
    print(header)
    
    for i in range(len(components)):
        row = f"  Comp {i+1:2d}:"
        for j in range(len(gt_names)):
            val = corr_matrix[i, j]
            marker = " *" if val > 0.8 else "  "
            row += f"  {val:8.4f}{marker}"
        print(row)
    
    # Best matching
    print(f"\n  Best matches (by max correlation):")
    for j, name in enumerate(gt_names):
        best_comp = np.argmax(corr_matrix[:, j])
        best_corr = corr_matrix[best_comp, j]
        print(f"    {name} <-> SSD Component {best_comp+1}  (corr={best_corr:.4f})")
    
    # ----- Component frequencies -----
    print(f"\n  SSD Component dominant frequencies:")
    for i in range(len(components)):
        f, pxx = welch(components[i], Fs, nperseg=min(1024, N))
        dom_freq = f[np.argmax(pxx)]
        energy = np.sum(components[i]**2)
        print(f"    Component {i+1}: {dom_freq:.1f} Hz  (energy={energy:.4f})")
    
    # ----- Plot Results -----
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'thesis_figures')
    os.makedirs(fig_dir, exist_ok=True)
    
    plot_decomposition(
        t, mixed_signal, components, ground_truth, Fs,
        save_path=os.path.join(fig_dir, 'archive2_decomposition.png')
    )
    
    plot_spectra(
        components, ground_truth, Fs,
        save_path=os.path.join(fig_dir, 'archive2_spectra.png')
    )
    
    # ----- Correlation Heatmap -----
    fig, ax = plt.subplots(figsize=(8, max(3, len(components) * 0.6)))
    im = ax.imshow(corr_matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(gt_names)))
    ax.set_xticklabels(gt_names)
    ax.set_yticks(range(len(components)))
    ax.set_yticklabels([f'Comp {i+1}' for i in range(len(components))])
    ax.set_title('|Correlation| between SSD Components and Ground Truth')
    
    for i in range(len(components)):
        for j in range(len(gt_names)):
            ax.text(j, i, f'{corr_matrix[i,j]:.2f}', ha='center', va='center',
                    color='black' if corr_matrix[i,j] > 0.3 else 'white', fontsize=9)
    
    plt.colorbar(im, ax=ax, label='|Correlation|')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'archive2_correlation.png'), dpi=150, bbox_inches='tight')
    print(f"\nCorrelation heatmap saved to: {os.path.join(fig_dir, 'archive2_correlation.png')}")
    plt.close()
    
    print("\n" + "=" * 60)
    print("  Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()

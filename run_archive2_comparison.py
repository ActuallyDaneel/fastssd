"""
Side-by-side comparison: rSVD vs ARPACK on Archive (2) LFP BandPass data.
"""

import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssd_optimized import SSD


def load_matlab_data(mat_path):
    data = scipy.io.loadmat(mat_path)
    return {k: data[k].flatten() for k in data if not k.startswith('__')}


def run_ssd(signal, Fs, solver, threshold=0.01, max_components=10):
    """Run SSD with a given solver and return components + timing."""
    ssd = SSD(Fs=Fs, threshold=threshold, max_components=max_components, svd_solver=solver)
    t0 = time.perf_counter()
    components = ssd.fit(signal)
    elapsed = time.perf_counter() - t0
    return components, elapsed


def compute_correlations(components, ground_truth):
    """Return correlation matrix and best-match info."""
    gt_names = sorted(ground_truth.keys())
    n_comps = len(components)
    corr = np.zeros((n_comps, len(gt_names)))
    for i in range(n_comps):
        for j, name in enumerate(gt_names):
            corr[i, j] = np.abs(np.corrcoef(components[i], ground_truth[name])[0, 1])
    
    best = {}
    for j, name in enumerate(gt_names):
        idx = np.argmax(corr[:, j])
        best[name] = (idx + 1, corr[idx, j])
    
    return corr, gt_names, best


def print_results(label, components, elapsed, ground_truth, Fs, signal):
    """Print a summary block for one solver."""
    N = len(signal)
    recon = np.sum(components, axis=0)
    sig_centered = signal - np.mean(signal)
    recon_err = np.sum((recon - sig_centered)**2) / np.sum(sig_centered**2)
    
    corr, gt_names, best = compute_correlations(components, ground_truth)
    
    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    print(f"  Time:              {elapsed:.3f} s")
    print(f"  Components:        {len(components)}")
    print(f"  Recon error (rel): {recon_err:.6e}")
    
    print(f"\n  Correlation matrix:")
    header = "          " + "  ".join(f"{n:>8s}" for n in gt_names)
    print(header)
    for i in range(len(components)):
        row = f"  Comp {i+1:2d}:"
        for j in range(len(gt_names)):
            v = corr[i, j]
            m = " *" if v > 0.8 else "  "
            row += f"  {v:8.4f}{m}"
        print(row)
    
    print(f"\n  Best matches:")
    for name in gt_names:
        comp_idx, c = best[name]
        print(f"    {name} -> Comp {comp_idx}  (corr={c:.4f})")
    
    print(f"\n  Component frequencies:")
    for i in range(len(components)):
        f, pxx = welch(components[i], Fs, nperseg=min(1024, N))
        dom = f[np.argmax(pxx)]
        energy = np.sum(components[i]**2)
        print(f"    Comp {i+1:2d}: {dom:6.1f} Hz  (energy={energy:.2f})")
    
    return corr, gt_names, best


def plot_comparison(t, comps_rsvd, comps_arpack, ground_truth, Fs, save_path):
    """Side-by-side time-domain plot of rSVD vs ARPACK components."""
    gt_names = sorted(ground_truth.keys())
    n_gt = len(gt_names)
    # Show only the best-matching components for each ground truth
    _, _, best_rsvd = compute_correlations(comps_rsvd, ground_truth)
    _, _, best_arpack = compute_correlations(comps_arpack, ground_truth)
    
    fig, axes = plt.subplots(n_gt, 3, figsize=(18, 3.5 * n_gt))
    fig.suptitle('Side-by-Side: rSVD vs ARPACK on LFP BandPass', fontsize=15, fontweight='bold', y=1.01)
    
    col_labels = ['Ground Truth', 'rSVD (best match)', 'ARPACK (best match)']
    for col, label in enumerate(col_labels):
        axes[0, col].set_title(label, fontsize=13, fontweight='bold', pad=10)
    
    for row, name in enumerate(gt_names):
        gt_sig = ground_truth[name]
        f_gt, pxx_gt = welch(gt_sig, Fs, nperseg=min(1024, len(gt_sig)))
        gt_freq = f_gt[np.argmax(pxx_gt)]
        
        # Ground truth
        axes[row, 0].plot(t, gt_sig, 'k', linewidth=0.6)
        axes[row, 0].set_ylabel(f'{name}\n({gt_freq:.1f} Hz)', fontsize=10)
        axes[row, 0].grid(True, alpha=0.3)
        
        # rSVD best match
        idx_r = best_rsvd[name][0] - 1
        corr_r = best_rsvd[name][1]
        comp_r = comps_rsvd[idx_r]
        f_r, pxx_r = welch(comp_r, Fs, nperseg=min(1024, len(comp_r)))
        freq_r = f_r[np.argmax(pxx_r)]
        axes[row, 1].plot(t, comp_r, '#2196F3', linewidth=0.6)
        axes[row, 1].set_ylabel(f'Comp {idx_r+1}\nr={corr_r:.4f}\n{freq_r:.1f} Hz', fontsize=9)
        axes[row, 1].grid(True, alpha=0.3)
        
        # ARPACK best match
        idx_a = best_arpack[name][0] - 1
        corr_a = best_arpack[name][1]
        comp_a = comps_arpack[idx_a]
        f_a, pxx_a = welch(comp_a, Fs, nperseg=min(1024, len(comp_a)))
        freq_a = f_a[np.argmax(pxx_a)]
        axes[row, 2].plot(t, comp_a, '#E91E63', linewidth=0.6)
        axes[row, 2].set_ylabel(f'Comp {idx_a+1}\nr={corr_a:.4f}\n{freq_a:.1f} Hz', fontsize=9)
        axes[row, 2].grid(True, alpha=0.3)
    
    axes[-1, 0].set_xlabel('Time (s)')
    axes[-1, 1].set_xlabel('Time (s)')
    axes[-1, 2].set_xlabel('Time (s)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison figure saved: {save_path}")


def plot_correlation_comparison(corr_rsvd, corr_arpack, gt_names, n_comps_rsvd, n_comps_arpack, save_path):
    """Side-by-side correlation heatmaps."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(4, max(n_comps_rsvd, n_comps_arpack) * 0.55)))
    fig.suptitle('Correlation Heatmaps: rSVD vs ARPACK', fontsize=14, fontweight='bold')
    
    for ax, corr, n_comps, title, cmap in [
        (ax1, corr_rsvd, n_comps_rsvd, 'rSVD', 'Blues'),
        (ax2, corr_arpack, n_comps_arpack, 'ARPACK', 'Reds'),
    ]:
        im = ax.imshow(corr, cmap=cmap, vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(gt_names)))
        ax.set_xticklabels(gt_names)
        ax.set_yticks(range(n_comps))
        ax.set_yticklabels([f'Comp {i+1}' for i in range(n_comps)])
        ax.set_title(title, fontsize=12, fontweight='bold')
        
        for i in range(n_comps):
            for j in range(len(gt_names)):
                ax.text(j, i, f'{corr[i,j]:.2f}', ha='center', va='center',
                        color='white' if corr[i,j] > 0.5 else 'black', fontsize=8)
        
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Heatmap figure saved: {save_path}")


def plot_spectra_comparison(comps_rsvd, comps_arpack, ground_truth, Fs, save_path):
    """PSD overlay: rSVD vs ARPACK best-matching components against ground truth."""
    gt_names = sorted(ground_truth.keys())
    _, _, best_rsvd = compute_correlations(comps_rsvd, ground_truth)
    _, _, best_arpack = compute_correlations(comps_arpack, ground_truth)
    
    fig, axes = plt.subplots(len(gt_names), 1, figsize=(12, 3 * len(gt_names)))
    fig.suptitle('PSD Comparison: Ground Truth vs rSVD vs ARPACK', fontsize=14, fontweight='bold')
    
    for i, name in enumerate(gt_names):
        ax = axes[i]
        
        # Ground truth PSD
        f, pxx = welch(ground_truth[name], Fs, nperseg=min(1024, len(ground_truth[name])))
        ax.semilogy(f, pxx, 'k-', linewidth=1.2, label=f'Ground Truth ({name})', alpha=0.8)
        
        # rSVD best match
        idx_r = best_rsvd[name][0] - 1
        f, pxx = welch(comps_rsvd[idx_r], Fs, nperseg=min(1024, len(comps_rsvd[idx_r])))
        ax.semilogy(f, pxx, '#2196F3', linewidth=1.0, label=f'rSVD Comp {idx_r+1} (r={best_rsvd[name][1]:.3f})', linestyle='--')
        
        # ARPACK best match
        idx_a = best_arpack[name][0] - 1
        f, pxx = welch(comps_arpack[idx_a], Fs, nperseg=min(1024, len(comps_arpack[idx_a])))
        ax.semilogy(f, pxx, '#E91E63', linewidth=1.0, label=f'ARPACK Comp {idx_a+1} (r={best_arpack[name][1]:.3f})', linestyle=':')
        
        ax.set_xlim([0, Fs/2])
        ax.set_ylabel('PSD')
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Frequency (Hz)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Spectra figure saved: {save_path}")


def main():
    mat_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Archive (2)', 'LFP_BandPass.mat')
    Fs = 1000
    threshold = 0.01
    max_components = 10
    
    print("=" * 55)
    print("  rSVD vs ARPACK on Archive (2) LFP BandPass")
    print("=" * 55)
    
    signals = load_matlab_data(mat_path)
    mixed = signals['s']
    ground_truth = {k: signals[k] for k in ['s1', 's2', 's3', 's4']}
    N = len(mixed)
    t = np.arange(N) / Fs
    
    print(f"\n  Signal: {N} samples, {Fs} Hz, {N/Fs:.1f} s")
    print(f"  Ground truth frequencies:")
    for name in sorted(ground_truth.keys()):
        f, pxx = welch(ground_truth[name], Fs, nperseg=min(1024, N))
        print(f"    {name}: {f[np.argmax(pxx)]:.1f} Hz")
    
    # --- Run rSVD ---
    comps_rsvd, time_rsvd = run_ssd(mixed, Fs, 'rsvd', threshold, max_components)
    corr_rsvd, gt_names, best_rsvd = print_results(
        "rSVD (Randomized SVD)", comps_rsvd, time_rsvd, ground_truth, Fs, mixed
    )
    
    # --- Run ARPACK ---
    comps_arpack, time_arpack = run_ssd(mixed, Fs, 'arpack', threshold, max_components)
    corr_arpack, _, best_arpack = print_results(
        "ARPACK", comps_arpack, time_arpack, ground_truth, Fs, mixed
    )
    
    # --- Summary comparison ---
    print(f"\n\n{'=' * 55}")
    print(f"  SUMMARY COMPARISON")
    print(f"{'=' * 55}")
    print(f"\n  {'Metric':<30s}  {'rSVD':>10s}  {'ARPACK':>10s}")
    print(f"  {'-'*30}  {'-'*10}  {'-'*10}")
    print(f"  {'Time (s)':<30s}  {time_rsvd:10.3f}  {time_arpack:10.3f}")
    print(f"  {'Speedup':<30s}  {'':>10s}  {time_rsvd/time_arpack:10.2f}x")
    print(f"  {'Components extracted':<30s}  {len(comps_rsvd):10d}  {len(comps_arpack):10d}")
    
    recon_rsvd = np.sum(comps_rsvd, axis=0)
    recon_arpack = np.sum(comps_arpack, axis=0)
    sig_c = mixed - np.mean(mixed)
    err_rsvd = np.sum((recon_rsvd - sig_c)**2) / np.sum(sig_c**2)
    err_arpack = np.sum((recon_arpack - sig_c)**2) / np.sum(sig_c**2)
    print(f"  {'Recon error (rel)':<30s}  {err_rsvd:10.2e}  {err_arpack:10.2e}")
    
    print(f"\n  Best-match correlations:")
    print(f"  {'GT':<5s}  {'rSVD Comp':>10s}  {'r':>8s}  {'ARPACK Comp':>12s}  {'r':>8s}  {'Delta':>8s}")
    print(f"  {'-'*5}  {'-'*10}  {'-'*8}  {'-'*12}  {'-'*8}  {'-'*8}")
    for name in sorted(ground_truth.keys()):
        cr = best_rsvd[name]
        ca = best_arpack[name]
        delta = ca[1] - cr[1]
        print(f"  {name:<5s}  {'Comp '+str(cr[0]):>10s}  {cr[1]:8.4f}  {'Comp '+str(ca[0]):>12s}  {ca[1]:8.4f}  {delta:+8.4f}")
    
    # --- Plots ---
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'thesis_figures')
    os.makedirs(fig_dir, exist_ok=True)
    
    plot_comparison(t, comps_rsvd, comps_arpack, ground_truth, Fs,
                    os.path.join(fig_dir, 'archive2_rsvd_vs_arpack.png'))
    
    plot_correlation_comparison(corr_rsvd, corr_arpack, gt_names,
                                len(comps_rsvd), len(comps_arpack),
                                os.path.join(fig_dir, 'archive2_corr_heatmaps.png'))
    
    plot_spectra_comparison(comps_rsvd, comps_arpack, ground_truth, Fs,
                            os.path.join(fig_dir, 'archive2_psd_comparison.png'))
    
    print(f"\n{'=' * 55}")
    print(f"  Done!")
    print(f"{'=' * 55}")


if __name__ == '__main__':
    main()

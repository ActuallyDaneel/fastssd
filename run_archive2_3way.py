"""
3-way comparison: Regular SSD (baseline) vs rSVD vs ARPACK on Archive (2) LFP BandPass data.
Computes correlation between each solver's components and ground truth,
plus cross-solver correlation to check equivalence.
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
from ssd_regular import RegularSSD


def load_matlab_data(mat_path):
    data = scipy.io.loadmat(mat_path)
    return {k: data[k].flatten() for k in data if not k.startswith('__')}


def run_and_report(label, components, elapsed, ground_truth, Fs, signal):
    """Print summary for one solver."""
    gt_names = sorted(ground_truth.keys())
    N = len(signal)
    recon = np.sum(components, axis=0)
    sig_c = signal - np.mean(signal)
    recon_err = np.sum((recon - sig_c)**2) / np.sum(sig_c**2)

    # Correlation with ground truth
    corr = np.zeros((len(components), len(gt_names)))
    for i in range(len(components)):
        for j, name in enumerate(gt_names):
            corr[i, j] = np.abs(np.corrcoef(components[i], ground_truth[name])[0, 1])

    best = {}
    for j, name in enumerate(gt_names):
        idx = np.argmax(corr[:, j])
        best[name] = (idx, corr[idx, j])

    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    print(f"  Time:              {elapsed:.3f} s")
    print(f"  Components:        {len(components)}")
    print(f"  Recon error (rel): {recon_err:.6e}")

    print(f"\n  Best matches vs ground truth:")
    for name in gt_names:
        idx, c = best[name]
        f, pxx = welch(components[idx], Fs, nperseg=min(1024, N))
        dom = f[np.argmax(pxx)]
        print(f"    {name} -> Comp {idx+1}  (corr={c:.6f}, freq={dom:.1f} Hz)")

    return corr, gt_names, best


def cross_solver_correlation(comps_a, comps_b, gt, label_a, label_b):
    """Compute correlation between best-matching components of two solvers for each GT."""
    gt_names = sorted(gt.keys())

    # Find best match for each GT in each solver
    def best_matches(components):
        bm = {}
        for name in gt_names:
            best_corr = -1
            best_idx = 0
            for i in range(len(components)):
                c = np.abs(np.corrcoef(components[i], gt[name])[0, 1])
                if c > best_corr:
                    best_corr = c
                    best_idx = i
            bm[name] = best_idx
        return bm

    bm_a = best_matches(comps_a)
    bm_b = best_matches(comps_b)

    print(f"\n  Cross-solver correlation ({label_a} vs {label_b}):")
    print(f"  {'GT':<5s}  {label_a+' Comp':>12s}  {label_b+' Comp':>12s}  {'Correlation':>12s}")
    print(f"  {'-'*5}  {'-'*12}  {'-'*12}  {'-'*12}")

    for name in gt_names:
        idx_a = bm_a[name]
        idx_b = bm_b[name]
        # Correlate the two solver's best-matching components
        c = np.abs(np.corrcoef(comps_a[idx_a], comps_b[idx_b])[0, 1])
        print(f"  {name:<5s}  {'Comp '+str(idx_a+1):>12s}  {'Comp '+str(idx_b+1):>12s}  {c:12.6f}")


def main():
    mat_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Archive (2)', 'LFP_BandPass.mat')
    Fs = 1000
    threshold = 0.01
    max_components = 10

    print("=" * 55)
    print("  3-Way Comparison: Baseline vs rSVD vs ARPACK")
    print("  Archive (2) LFP BandPass Dataset")
    print("=" * 55)

    signals = load_matlab_data(mat_path)
    mixed = signals['s']
    ground_truth = {k: signals[k] for k in ['s1', 's2', 's3', 's4']}
    N = len(mixed)

    print(f"\n  Signal: {N} samples, {Fs} Hz, {N/Fs:.1f} s")
    print(f"  Ground truth frequencies:")
    for name in sorted(ground_truth.keys()):
        f, pxx = welch(ground_truth[name], Fs, nperseg=min(1024, N))
        print(f"    {name}: {f[np.argmax(pxx)]:.1f} Hz")

    # --- Run Regular SSD (baseline) ---
    print("\n\n>>> Running Regular SSD (baseline)...")
    ssd_reg = RegularSSD(Fs=Fs, threshold=threshold, max_components=max_components)
    t0 = time.perf_counter()
    comps_regular = ssd_reg.fit(mixed)
    time_regular = time.perf_counter() - t0
    corr_reg, gt_names, best_reg = run_and_report(
        "Regular SSD (Baseline)", comps_regular, time_regular, ground_truth, Fs, mixed
    )

    # --- Run rSVD (optimized) ---
    print("\n\n>>> Running Optimized SSD with rSVD...")
    ssd_rsvd = SSD(Fs=Fs, threshold=threshold, max_components=max_components, svd_solver='rsvd')
    t0 = time.perf_counter()
    comps_rsvd = ssd_rsvd.fit(mixed)
    time_rsvd = time.perf_counter() - t0
    corr_rsvd, _, best_rsvd = run_and_report(
        "Optimized SSD (rSVD)", comps_rsvd, time_rsvd, ground_truth, Fs, mixed
    )

    # --- Run ARPACK (optimized) ---
    print("\n\n>>> Running Optimized SSD with ARPACK...")
    ssd_arpack = SSD(Fs=Fs, threshold=threshold, max_components=max_components, svd_solver='arpack')
    t0 = time.perf_counter()
    comps_arpack = ssd_arpack.fit(mixed)
    time_arpack = time.perf_counter() - t0
    corr_arpack, _, best_arpack = run_and_report(
        "Optimized SSD (ARPACK)", comps_arpack, time_arpack, ground_truth, Fs, mixed
    )

    # --- Cross-solver correlations ---
    print(f"\n\n{'=' * 55}")
    print(f"  CROSS-SOLVER EQUIVALENCE")
    print(f"{'=' * 55}")

    cross_solver_correlation(comps_regular, comps_rsvd, ground_truth, "Baseline", "rSVD")
    cross_solver_correlation(comps_regular, comps_arpack, ground_truth, "Baseline", "ARPACK")
    cross_solver_correlation(comps_rsvd, comps_arpack, ground_truth, "rSVD", "ARPACK")

    # --- Summary table ---
    print(f"\n\n{'=' * 55}")
    print(f"  SUMMARY: Best GT Correlations")
    print(f"{'=' * 55}")
    print(f"  {'GT':<5s}  {'Baseline':>10s}  {'rSVD':>10s}  {'ARPACK':>10s}")
    print(f"  {'-'*5}  {'-'*10}  {'-'*10}  {'-'*10}")
    for name in sorted(ground_truth.keys()):
        cr = best_reg[name][1]
        cv = best_rsvd[name][1]
        ca = best_arpack[name][1]
        print(f"  {name:<5s}  {cr:10.6f}  {cv:10.6f}  {ca:10.6f}")

    print(f"\n  Timing: Baseline={time_regular:.3f}s  rSVD={time_rsvd:.3f}s  ARPACK={time_arpack:.3f}s")
    print(f"\n{'=' * 55}")
    print(f"  Done!")
    print(f"{'=' * 55}")


if __name__ == '__main__':
    main()

"""
Thesis Benchmark Suite v2 — Complete Figure & Data Generation
=============================================================
Generates all 9 experiments mapping to the 4 research questions
from the thesis proposal. All figures saved to thesis_figures/.

RQ1 (Memory):    Exp1, Exp2
RQ2 (Speed):     Exp3, Exp4
RQ3 (Accuracy):  Exp5, Exp6, Exp7, Exp8
RQ4 (CWRU):      Exp9
"""

import os
import sys
import time
import logging
import tracemalloc
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from scipy.signal import welch, hilbert, butter, sosfilt
from scipy.optimize import curve_fit
import scipy.io

# ── Setup ────────────────────────────────────────────────────────────────
OUTPUT_DIR = "thesis_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logger = logging.getLogger("thesis_bench")
logger.setLevel(logging.INFO)
# Clear previous handlers
logger.handlers.clear()
fh = logging.FileHandler(os.path.join(OUTPUT_DIR, "benchmark.log"), mode='w')
sh = logging.StreamHandler(sys.stdout)
fmt = logging.Formatter('%(message)s')
fh.setFormatter(fmt)
sh.setFormatter(fmt)
logger.addHandler(fh)
logger.addHandler(sh)

def log(msg):
    logger.info(msg)

# ── Imports ──────────────────────────────────────────────────────────────
from ssd_optimized import SSD
from ssd_regular import RegularSSD

try:
    from PyEMD import EMD as PyEMD_EMD, EEMD as PyEMD_EEMD
except ImportError:
    PyEMD_EMD = None
    PyEMD_EEMD = None
    log("WARNING: PyEMD not found. EMD/EEMD comparisons will be skipped.")

# ── Plot Style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
COLOR_OPT = '#2ca02c'   # Optimized SSD — green
COLOR_REG = '#1f77b4'   # Regular SSD — blue
COLOR_EMD = '#d62728'   # EMD — red
COLOR_EEMD = '#9467bd'  # EEMD — purple

# ── Helpers ──────────────────────────────────────────────────────────────
class EMDWrapper:
    def __init__(self, max_imfs=5):
        if PyEMD_EMD is not None:
            self.emd = PyEMD_EMD()
            self.emd.MAX_ITERATION = 1000
        self.max_imfs = max_imfs

    def fit(self, signal):
        if PyEMD_EMD is None:
            raise RuntimeError("PyEMD not installed")
        return self.emd.emd(np.array(signal), max_imf=self.max_imfs)

class EEMDWrapper:
    def __init__(self, max_imfs=5):
        if PyEMD_EEMD is not None:
            self.eemd = PyEMD_EEMD()
            self.eemd.trials = 20
            self.eemd.MAX_ITERATION = 1000
        self.max_imfs = max_imfs

    def fit(self, signal):
        if PyEMD_EEMD is None:
            raise RuntimeError("PyEMD not installed")
        return self.eemd.eemd(np.array(signal), max_imf=self.max_imfs)

def get_dominant_frequency(signal, Fs=100):
    if np.all(signal == 0):
        return 0.0
    f, Pxx = welch(signal, Fs, nperseg=min(len(signal), 256))
    return f[np.argmax(Pxx)]

def group_components(components, Fs, tolerance=1.0):
    if len(components) == 0:
        return []
    freqs = [get_dominant_frequency(c, Fs) for c in components]
    grouped, used = [], set()
    for i in range(len(components)):
        if i in used:
            continue
        curr = [components[i]]
        used.add(i)
        for j in range(i + 1, len(components)):
            if j in used:
                continue
            if abs(freqs[j] - freqs[i]) <= tolerance:
                curr.append(components[j])
                used.add(j)
        grouped.append(np.sum(curr, axis=0))
    return np.array(grouped)

def compute_correlation(extracted, ground_truth):
    if len(extracted) == 0:
        return 0.0
    best = 0
    for comp in extracted:
        corr = abs(np.corrcoef(comp, ground_truth)[0, 1])
        best = max(best, corr)
    return best

def get_envelope_spectrum(signal, Fs, nperseg=None):
    analytic = hilbert(signal)
    envelope = np.abs(analytic) - np.mean(np.abs(analytic))
    if nperseg is None:
        nperseg = min(len(signal), Fs)
    f, Pxx = welch(envelope, fs=Fs, nperseg=nperseg)
    return f, Pxx

def bandpass_filter(signal, Fs, low, high, order=5):
    """Apply a Butterworth bandpass filter."""
    sos = butter(order, [low, high], btype='band', fs=Fs, output='sos')
    return sosfilt(sos, signal)


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1: SCALABILITY (TIME & MEMORY) — RQ1
# ═════════════════════════════════════════════════════════════════════════
def exp1_scalability():
    log("\n" + "=" * 60)
    log("EXP 1: SCALABILITY — TIME & MEMORY vs SIGNAL LENGTH")
    log("=" * 60)
    log("  Using L = N//4 (proportional to N) to stress-test matrix construction")

    sizes = [500, 1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000]
    Fs = 100

    results = {m: {'time': [], 'mem': []} for m in ['Opt', 'Reg', 'EMD']}
    sizes_run = {m: [] for m in ['Opt', 'Reg', 'EMD']}

    for N in sizes:
        np.random.seed(42)
        t = np.arange(N) / Fs
        s = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 20 * t) + 0.1 * np.random.randn(N)
        L = N // 4  # Proportional L — forces large explicit matrices
        log(f"\n--- N = {N}, L = {L} ---")

        # Optimized SSD (implicit FFT-based operators, no matrix stored)
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            SSD(Fs=Fs, window_length=L, max_components=5).fit(s)
            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results['Opt']['time'].append(elapsed)
            results['Opt']['mem'].append(peak / 1e6)
            sizes_run['Opt'].append(N)
            log(f"  Opt SSD : {elapsed:.4f}s, {peak / 1e6:.2f} MB")
        except Exception as e:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            log(f"  Opt SSD : FAILED ({e})")

        # Regular SSD (explicit N x L matrix construction + full SVD)
        if N <= 5000:
            try:
                tracemalloc.start()
                t0 = time.perf_counter()
                RegularSSD(Fs=Fs, window_length=L, max_components=5).fit(s)
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                results['Reg']['time'].append(elapsed)
                results['Reg']['mem'].append(peak / 1e6)
                sizes_run['Reg'].append(N)
                log(f"  Reg SSD : {elapsed:.4f}s, {peak / 1e6:.2f} MB")
            except Exception as e:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                log(f"  Reg SSD : FAILED ({e})")

        # EMD
        if N <= 10000 and PyEMD_EMD is not None:
            try:
                tracemalloc.start()
                t0 = time.perf_counter()
                EMDWrapper(max_imfs=5).fit(s)
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                results['EMD']['time'].append(elapsed)
                results['EMD']['mem'].append(peak / 1e6)
                sizes_run['EMD'].append(N)
                log(f"  EMD     : {elapsed:.4f}s, {peak / 1e6:.2f} MB")
            except Exception as e:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                log(f"  EMD     : FAILED ({e})")

    # ── Plot ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    labels = {'Opt': 'Optimized SSD', 'Reg': 'Regular SSD', 'EMD': 'EMD'}
    colors = {'Opt': COLOR_OPT, 'Reg': COLOR_REG, 'EMD': COLOR_EMD}
    markers = {'Opt': 'o', 'Reg': '^', 'EMD': 's'}

    for m in ['Opt', 'Reg', 'EMD']:
        if sizes_run[m]:
            ax1.plot(sizes_run[m], results[m]['time'], marker=markers[m],
                     c=colors[m], label=labels[m], linewidth=2, markersize=6)
            ax2.plot(sizes_run[m], results[m]['mem'], marker=markers[m],
                     c=colors[m], label=labels[m], linewidth=2, markersize=6)

    ax1.set_xlabel('Signal Length N (samples)')
    ax1.set_ylabel('Execution Time (s)')
    ax1.set_title('Computational Complexity (L = N/4)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_xlabel('Signal Length N (samples)')
    ax2.set_ylabel('Peak Memory (MB)')
    ax2.set_title('Memory Footprint (L = N/4)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp1_scalability.png'))
    plt.close()
    log("-> Saved exp1_scalability.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2: MEMORY COMPLEXITY PROOF — RQ1
# ═════════════════════════════════════════════════════════════════════════
def exp2_memory_scaling():
    log("\n" + "=" * 60)
    log("EXP 2: MEMORY COMPLEXITY — O(N) vs O(N·L) PROOF")
    log("=" * 60)
    log("  Using L = N//4 so Regular SSD explicit matrix grows as O(N^2)")

    sizes = [500, 1000, 1500, 2000, 2500, 3000, 4000, 5000,
             8000, 10000, 15000, 20000]
    Fs = 100

    opt_mem, reg_mem = [], []
    opt_sizes, reg_sizes = [], []

    for N in sizes:
        np.random.seed(42)
        t = np.arange(N) / Fs
        s = np.sin(2 * np.pi * 5 * t) + 0.1 * np.random.randn(N)
        L = N // 4

        # Optimized SSD
        try:
            tracemalloc.start()
            SSD(Fs=Fs, window_length=L, max_components=3).fit(s)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            opt_mem.append(peak / 1e6)
            opt_sizes.append(N)
        except Exception:
            if tracemalloc.is_tracing():
                tracemalloc.stop()

        # Regular SSD (only feasible up to ~5000)
        if N <= 5000:
            try:
                tracemalloc.start()
                RegularSSD(Fs=Fs, window_length=L, max_components=3).fit(s)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                reg_mem.append(peak / 1e6)
                reg_sizes.append(N)
            except Exception:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()

    opt_sizes = np.array(opt_sizes, dtype=float)
    opt_mem = np.array(opt_mem)
    reg_sizes = np.array(reg_sizes, dtype=float)
    reg_mem = np.array(reg_mem)

    # Fit power-law: mem = a * N^b
    def power_law(x, a, b):
        return a * np.power(x, b)

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Optimized SSD fit
    if len(opt_sizes) >= 3:
        try:
            popt, _ = curve_fit(power_law, opt_sizes, opt_mem, p0=[1e-6, 1.0], maxfev=5000)
            ax.plot(opt_sizes, opt_mem, 'o', c=COLOR_OPT, markersize=7, label='Optimized SSD (measured)')
            x_fit = np.linspace(opt_sizes[0], opt_sizes[-1], 200)
            ax.plot(x_fit, power_law(x_fit, *popt), '--', c=COLOR_OPT, alpha=0.7,
                    label=f'Opt fit: O(N^{{{popt[1]:.2f}}})')
            log(f"  Opt SSD memory exponent: {popt[1]:.3f} (target ≈ 1.0 for O(N))")
        except Exception as e:
            ax.plot(opt_sizes, opt_mem, 'o-', c=COLOR_OPT, label='Optimized SSD')
            log(f"  Opt SSD curve fit failed: {e}")

    # Regular SSD fit
    if len(reg_sizes) >= 3:
        try:
            popt_r, _ = curve_fit(power_law, reg_sizes, reg_mem, p0=[1e-6, 2.0], maxfev=5000)
            ax.plot(reg_sizes, reg_mem, '^', c=COLOR_REG, markersize=7, label='Regular SSD (measured)')
            x_fit_r = np.linspace(reg_sizes[0], reg_sizes[-1], 200)
            ax.plot(x_fit_r, power_law(x_fit_r, *popt_r), '--', c=COLOR_REG, alpha=0.7,
                    label=f'Reg fit: O(N^{{{popt_r[1]:.2f}}})')
            log(f"  Reg SSD memory exponent: {popt_r[1]:.3f} (expected ≈ 2.0 for O(N·L))")
        except Exception as e:
            ax.plot(reg_sizes, reg_mem, '^-', c=COLOR_REG, label='Regular SSD')
            log(f"  Reg SSD curve fit failed: {e}")

    ax.set_xlabel('Signal Length N (samples)')
    ax.set_ylabel('Peak Memory Allocation (MB)')
    ax.set_title('Memory Complexity (L=N/4): Implicit O(N) vs Explicit O(N·L)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp2_memory_scaling.png'))
    plt.close()
    log("-> Saved exp2_memory_scaling.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3: REPRODUCIBILITY (MONTE CARLO) — RQ2
# ═════════════════════════════════════════════════════════════════════════
def exp3_reproducibility():
    log("\n" + "=" * 60)
    log("EXP 3: REPRODUCIBILITY — 1000 MONTE CARLO RUNS")
    log("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs

    # Complex non-stationary target signal
    s_base = np.sin(2 * np.pi * 5 * t)
    s_bursts = np.zeros(N)
    s_bursts[200:300] = 0.5 * np.sin(2 * np.pi * 30 * t[200:300])
    s_noise = 0.1 * np.random.RandomState(99).randn(N)
    s = s_base + s_bursts + s_noise

    runs = 1000
    log(f"  Running {runs} sequential Monte Carlo extractions...")
    first_imfs = []
    t_start = time.time()

    for i in range(runs):
        ssd = SSD(Fs=Fs, window_length='auto')
        comps = ssd.fit(s)
        first_imfs.append(comps[0] if len(comps) > 0 else np.zeros(N))
        if (i + 1) % 200 == 0:
            log(f"    Completed {i + 1}/{runs}")

    total_time = time.time() - t_start
    log(f"  Total time for {runs} runs: {total_time:.2f}s")

    first_imfs = np.array(first_imfs)
    variance_profile = np.var(first_imfs, axis=0)
    max_var = np.max(variance_profile)

    log(f"\n  ASSERTION: Max variance across {runs} runs = {max_var}")
    if max_var < 1e-20:
        log("  RESULT: ✓ DETERMINISTIC (σ² = 0)")
    else:
        log(f"  RESULT: ✗ Stochastic variance detected ({max_var:.2e})")

    # ── Plot ──
    fig, axs = plt.subplots(3, 1, figsize=(10, 8),
                            gridspec_kw={'height_ratios': [1, 2, 1]})

    axs[0].plot(t, s, color='black', linewidth=1)
    axs[0].set_title('Original Non-Stationary Signal (Base + Bursts + Noise)')
    axs[0].set_ylabel('Amplitude')

    # Overlay 100 runs transparently
    for i in range(100):
        axs[1].plot(t, first_imfs[i], color=COLOR_OPT, alpha=0.08)
    axs[1].plot(t, first_imfs[0], color=COLOR_OPT, linewidth=1.5, label='IMF 1')
    axs[1].set_title(f'{runs} Monte Carlo Extractions of IMF 1 (Overlaid)')
    axs[1].set_ylabel('Amplitude')
    axs[1].legend()

    axs[2].plot(t, variance_profile, color='red', linewidth=2)
    axs[2].set_title('Per-Sample Variance Across Runs (σ²)')
    axs[2].set_ylabel('Variance')
    axs[2].set_xlabel('Time (s)')
    axs[2].set_ylim(-1e-10, max(1e-9, max_var * 2))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp3_reproducibility.png'))
    plt.close()
    log("-> Saved exp3_reproducibility.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 4: COMPUTATIONAL COMPLEXITY CLASSIFICATION — RQ2
# ═════════════════════════════════════════════════════════════════════════
def exp4_complexity_class():
    log("\n" + "=" * 60)
    log("EXP 4: COMPUTATIONAL COMPLEXITY — O(N log N) FIT")
    log("=" * 60)
    log("  Using L = N//4, max_components=3")

    sizes = [500, 750, 1000, 1500, 2000, 3000, 4000, 5000,
             7000, 10000, 15000, 20000]
    Fs = 100
    n_repeats = 3  # Average over repeats for stability

    opt_times = []
    valid_sizes = []

    for N in sizes:
        np.random.seed(42)
        t = np.arange(N) / Fs
        s = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 20 * t) + 0.1 * np.random.randn(N)
        L = N // 4

        times = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            SSD(Fs=Fs, window_length=L, max_components=3).fit(s)
            times.append(time.perf_counter() - t0)

        avg = np.mean(times)
        opt_times.append(avg)
        valid_sizes.append(N)
        log(f"  N={N:6d}: {avg:.4f}s (mean of {n_repeats})")

    valid_sizes = np.array(valid_sizes, dtype=float)
    opt_times = np.array(opt_times)

    # Fit T = a * N * log(N) + b
    def nlogn(x, a, b):
        return a * x * np.log(x) + b

    # Fit T = a * N^b (power law for exponent estimation)
    def power_law(x, a, b):
        return a * np.power(x, b)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: Linear scale with N·log(N) fit
    ax1.plot(valid_sizes, opt_times, 'o', c=COLOR_OPT, markersize=7,
             label='Measured', zorder=5)
    try:
        popt_nl, _ = curve_fit(nlogn, valid_sizes, opt_times, p0=[1e-7, 0], maxfev=5000)
        x_fit = np.linspace(valid_sizes[0], valid_sizes[-1], 300)
        ax1.plot(x_fit, nlogn(x_fit, *popt_nl), '--', c=COLOR_OPT, alpha=0.7,
                 label=f'Fit: a·N·log(N) + b', linewidth=2)
        log(f"  N·log(N) fit: a={popt_nl[0]:.2e}, b={popt_nl[1]:.4f}")
    except Exception as e:
        log(f"  N·log(N) fit failed: {e}")

    ax1.set_xlabel('Signal Length N')
    ax1.set_ylabel('Execution Time (s)')
    ax1.set_title('Optimized SSD: N·log(N) Fit')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Right: Log-log with power-law exponent
    ax2.loglog(valid_sizes, opt_times, 'o', c=COLOR_OPT, markersize=7,
               label='Measured', zorder=5)
    try:
        popt_pw, _ = curve_fit(power_law, valid_sizes, opt_times, p0=[1e-6, 1.0], maxfev=5000)
        x_fit = np.linspace(valid_sizes[0], valid_sizes[-1], 300)
        ax2.loglog(x_fit, power_law(x_fit, *popt_pw), '--', c=COLOR_OPT, alpha=0.7,
                   label=f'Fit: O(N^{{{popt_pw[1]:.2f}}})', linewidth=2)
        log(f"  Power-law exponent: {popt_pw[1]:.3f} (target ≈ 1.0–1.3 for N·log(N))")
    except Exception as e:
        log(f"  Power-law fit failed: {e}")

    ax2.set_xlabel('Signal Length N')
    ax2.set_ylabel('Execution Time (s)')
    ax2.set_title('Log-Log Complexity (Power-Law Exponent)')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp4_complexity_class.png'))
    plt.close()
    log("-> Saved exp4_complexity_class.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 5: FREQUENCY RESOLUTION — RQ3
# ═════════════════════════════════════════════════════════════════════════
def exp5_freq_resolution():
    log("\n" + "=" * 60)
    log("EXP 5: FREQUENCY RESOLUTION LIMIT — SSD vs EMD")
    log("=" * 60)

    Fs = 100
    N = 2000
    t = np.arange(N) / Fs
    f1 = 10.0
    f2_list = [15.0, 13.0, 12.0, 11.5, 11.0, 10.5, 10.2]
    s1 = np.sin(2 * np.pi * f1 * t)

    res = {'f2': f2_list, 'Opt': [], 'Reg': [], 'EMD': [], 'EEMD': []}

    for f2 in f2_list:
        s2 = np.sin(2 * np.pi * f2 * t)
        s = s1 + s2

        # Optimized SSD
        opt_L = N // 3
        comps = SSD(Fs=Fs, window_length=opt_L).fit(s)
        c_opt = compute_correlation(comps, s1)
        res['Opt'].append(c_opt)

        # Regular SSD
        comps_reg = RegularSSD(Fs=Fs, window_length=opt_L).fit(s)
        c_reg = compute_correlation(comps_reg, s1)
        res['Reg'].append(c_reg)

        # EMD
        if PyEMD_EMD is not None:
            e_comps = EMDWrapper(max_imfs=5).fit(s)
            c_emd = compute_correlation(e_comps, s1)
        else:
            c_emd = 0
        res['EMD'].append(c_emd)

        # EEMD
        if PyEMD_EEMD is not None:
            ee_comps = EEMDWrapper(max_imfs=5).fit(s)
            c_eemd = compute_correlation(ee_comps, s1)
        else:
            c_eemd = 0
        res['EEMD'].append(c_eemd)

        log(f"  Δf={f2 - f1:5.1f} Hz | Opt={c_opt:.4f} | Reg={c_reg:.4f} | EMD={c_emd:.4f} | EEMD={c_eemd:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    df = np.array(f2_list) - f1
    ax.plot(df, res['Opt'], marker='o', c=COLOR_OPT, label='Optimized SSD', linewidth=2, markersize=7)
    ax.plot(df, res['Reg'], marker='^', c=COLOR_REG, label='Regular SSD', linewidth=2, markersize=7, alpha=0.8, linestyle='--')
    if PyEMD_EMD is not None:
        ax.plot(df, res['EMD'], marker='s', c=COLOR_EMD, label='EMD', linewidth=2, markersize=7)
    if PyEMD_EEMD is not None:
        ax.plot(df, res['EEMD'], marker='d', c=COLOR_EEMD, label='EEMD', linewidth=2, markersize=7)

    ax.set_xlabel('Frequency Difference Δf (Hz)')
    ax.set_ylabel('Pearson Correlation with Ground Truth')
    ax.set_title('Frequency Resolution Limit')
    ax.invert_xaxis()
    ax.axhline(0.707, color='gray', linestyle=':', alpha=0.5, label='Failure threshold (√2/2)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp5_freq_resolution.png'))
    plt.close()
    log("-> Saved exp5_freq_resolution.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 6: NOISE ROBUSTNESS — RQ3
# ═════════════════════════════════════════════════════════════════════════
def exp6_noise_robustness():
    log("\n" + "=" * 60)
    log("EXP 6: NOISE ROBUSTNESS — SNR SWEEP")
    log("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs
    s_clean = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 15 * t)
    clean_pwr = np.mean(s_clean ** 2)
    s_5hz = np.sin(2 * np.pi * 5 * t)

    snrs = np.linspace(30, -5, 8)
    res = {'SNR': snrs, 'Opt': [], 'Reg': [], 'EMD': [], 'EEMD': []}

    for snr in snrs:
        np.random.seed(42)
        noise_pwr = clean_pwr / (10 ** (snr / 10))
        noise = np.sqrt(noise_pwr) * np.random.randn(N)
        s_noisy = s_clean + noise

        # Optimized SSD — manual L = N//3 for best frequency separation
        opt_L = N // 3
        comps = group_components(SSD(Fs=Fs, window_length=opt_L).fit(s_noisy), Fs, 2.0)
        c_opt = compute_correlation(comps, s_5hz)
        res['Opt'].append(c_opt)

        # Regular SSD
        comps_reg = group_components(RegularSSD(Fs=Fs, window_length=opt_L).fit(s_noisy), Fs, 2.0)
        c_reg = compute_correlation(comps_reg, s_5hz)
        res['Reg'].append(c_reg)

        # EMD
        if PyEMD_EMD is not None:
            c_emd = compute_correlation(EMDWrapper(max_imfs=5).fit(s_noisy), s_5hz)
        else:
            c_emd = 0
        res['EMD'].append(c_emd)

        # EEMD
        if PyEMD_EEMD is not None:
            c_eemd = compute_correlation(EEMDWrapper(max_imfs=5).fit(s_noisy), s_5hz)
        else:
            c_eemd = 0
        res['EEMD'].append(c_eemd)

        log(f"  SNR {snr:5.1f} dB | Opt={c_opt:.4f} | Reg={c_reg:.4f} | EMD={c_emd:.4f} | EEMD={c_eemd:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(snrs, res['Opt'], marker='o', c=COLOR_OPT, label='Optimized SSD', linewidth=2, markersize=7)
    ax.plot(snrs, res['Reg'], marker='^', c=COLOR_REG, label='Regular SSD', linewidth=2, markersize=7, alpha=0.8, linestyle='--')
    if PyEMD_EMD is not None:
        ax.plot(snrs, res['EMD'], marker='s', c=COLOR_EMD, label='EMD', linewidth=2, markersize=7)
    if PyEMD_EEMD is not None:
        ax.plot(snrs, res['EEMD'], marker='d', c=COLOR_EEMD, label='EEMD', linewidth=2, markersize=7)
    ax.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax.set_ylabel('Target Component Correlation')
    ax.set_title('Robustness to White Gaussian Noise')
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp6_noise_robustness.png'))
    plt.close()
    log("-> Saved exp6_noise_robustness.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 7: MODE MIXING (TRANSIENTS) — RQ3
# ═════════════════════════════════════════════════════════════════════════
def exp7_mode_mixing():
    log("\n" + "=" * 60)
    log("EXP 7: MODE MIXING — TRANSIENT BURST IMMUNITY")
    log("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs

    s_base = np.sin(2 * np.pi * 5 * t)
    bursts = np.zeros(N)
    bursts[200:300] = 0.5 * np.sin(2 * np.pi * 40 * t[200:300])
    bursts[700:800] = 0.5 * np.sin(2 * np.pi * 40 * t[700:800])
    s = s_base + bursts

    opt_L = int(Fs / 5 * 1.5)  # 1.5 periods of 5Hz
    log(f"  Embedding window L = {opt_L}")

    c_opt = SSD(Fs=Fs, window_length=opt_L).fit(s)
    c_reg = RegularSSD(Fs=Fs, window_length=opt_L).fit(s)
    c_emd = EMDWrapper().fit(s) if PyEMD_EMD is not None else []

    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)

    axs[0].plot(t, s, color='k')
    axs[0].set_title('Original Signal (5 Hz Base + Intermittent 40 Hz Bursts)')
    axs[0].set_ylabel('Amplitude')

    if len(c_opt) > 0:
        axs[1].plot(t, c_opt[0], c=COLOR_OPT, label='IMF 1 (High)')
        if len(c_opt) > 1:
            axs[1].plot(t, c_opt[1], c=COLOR_OPT, alpha=0.5, label='IMF 2 (Base)')
    axs[1].set_title(f'Optimized SSD (L={opt_L})')
    axs[1].legend(loc='upper right')

    if len(c_reg) > 0:
        axs[2].plot(t, c_reg[0], c=COLOR_REG, label='IMF 1 (High)')
        if len(c_reg) > 1:
            axs[2].plot(t, c_reg[1], c=COLOR_REG, alpha=0.5, label='IMF 2 (Base)')
    axs[2].set_title(f'Regular SSD (L={opt_L})')
    axs[2].legend(loc='upper right')

    if len(c_emd) > 0:
        axs[3].plot(t, c_emd[0], c=COLOR_EMD, label='IMF 1 (Mode Mixed)')
        if len(c_emd) > 1:
            axs[3].plot(t, c_emd[1], c=COLOR_EMD, alpha=0.5, label='IMF 2')
    axs[3].set_title('EMD (Mode-Mixed)')
    axs[3].legend(loc='upper right')
    axs[3].set_xlabel('Time (s)')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp7_mode_mixing.png'))
    plt.close()
    log("-> Saved exp7_mode_mixing.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 8: FM TRACKING (CHIRP) — RQ3
# ═════════════════════════════════════════════════════════════════════════
def exp8_fm_tracking():
    log("\n" + "=" * 60)
    log("EXP 8: FM TRACKING — CHIRP SIGNAL DECOMPOSITION")
    log("=" * 60)

    Fs = 200
    N = 1000
    t = np.arange(N) / Fs
    f0, f1 = 5, 25
    c_rate = (f1 - f0) / (N / Fs)
    chirp = np.sin(2 * np.pi * (f0 + 0.5 * c_rate * t) * t)
    stable = 0.5 * np.sin(2 * np.pi * 40 * t)
    s = chirp + stable

    # Manual L: Fs/f_min * 2 = 200/5*2 = 80 to capture full chirp dynamics
    c_opt = SSD(Fs=Fs, window_length=80).fit(s)
    c_reg = RegularSSD(Fs=Fs, window_length=80).fit(s)
    c_emd = EMDWrapper().fit(s) if PyEMD_EMD is not None else []
    c_eemd = EEMDWrapper().fit(s) if PyEMD_EEMD is not None else []

    fig, axs = plt.subplots(5, 1, figsize=(11, 11), sharex=True)

    axs[0].plot(t, s, color='k')
    axs[0].set_title('Original Signal (Chirp 5→25 Hz + Stable 40 Hz)')

    if len(c_opt) > 0:
        axs[1].plot(t, c_opt[0], c=COLOR_OPT, label='IMF 1 (40 Hz)')
        if len(c_opt) > 1:
            axs[1].plot(t, c_opt[1], c='#8c564b', label='IMF 2 (Chirp)')
    axs[1].set_title('Optimized SSD Extraction')
    axs[1].legend(loc='upper left')

    if len(c_reg) > 0:
        axs[2].plot(t, c_reg[0], c=COLOR_REG, label='IMF 1 (40 Hz)')
        if len(c_reg) > 1:
            axs[2].plot(t, c_reg[1], c='#8c564b', alpha=0.8, label='IMF 2 (Chirp)')
    axs[2].set_title('Regular SSD Extraction')
    axs[2].legend(loc='upper left')

    if len(c_emd) > 0:
        axs[3].plot(t, c_emd[0], c=COLOR_EMD, label='IMF 1')
        if len(c_emd) > 1:
            axs[3].plot(t, c_emd[1], c=COLOR_EMD, alpha=0.5, label='IMF 2')
    axs[3].set_title('EMD Extraction')
    axs[3].legend(loc='upper left')

    if len(c_eemd) > 0:
        axs[4].plot(t, c_eemd[0], c=COLOR_EEMD, label='IMF 1')
        if len(c_eemd) > 1:
            axs[4].plot(t, c_eemd[1], c=COLOR_EEMD, alpha=0.5, label='IMF 2')
    axs[4].set_title('EEMD Extraction')
    axs[4].legend(loc='upper left')
    axs[4].set_xlabel('Time (s)')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp8_fm_tracking.png'))
    plt.close()
    log("-> Saved exp8_fm_tracking.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 9: CWRU BEARING FAULT DIAGNOSIS — RQ4
# ═════════════════════════════════════════════════════════════════════════
def exp9_cwru_bearing():
    log("\n" + "=" * 60)
    log("EXP 9: CWRU BEARING — REAL-WORLD SCALABILITY + FAULT DIAGNOSIS")
    log("=" * 60)

    # Load full CWRU outer-race fault recording
    mat_path = os.path.join("archive (1)", "raw", "OR007_6_1_136.mat")
    if not os.path.exists(mat_path):
        log(f"  ERROR: CWRU data not found at {mat_path}")
        return
    mat = scipy.io.loadmat(mat_path)
    de_key = [k for k in mat.keys() if k.endswith('_DE_time')]
    s_full = mat[de_key[0]].flatten()
    Fs = 12000
    rpm_key = [k for k in mat.keys() if k.endswith('RPM')]
    rpm = int(mat[rpm_key[0]].flatten()[0]) if rpm_key else 1797
    log(f"  Loaded {len(s_full)} samples ({len(s_full)/Fs:.1f}s), Fs={Fs}, RPM={rpm}")

    # Bearing fault frequency
    shaft_freq = rpm / 60
    bpfo = (9 / 2) * (1 - 0.3126 / 1.537) * (rpm / 60)
    log(f"  Shaft: {shaft_freq:.1f} Hz, BPFO: {bpfo:.1f} Hz")

    # ── PART A: SCALABILITY ON REAL DATA ──
    log("\n  --- PART A: Scalability on Real CWRU Data ---")
    L_test = 100
    max_comp = 5
    log(f"  Using L={L_test}, max_components={max_comp}")

    chunk_sizes = [5000, 10000, 25000, 50000, 100000, 200000, 400000]
    chunk_sizes = [n for n in chunk_sizes if n <= len(s_full)]

    results = {m: {'time': [], 'mem': []} for m in ['Opt', 'Reg', 'EMD']}
    sizes_run = {m: [] for m in ['Opt', 'Reg', 'EMD']}

    for N in chunk_sizes:
        s_chunk = s_full[:N]
        log(f"\n  N = {N:,} ({N/Fs:.1f}s)")

        # Optimized SSD
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            SSD(Fs=Fs, window_length=L_test, max_components=max_comp).fit(s_chunk)
            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results['Opt']['time'].append(elapsed)
            results['Opt']['mem'].append(peak / 1e6)
            sizes_run['Opt'].append(N)
            log(f"    Opt SSD : {elapsed:.2f}s, {peak/1e6:.1f} MB")
        except Exception as e:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            log(f"    Opt SSD : FAILED ({e})")

        # Regular SSD (explicit N x L matrix — expect slow/crash at large N)
        if N <= 50000:
            try:
                tracemalloc.start()
                t0 = time.perf_counter()
                RegularSSD(Fs=Fs, window_length=L_test, max_components=max_comp).fit(s_chunk)
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                results['Reg']['time'].append(elapsed)
                results['Reg']['mem'].append(peak / 1e6)
                sizes_run['Reg'].append(N)
                log(f"    Reg SSD : {elapsed:.2f}s, {peak/1e6:.1f} MB")
            except Exception as e:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                log(f"    Reg SSD : FAILED ({e})")

        # EMD (expect very slow at large N)
        if N <= 100000 and PyEMD_EMD is not None:
            try:
                tracemalloc.start()
                t0 = time.perf_counter()
                EMDWrapper(max_imfs=max_comp).fit(s_chunk)
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                results['EMD']['time'].append(elapsed)
                results['EMD']['mem'].append(peak / 1e6)
                sizes_run['EMD'].append(N)
                log(f"    EMD     : {elapsed:.2f}s, {peak/1e6:.1f} MB")
            except Exception as e:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                log(f"    EMD     : FAILED ({e})")

    # ── PART B: FAULT DIAGNOSIS ──
    log("\n  --- PART B: Envelope Spectrum (Bandpass + SSD) ---")
    bp_low, bp_high = 2000, 4000
    s_bp = bandpass_filter(s_full[:min(Fs*5, len(s_full))], Fs, bp_low, bp_high)
    comps = SSD(Fs=Fs, window_length=100, max_components=5).fit(s_bp)
    best = _select_fault_imf(comps, "Opt SSD")
    best = best / (np.std(best) + 1e-10)
    f_env, env_psd = get_envelope_spectrum(best, Fs, nperseg=min(len(s_bp), Fs*2))

    # ── PLOT ──
    fig, axs = plt.subplots(2, 1, figsize=(13, 9))
    labels = {'Opt': 'Optimized SSD', 'Reg': 'Regular SSD', 'EMD': 'EMD'}
    colors_map = {'Opt': COLOR_OPT, 'Reg': COLOR_REG, 'EMD': COLOR_EMD}
    markers = {'Opt': 'o', 'Reg': '^', 'EMD': 's'}

    for m in ['Opt', 'Reg', 'EMD']:
        if sizes_run[m]:
            axs[0].plot(np.array(sizes_run[m]) / 1000, results[m]['time'],
                        marker=markers[m], c=colors_map[m], label=labels[m],
                        linewidth=2, markersize=7)

    axs[0].set_xlabel('Signal Length (x1000 samples)')
    axs[0].set_ylabel('Execution Time (s)')
    axs[0].set_title(f'CWRU Bearing: Real-Data Scalability (L={L_test}, {max_comp} components)')
    axs[0].grid(True, alpha=0.3)
    axs[0].legend()

    # Annotate where methods stop
    if sizes_run['Reg'] and max(sizes_run['Reg']) < max(chunk_sizes):
        last_reg = max(sizes_run['Reg'])
        ymax = max(results['Opt']['time']) if results['Opt']['time'] else 1
        axs[0].axvline(last_reg/1000, color=COLOR_REG, linestyle=':', alpha=0.5)
        axs[0].text(last_reg/1000 + 5, ymax * 0.7, 'Reg SSD\nmax feasible',
                    fontsize=8, color=COLOR_REG)

    # Envelope spectrum
    axs[1].plot(f_env, env_psd, c=COLOR_OPT, linewidth=1.5, label='Opt SSD Envelope')
    axs[1].axvline(bpfo, color='blue', linestyle='--', alpha=0.8, linewidth=1.5,
                   label=f'BPFO ={bpfo:.0f} Hz')
    for h in range(2, 5):
        if bpfo * h < 500:
            axs[1].axvline(bpfo * h, color='blue', linestyle=':', alpha=0.4,
                           label=f'{h}xBPFO' if h == 2 else None)
    axs[1].axvline(shaft_freq, color='orange', linestyle='--', alpha=0.6,
                   label=f'Shaft ={shaft_freq:.0f} Hz')
    axs[1].set_xlim(0, 500)
    axs[1].set_xlabel('Frequency (Hz)')
    axs[1].set_ylabel('Spectral Power')
    axs[1].set_title('Fault Diagnosis: Envelope Spectrum of Best SSD Component')
    axs[1].legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp9_cwru_bearing.png'))
    plt.close()
    log("-> Saved exp9_cwru_bearing.png")


def _select_fault_imf(comps, name):
    """Select the component with highest kurtosis."""
    if len(comps) == 0:
        return np.zeros(12000)
    best_kurt, best_comp = 0, comps[0]
    log(f"  {name} kurtosis evaluation:")
    for i, c in enumerate(comps):
        var = np.var(c)
        if var < 1e-6:
            continue
        kurt = np.mean((c - np.mean(c)) ** 4) / (var ** 2 + 1e-10)
        log(f"    IMF {i}: kurt={kurt:.2f}")
        if kurt > best_kurt:
            best_kurt = kurt
            best_comp = c
    log(f"  -> Selected kurtosis={best_kurt:.2f}")
    return best_comp


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 10: OUTPUT EQUIVALENCE — Opt SSD ≡ Reg SSD
# ═════════════════════════════════════════════════════════════════════════
def exp10_output_equivalence():
    """
    Proves that Optimized SSD (implicit FFT operators + randomized SVD)
    produces the same decomposition as Regular SSD (explicit matrices + full SVD).
    Tests across 5 diverse signal types and reports:
      - Per-component correlation (best-match pairing)
      - Reconstruction MSE
      - Dominant-frequency agreement
    """
    log("\n" + "=" * 60)
    log("EXP 10: OUTPUT EQUIVALENCE — Opt SSD ≡ Reg SSD")
    log("=" * 60)

    Fs = 100
    np.random.seed(42)

    # --- Build test signals ---------------------------------------------------
    t1 = np.arange(0, 5, 1/Fs)          # 500 samples
    t2 = np.arange(0, 10, 1/Fs)         # 1000 samples

    signals = {
        'Pure 10 Hz tone':           (np.sin(2*np.pi*10*t1), Fs, 60),
        'Multi (5+20 Hz)':           (np.sin(2*np.pi*5*t2) + 0.6*np.sin(2*np.pi*20*t2), Fs, 60),
        'Noisy multi (SNR≈10 dB)':   (np.sin(2*np.pi*5*t2) + 0.6*np.sin(2*np.pi*20*t2)
                                      + 0.3*np.random.randn(len(t2)), Fs, 60),
        'Linear chirp 5→40 Hz':      (np.sin(2*np.pi*(5*t2 + 17.5/10*t2**2)), Fs, 60),
    }

    # Add CWRU real data if available
    cwru_path = os.path.join('archive (1)', 'raw', 'OR007_6_1_136.mat')
    if os.path.exists(cwru_path):
        mat = scipy.io.loadmat(cwru_path)
        s_cwru = mat['X136_DE_time'].flatten()[:2000]  # 2K samples, tractable for RegularSSD
        signals['CWRU bearing (N=2000)'] = (s_cwru, 12000, 100)

    # --- Run both algorithms and compare --------------------------------------
    results = []     # list of dicts for the summary table
    all_corrs = []   # for the bar chart

    for name, (sig, fs, L) in signals.items():
        log(f"\n  Signal: {name}  (N={len(sig)}, Fs={fs}, L={L})")

        # Run Optimized SSD
        opt = SSD(Fs=fs, window_length=L, max_components=5, threshold=0.01)
        comps_opt = opt.fit(sig)

        # Run Regular SSD
        reg = RegularSSD(Fs=fs, window_length=L, max_components=5, threshold=0.01)
        comps_reg = reg.fit(sig)

        n_opt = len(comps_opt)
        n_reg = len(comps_reg)
        log(f"    Components: Opt={n_opt}, Reg={n_reg}")

        # ---- Reconstruction comparison ----
        recon_opt = np.sum(comps_opt, axis=0) if n_opt > 0 else np.zeros_like(sig)
        recon_reg = np.sum(comps_reg, axis=0) if n_reg > 0 else np.zeros_like(sig)
        sig_centered = sig - np.mean(sig)
        sig_energy = np.sum(sig_centered**2)

        mse_opt = np.sqrt(np.mean((recon_opt - sig_centered)**2)) / (np.std(sig_centered) + 1e-10)
        mse_reg = np.sqrt(np.mean((recon_reg - sig_centered)**2)) / (np.std(sig_centered) + 1e-10)
        recon_corr = np.corrcoef(recon_opt.flatten(), recon_reg.flatten())[0, 1] if n_opt > 0 and n_reg > 0 else 0
        log(f"    Reconstruction correlation: {recon_corr:.6f}")
        log(f"    Normalized RMSE — Opt: {mse_opt:.6f}, Reg: {mse_reg:.6f}")

        # ---- Best-match component pairing ----
        n_min = min(n_opt, n_reg)
        comp_corrs = []
        freq_matches = []
        if n_min > 0:
            # Build correlation matrix
            corr_matrix = np.zeros((n_opt, n_reg))
            for i in range(n_opt):
                for j in range(n_reg):
                    corr_matrix[i, j] = abs(np.corrcoef(comps_opt[i], comps_reg[j])[0, 1])

            # Greedy best-match pairing
            used_reg = set()
            for i in range(n_opt):
                best_j = -1
                best_c = -1
                for j in range(n_reg):
                    if j not in used_reg and corr_matrix[i, j] > best_c:
                        best_c = corr_matrix[i, j]
                        best_j = j
                if best_j >= 0:
                    used_reg.add(best_j)
                    comp_corrs.append(best_c)

                    # Frequency agreement
                    f_opt = get_dominant_frequency(comps_opt[i], fs)
                    f_reg = get_dominant_frequency(comps_reg[best_j], fs)
                    freq_matches.append(abs(f_opt - f_reg))
                    log(f"    Comp {i}↔{best_j}: corr={best_c:.4f}, "
                        f"freq Opt={f_opt:.1f} Hz, Reg={f_reg:.1f} Hz, Δf={abs(f_opt-f_reg):.2f} Hz")

        mean_corr = np.mean(comp_corrs) if comp_corrs else 0
        max_freq_dev = max(freq_matches) if freq_matches else float('nan')
        all_corrs.append(recon_corr)

        results.append({
            'Signal': name,
            'N': len(sig),
            '#Opt': n_opt,
            '#Reg': n_reg,
            'Recon corr': recon_corr,
            'Mean comp corr': mean_corr,
            'Max Δf (Hz)': max_freq_dev,
            'NRMSE Opt': mse_opt,
            'NRMSE Reg': mse_reg,
        })

    # --- Figure: summary table + bar chart ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             gridspec_kw={'width_ratios': [2, 1]})

    # Left: table
    ax_table = axes[0]
    ax_table.axis('off')
    col_labels = ['Signal', 'N', '#Comp\nOpt', '#Comp\nReg',
                  'Recon\nCorr', 'Mean Comp\nCorr', 'Max Δf\n(Hz)']
    table_data = []
    for r in results:
        table_data.append([
            r['Signal'],
            str(r['N']),
            str(r['#Opt']),
            str(r['#Reg']),
            f"{r['Recon corr']:.4f}",
            f"{r['Mean comp corr']:.4f}",
            f"{r['Max Δf (Hz)']:.2f}" if not np.isnan(r['Max Δf (Hz)']) else '—',
        ])

    table = ax_table.table(cellText=table_data, colLabels=col_labels,
                           loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)

    # Color code correlation cells
    for i, r in enumerate(results):
        for j_col, val in [(4, r['Recon corr']), (5, r['Mean comp corr'])]:
            cell = table[i + 1, j_col]
            if val >= 0.99:
                cell.set_facecolor('#c6efce')  # green
            elif val >= 0.95:
                cell.set_facecolor('#ffeb9c')  # yellow
            else:
                cell.set_facecolor('#ffc7ce')  # red

    ax_table.set_title('Output Equivalence: Optimized SSD ≡ Regular SSD',
                       fontsize=13, fontweight='bold', pad=20)

    # Right: bar chart of mean component correlations
    ax_bar = axes[1]
    names_short = [n.split('(')[0].strip() if '(' in n else n for n in signals.keys()]
    bars = ax_bar.barh(range(len(all_corrs)), all_corrs,
                       color=[COLOR_OPT if c >= 0.99 else '#ffeb9c' if c >= 0.95 else COLOR_EMD
                              for c in all_corrs],
                       edgecolor='gray', linewidth=0.5)
    ax_bar.set_yticks(range(len(all_corrs)))
    ax_bar.set_yticklabels(names_short, fontsize=9)
    ax_bar.set_xlabel('Reconstruction Correlation')
    ax_bar.set_xlim(0.998, 1.001)
    ax_bar.axvline(1.0, color='gray', ls='--', alpha=0.5)
    ax_bar.axvline(0.99, color=COLOR_OPT, ls=':', alpha=0.5, label='0.99 threshold')
    ax_bar.legend(fontsize=8)
    ax_bar.set_title('Reconstruction Agreement', fontsize=11)

    # Annotate bars with values
    for i, c in enumerate(all_corrs):
        ax_bar.text(0.9985, i, f'{c:.6f}', va='center', ha='left',
                    fontsize=8, fontweight='bold', color='white')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp10_output_equivalence.png'))
    plt.close()
    log("-> Saved exp10_output_equivalence.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 11: OUTPUT EQUIVALENCE — Opt SSD ≡ Reg SSD
# ═════════════════════════════════════════════════════════════════════════
def exp11_output_equivalence_arpack():
    """
    Proves that Optimized SSD (implicit FFT operators + randomized SVD)
    produces the same decomposition as Regular SSD (explicit matrices + full SVD).
    Tests across 5 diverse signal types and reports:
      - Per-component correlation (best-match pairing)
      - Reconstruction MSE
      - Dominant-frequency agreement
    """
    log("\n" + "=" * 60)
    log("EXP 11: OUTPUT EQUIVALENCE — Opt SSD ≡ Reg SSD")
    log("=" * 60)

    Fs = 100
    np.random.seed(42)

    # --- Build test signals ---------------------------------------------------
    t1 = np.arange(0, 5, 1/Fs)          # 500 samples
    t2 = np.arange(0, 10, 1/Fs)         # 1000 samples

    signals = {
        'Pure 10 Hz tone':           (np.sin(2*np.pi*10*t1), Fs, 60),
        'Multi (5+20 Hz)':           (np.sin(2*np.pi*5*t2) + 0.6*np.sin(2*np.pi*20*t2), Fs, 60),
        'Noisy multi (SNR≈10 dB)':   (np.sin(2*np.pi*5*t2) + 0.6*np.sin(2*np.pi*20*t2)
                                      + 0.3*np.random.randn(len(t2)), Fs, 60),
        'Linear chirp 5→40 Hz':      (np.sin(2*np.pi*(5*t2 + 17.5/10*t2**2)), Fs, 60),
    }

    # Add CWRU real data if available
    cwru_path = os.path.join('archive (1)', 'raw', 'OR007_6_1_136.mat')
    if os.path.exists(cwru_path):
        mat = scipy.io.loadmat(cwru_path)
        s_cwru = mat['X136_DE_time'].flatten()[:2000]  # 2K samples, tractable for RegularSSD
        signals['CWRU bearing (N=2000)'] = (s_cwru, 12000, 100)

    # --- Run both algorithms and compare --------------------------------------
    results = []     # list of dicts for the summary table
    all_corrs = []   # for the bar chart

    for name, (sig, fs, L) in signals.items():
        log(f"\n  Signal: {name}  (N={len(sig)}, Fs={fs}, L={L})")

        # Run Optimized SSD
        opt = SSD(Fs=fs, window_length=L, max_components=5, threshold=0.01, svd_solver='arpack')
        comps_opt = opt.fit(sig)

        # Run Regular SSD
        reg = RegularSSD(Fs=fs, window_length=L, max_components=5, threshold=0.01)
        comps_reg = reg.fit(sig)

        n_opt = len(comps_opt)
        n_reg = len(comps_reg)
        log(f"    Components: Opt={n_opt}, Reg={n_reg}")

        # ---- Reconstruction comparison ----
        recon_opt = np.sum(comps_opt, axis=0) if n_opt > 0 else np.zeros_like(sig)
        recon_reg = np.sum(comps_reg, axis=0) if n_reg > 0 else np.zeros_like(sig)
        sig_centered = sig - np.mean(sig)
        sig_energy = np.sum(sig_centered**2)

        mse_opt = np.sqrt(np.mean((recon_opt - sig_centered)**2)) / (np.std(sig_centered) + 1e-10)
        mse_reg = np.sqrt(np.mean((recon_reg - sig_centered)**2)) / (np.std(sig_centered) + 1e-10)
        recon_corr = np.corrcoef(recon_opt.flatten(), recon_reg.flatten())[0, 1] if n_opt > 0 and n_reg > 0 else 0
        log(f"    Reconstruction correlation: {recon_corr:.6f}")
        log(f"    Normalized RMSE — Opt: {mse_opt:.6f}, Reg: {mse_reg:.6f}")

        # ---- Best-match component pairing ----
        n_min = min(n_opt, n_reg)
        comp_corrs = []
        freq_matches = []
        if n_min > 0:
            # Build correlation matrix
            corr_matrix = np.zeros((n_opt, n_reg))
            for i in range(n_opt):
                for j in range(n_reg):
                    corr_matrix[i, j] = abs(np.corrcoef(comps_opt[i], comps_reg[j])[0, 1])

            # Greedy best-match pairing
            used_reg = set()
            for i in range(n_opt):
                best_j = -1
                best_c = -1
                for j in range(n_reg):
                    if j not in used_reg and corr_matrix[i, j] > best_c:
                        best_c = corr_matrix[i, j]
                        best_j = j
                if best_j >= 0:
                    used_reg.add(best_j)
                    comp_corrs.append(best_c)

                    # Frequency agreement
                    f_opt = get_dominant_frequency(comps_opt[i], fs)
                    f_reg = get_dominant_frequency(comps_reg[best_j], fs)
                    freq_matches.append(abs(f_opt - f_reg))
                    log(f"    Comp {i}↔{best_j}: corr={best_c:.4f}, "
                        f"freq Opt={f_opt:.1f} Hz, Reg={f_reg:.1f} Hz, Δf={abs(f_opt-f_reg):.2f} Hz")

        mean_corr = np.mean(comp_corrs) if comp_corrs else 0
        max_freq_dev = max(freq_matches) if freq_matches else float('nan')
        all_corrs.append(recon_corr)

        results.append({
            'Signal': name,
            'N': len(sig),
            '#Opt': n_opt,
            '#Reg': n_reg,
            'Recon corr': recon_corr,
            'Mean comp corr': mean_corr,
            'Max Δf (Hz)': max_freq_dev,
            'NRMSE Opt': mse_opt,
            'NRMSE Reg': mse_reg,
        })

    # --- Figure: summary table + bar chart ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             gridspec_kw={'width_ratios': [2, 1]})

    # Left: table
    ax_table = axes[0]
    ax_table.axis('off')
    col_labels = ['Signal', 'N', '#Comp\nOpt', '#Comp\nReg',
                  'Recon\nCorr', 'Mean Comp\nCorr', 'Max Δf\n(Hz)']
    table_data = []
    for r in results:
        table_data.append([
            r['Signal'],
            str(r['N']),
            str(r['#Opt']),
            str(r['#Reg']),
            f"{r['Recon corr']:.4f}",
            f"{r['Mean comp corr']:.4f}",
            f"{r['Max Δf (Hz)']:.2f}" if not np.isnan(r['Max Δf (Hz)']) else '—',
        ])

    table = ax_table.table(cellText=table_data, colLabels=col_labels,
                           loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)

    # Color code correlation cells
    for i, r in enumerate(results):
        for j_col, val in [(4, r['Recon corr']), (5, r['Mean comp corr'])]:
            cell = table[i + 1, j_col]
            if val >= 0.99:
                cell.set_facecolor('#c6efce')  # green
            elif val >= 0.95:
                cell.set_facecolor('#ffeb9c')  # yellow
            else:
                cell.set_facecolor('#ffc7ce')  # red

    ax_table.set_title('Output Equivalence: Optimized SSD (ARPACK) ≡ Regular SSD',
                       fontsize=13, fontweight='bold', pad=20)

    # Right: bar chart of mean component correlations
    ax_bar = axes[1]
    names_short = [n.split('(')[0].strip() if '(' in n else n for n in signals.keys()]
    bars = ax_bar.barh(range(len(all_corrs)), all_corrs,
                       color=[COLOR_OPT if c >= 0.99 else '#ffeb9c' if c >= 0.95 else COLOR_EMD
                              for c in all_corrs],
                       edgecolor='gray', linewidth=0.5)
    ax_bar.set_yticks(range(len(all_corrs)))
    ax_bar.set_yticklabels(names_short, fontsize=9)
    ax_bar.set_xlabel('Reconstruction Correlation')
    ax_bar.set_xlim(0.998, 1.001)
    ax_bar.axvline(1.0, color='gray', ls='--', alpha=0.5)
    ax_bar.axvline(0.99, color=COLOR_OPT, ls=':', alpha=0.5, label='0.99 threshold')
    ax_bar.legend(fontsize=8)
    ax_bar.set_title('Reconstruction Agreement', fontsize=11)

    # Annotate bars with values
    for i, c in enumerate(all_corrs):
        ax_bar.text(0.9985, i, f'{c:.6f}', va='center', ha='left',
                    fontsize=8, fontweight='bold', color='white')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp11_output_equivalence_arpack.png'))
    plt.close()
    log("-> Saved exp11_output_equivalence_arpack.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 12: ABLATION STUDY — rSVD HYPERPARAMETERS
# ═════════════════════════════════════════════════════════════════════════
def exp12_ablation_study():
    log("\n" + "=" * 60)
    log("EXP 12: ABLATION STUDY — rSVD HYPERPARAMETERS")
    log("=" * 60)

    Fs = 100
    N = 2000
    t = np.arange(N) / Fs
    s_clean = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 30 * t)
    np.random.seed(42)
    s_noisy = s_clean + 0.5 * np.random.randn(N)

    L = N // 4
    
    # Baseline: Regular SSD
    t0 = time.perf_counter()
    reg = RegularSSD(Fs=Fs, window_length=L).fit(s_noisy)
    t_reg = time.perf_counter() - t0
    c_reg = reg[0] if len(reg) > 0 else np.zeros(N)

    ranks = [10, 20, 40, 60, 100, 150, 200, 300, 400]
    
    results_time = []
    results_err = []

    for rank in ranks:
        t0 = time.perf_counter()
        opt = SSD(Fs=Fs, window_length=L, svd_rank_limit=rank).fit(s_noisy)
        t_opt = time.perf_counter() - t0
        
        c_opt = opt[0] if len(opt) > 0 else np.zeros(N)
        err = np.linalg.norm(c_opt - c_reg) / (np.linalg.norm(c_reg) + 1e-10)
        
        results_time.append(t_opt)
        results_err.append(err)
        log(f"  Rank={rank:3d} | Time={t_opt:.4f}s | NRMSE={err:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(ranks, results_err, marker='o', c=COLOR_OPT, linewidth=2)
    ax1.set_yscale('log')
    ax1.set_xlabel('svd_rank_limit')
    ax1.set_ylabel('Reconstruction Error (NRMSE vs Reg)')
    ax1.set_title('Accuracy vs Rank Limit')
    ax1.grid(True, alpha=0.3)

    ax2.plot(ranks, results_time, marker='o', c=COLOR_OPT, linewidth=2, label='Optimized SSD Time')
    ax2.axhline(t_reg, color=COLOR_REG, linestyle='--', label='Regular SSD Time')
    ax2.set_xlabel('svd_rank_limit')
    ax2.set_ylabel('Execution Time (s)')
    ax2.set_title('Time vs Rank Limit')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp12_ablation_study.png'))
    plt.close()
    log("-> Saved exp12_ablation_study.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 13: BOUNDARY CONDITIONS — EDGE EFFECT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════
def exp13_boundary_conditions():
    log("\n" + "=" * 60)
    log("EXP 13: BOUNDARY CONDITIONS — EDGE EFFECT ANALYSIS")
    log("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs
    
    # Pure tone, no noise
    s = np.sin(2 * np.pi * 5 * t)
    L = 200

    comps_opt = SSD(Fs=Fs, window_length=L).fit(s)
    comps_reg = RegularSSD(Fs=Fs, window_length=L).fit(s)

    c_opt = comps_opt[0] if len(comps_opt) > 0 else np.zeros(N)
    c_reg = comps_reg[0] if len(comps_reg) > 0 else np.zeros(N)

    diff = np.abs(c_opt - c_reg)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

    ax1.plot(t, c_reg, c=COLOR_REG, label='Regular SSD', linewidth=3, alpha=0.6)
    ax1.plot(t, c_opt, c=COLOR_OPT, linestyle='--', label='Optimized SSD', linewidth=2)
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Reconstructed Component 1')
    ax1.legend()

    ax2.semilogy(t, diff + 1e-16, 'k-', label='Absolute Difference')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Absolute Error (log scale)')
    ax2.set_title('Edge Effect Comparison (Implicit vs Explicit Formulation)')
    ax2.axhline(1e-12, color='gray', linestyle='--', alpha=0.5, label='Machine Epsilon ~1e-12')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp13_boundary_conditions.png'))
    plt.close()
    log("-> Saved exp13_boundary_conditions.png")


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT 14: EQUIVALENCE DIVERGENCE UNDER NOISE
# ═════════════════════════════════════════════════════════════════════════
def exp14_noise_divergence():
    log("\n" + "=" * 60)
    log("EXP 14: EQUIVALENCE DIVERGENCE UNDER NOISE")
    log("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs
    s_clean = np.sin(2 * np.pi * 5 * t)
    clean_pwr = np.mean(s_clean ** 2)

    snrs = np.linspace(40, -10, 11)
    
    divergence_err = []
    corr_opt = []
    corr_reg = []

    L = N // 3

    for snr in snrs:
        np.random.seed(42)
        noise_pwr = clean_pwr / (10 ** (snr / 10))
        noise = np.sqrt(noise_pwr) * np.random.randn(N)
        s_noisy = s_clean + noise

        comps_opt = SSD(Fs=Fs, window_length=L).fit(s_noisy)
        comps_reg = RegularSSD(Fs=Fs, window_length=L).fit(s_noisy)

        c_opt = comps_opt[0] if len(comps_opt) > 0 else np.zeros(N)
        c_reg = comps_reg[0] if len(comps_reg) > 0 else np.zeros(N)

        # Measure divergence between the two outputs
        err = np.linalg.norm(c_opt - c_reg) / (np.linalg.norm(c_reg) + 1e-10)
        divergence_err.append(err)

        # Measure correlation to ground truth
        corr_o = np.corrcoef(c_opt, s_clean)[0, 1] if np.std(c_opt) > 0 else 0
        corr_r = np.corrcoef(c_reg, s_clean)[0, 1] if np.std(c_reg) > 0 else 0
        
        corr_opt.append(abs(corr_o))
        corr_reg.append(abs(corr_r))

        log(f"  SNR {snr:5.1f} dB | Divergence NRMSE={err:.4f} | Opt Corr={abs(corr_o):.4f} | Reg Corr={abs(corr_r):.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(snrs, divergence_err, 'k-o', linewidth=2)
    ax1.invert_xaxis()
    ax1.set_yscale('log')
    ax1.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax1.set_ylabel('Divergence (NRMSE between Opt & Reg)')
    ax1.set_title('Output Equivalence Breakdown Under Noise')
    ax1.grid(True, alpha=0.3)

    ax2.plot(snrs, corr_opt, marker='o', c=COLOR_OPT, label='Optimized SSD', linewidth=2)
    ax2.plot(snrs, corr_reg, marker='^', c=COLOR_REG, label='Regular SSD', linewidth=2, linestyle='--')
    ax2.invert_xaxis()
    ax2.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax2.set_ylabel('Pearson Correlation with Ground Truth')
    ax2.set_title('Ground Truth Accuracy')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp14_noise_divergence.png'))
    plt.close()
    log("-> Saved exp14_noise_divergence.png")


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t_total = time.time()
    log("=" * 60)
    log("THESIS BENCHMARK SUITE v2 — COMPLETE FIGURE GENERATION")
    log("=" * 60)
    log(f"Output directory: {OUTPUT_DIR}/")
    log(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    exp1_scalability()
    exp2_memory_scaling()
    exp3_reproducibility()
    exp4_complexity_class()
    exp5_freq_resolution()
    exp6_noise_robustness()
    exp7_mode_mixing()
    exp8_fm_tracking()
    exp9_cwru_bearing()
    exp10_output_equivalence()
    exp11_output_equivalence_arpack()
    exp12_ablation_study()
    exp13_boundary_conditions()
    exp14_noise_divergence()

    elapsed = time.time() - t_total
    log(f"\n{'=' * 60}")
    log(f"ALL 14 EXPERIMENTS COMPLETED in {elapsed:.1f} seconds.")
    log(f"Figures saved to {OUTPUT_DIR}/")
    log(f"{'=' * 60}")

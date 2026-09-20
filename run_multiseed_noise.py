"""
Multi-seed noise experiments for statistical robustness.
Runs exp14 (noise divergence) and exp6 (noise robustness) across
50 independent noise realizations per SNR level, reporting mean ± std.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch

# ── Imports from existing codebase ──
from ssd_optimized import SSD
from ssd_regular import RegularSSD

try:
    from PyEMD import EMD as PyEMD_EMD, EEMD as PyEMD_EEMD
except ImportError:
    PyEMD_EMD = None
    PyEMD_EEMD = None
    print("WARNING: PyEMD not found. EMD/EEMD will be skipped.")

OUTPUT_DIR = "thesis_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SEEDS = 50

# ── Plot style ──
plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
    'legend.fontsize': 9, 'figure.dpi': 150, 'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
COLOR_OPT  = '#2ca02c'
COLOR_REG  = '#1f77b4'
COLOR_EMD  = '#d62728'
COLOR_EEMD = '#9467bd'


# ── Helpers (from benchmark suite) ──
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


# ═════════════════════════════════════════════════════════════════════════
# EXP 14 MULTI-SEED: NOISE DIVERGENCE
# ═════════════════════════════════════════════════════════════════════════
def exp14_multiseed():
    print("\n" + "=" * 60)
    print(f"EXP 14 MULTI-SEED: NOISE DIVERGENCE ({N_SEEDS} realizations)")
    print("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs
    s_clean = np.sin(2 * np.pi * 5 * t)
    clean_pwr = np.mean(s_clean ** 2)

    snrs = np.linspace(40, -10, 11)
    L = N // 3

    # Storage: [n_snr, n_seeds]
    all_divergence = np.zeros((len(snrs), N_SEEDS))
    all_corr_opt = np.zeros((len(snrs), N_SEEDS))
    all_corr_reg = np.zeros((len(snrs), N_SEEDS))

    for si, snr in enumerate(snrs):
        noise_pwr = clean_pwr / (10 ** (snr / 10))
        for seed in range(N_SEEDS):
            rng = np.random.RandomState(seed)
            noise = np.sqrt(noise_pwr) * rng.randn(N)
            s_noisy = s_clean + noise

            comps_opt = SSD(Fs=Fs, window_length=L).fit(s_noisy)
            comps_reg = RegularSSD(Fs=Fs, window_length=L).fit(s_noisy)

            c_opt = comps_opt[0] if len(comps_opt) > 0 else np.zeros(N)
            c_reg = comps_reg[0] if len(comps_reg) > 0 else np.zeros(N)

            # NRMSE divergence
            err = np.linalg.norm(c_opt - c_reg) / (np.linalg.norm(c_reg) + 1e-10)
            all_divergence[si, seed] = err

            # Correlation to ground truth
            corr_o = np.corrcoef(c_opt, s_clean)[0, 1] if np.std(c_opt) > 0 else 0
            corr_r = np.corrcoef(c_reg, s_clean)[0, 1] if np.std(c_reg) > 0 else 0
            all_corr_opt[si, seed] = abs(corr_o)
            all_corr_reg[si, seed] = abs(corr_r)

        div_mean = np.mean(all_divergence[si])
        div_std = np.std(all_divergence[si])
        opt_mean = np.mean(all_corr_opt[si])
        opt_std = np.std(all_corr_opt[si])
        reg_mean = np.mean(all_corr_reg[si])
        reg_std = np.std(all_corr_reg[si])
        print(f"  SNR {snr:5.1f} dB | NRMSE={div_mean:.4f}±{div_std:.4f} "
              f"| Opt r={opt_mean:.4f}±{opt_std:.4f} "
              f"| Reg r={reg_mean:.4f}±{reg_std:.4f}")

    # ── Plot ──
    div_mean = np.mean(all_divergence, axis=1)
    div_std = np.std(all_divergence, axis=1)
    opt_mean = np.mean(all_corr_opt, axis=1)
    opt_std = np.std(all_corr_opt, axis=1)
    reg_mean = np.mean(all_corr_reg, axis=1)
    reg_std = np.std(all_corr_reg, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Divergence
    ax1.plot(snrs, div_mean, 'k-o', linewidth=2)
    ax1.fill_between(snrs, div_mean - div_std, div_mean + div_std,
                     alpha=0.2, color='gray', label=f'±1σ ({N_SEEDS} seeds)')
    ax1.invert_xaxis()
    ax1.set_yscale('log')
    ax1.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax1.set_ylabel('Divergence (NRMSE)')
    ax1.set_title('Output Equivalence Breakdown Under Noise')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Right: Ground truth correlation
    ax2.plot(snrs, opt_mean, marker='o', c=COLOR_OPT,
             label='FastSSD', linewidth=2)
    ax2.fill_between(snrs, opt_mean - opt_std, opt_mean + opt_std,
                     alpha=0.15, color=COLOR_OPT)
    ax2.plot(snrs, reg_mean, marker='^', c=COLOR_REG,
             label='Standard SSD', linewidth=2, linestyle='--')
    ax2.fill_between(snrs, reg_mean - reg_std, reg_mean + reg_std,
                     alpha=0.15, color=COLOR_REG)
    ax2.invert_xaxis()
    ax2.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax2.set_ylabel('Pearson Correlation with Ground Truth')
    ax2.set_title(f'Ground Truth Accuracy (mean ± 1σ, n={N_SEEDS})')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp14_noise_divergence.png'))
    plt.close()
    print("-> Saved exp14_noise_divergence.png")

    # Print summary for thesis
    print("\n  === THESIS SUMMARY (exp14) ===")
    # High SNR
    idx_20 = np.argmin(np.abs(snrs - 20))
    print(f"  SNR>=20dB: NRMSE = {div_mean[idx_20]:.6f} +/- {div_std[idx_20]:.6f}")
    # Low SNR
    idx_m10 = np.argmin(np.abs(snrs - (-10)))
    print(f"  SNR=-10dB: NRMSE = {div_mean[idx_m10]:.4f} +/- {div_std[idx_m10]:.4f}")
    print(f"  SNR=-10dB: Opt r = {opt_mean[idx_m10]:.4f} +/- {opt_std[idx_m10]:.4f}")
    print(f"  SNR=-10dB: Reg r = {reg_mean[idx_m10]:.4f} +/- {reg_std[idx_m10]:.4f}")
    # Check: does FastSSD win at every SNR?
    wins = np.sum(opt_mean > reg_mean)
    print(f"  FastSSD > Standard SSD at {wins}/{len(snrs)} SNR levels (in mean)")

    return {
        'snrs': snrs, 'div_mean': div_mean, 'div_std': div_std,
        'opt_mean': opt_mean, 'opt_std': opt_std,
        'reg_mean': reg_mean, 'reg_std': reg_std,
    }


# ═════════════════════════════════════════════════════════════════════════
# EXP 6 MULTI-SEED: NOISE ROBUSTNESS (4-WAY COMPARISON)
# ═════════════════════════════════════════════════════════════════════════
def exp6_multiseed():
    print("\n" + "=" * 60)
    print(f"EXP 6 MULTI-SEED: NOISE ROBUSTNESS ({N_SEEDS} realizations)")
    print("=" * 60)

    Fs = 100
    N = 1000
    t = np.arange(N) / Fs
    s_clean = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 15 * t)
    clean_pwr = np.mean(s_clean ** 2)
    s_5hz = np.sin(2 * np.pi * 5 * t)

    snrs = np.linspace(30, -5, 8)
    opt_L = N // 3

    methods = ['Opt', 'Reg', 'EMD', 'EEMD']
    all_corr = {m: np.zeros((len(snrs), N_SEEDS)) for m in methods}

    for si, snr in enumerate(snrs):
        noise_pwr = clean_pwr / (10 ** (snr / 10))
        for seed in range(N_SEEDS):
            rng = np.random.RandomState(seed)
            noise = np.sqrt(noise_pwr) * rng.randn(N)
            s_noisy = s_clean + noise

            # FastSSD
            comps = group_components(
                SSD(Fs=Fs, window_length=opt_L).fit(s_noisy), Fs, 2.0)
            all_corr['Opt'][si, seed] = compute_correlation(comps, s_5hz)

            # Standard SSD
            comps_reg = group_components(
                RegularSSD(Fs=Fs, window_length=opt_L).fit(s_noisy), Fs, 2.0)
            all_corr['Reg'][si, seed] = compute_correlation(comps_reg, s_5hz)

            # EMD
            if PyEMD_EMD is not None:
                try:
                    c_emd = compute_correlation(
                        EMDWrapper(max_imfs=5).fit(s_noisy), s_5hz)
                except:
                    c_emd = 0
            else:
                c_emd = 0
            all_corr['EMD'][si, seed] = c_emd

            # EEMD
            if PyEMD_EEMD is not None:
                try:
                    c_eemd = compute_correlation(
                        EEMDWrapper(max_imfs=5).fit(s_noisy), s_5hz)
                except:
                    c_eemd = 0
            else:
                c_eemd = 0
            all_corr['EEMD'][si, seed] = c_eemd

        line = f"  SNR {snr:5.1f} dB |"
        for m in methods:
            mu = np.mean(all_corr[m][si])
            sd = np.std(all_corr[m][si])
            line += f" {m}={mu:.4f}±{sd:.4f} |"
        print(line)

    # ── Plot ──
    colors = {'Opt': COLOR_OPT, 'Reg': COLOR_REG,
              'EMD': COLOR_EMD, 'EEMD': COLOR_EEMD}
    labels = {'Opt': 'FastSSD', 'Reg': 'Standard SSD',
              'EMD': 'EMD', 'EEMD': 'EEMD'}
    markers = {'Opt': 'o', 'Reg': '^', 'EMD': 's', 'EEMD': 'd'}
    linestyles = {'Opt': '-', 'Reg': '--', 'EMD': '-', 'EEMD': '-'}

    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        mu = np.mean(all_corr[m], axis=1)
        sd = np.std(all_corr[m], axis=1)
        ax.plot(snrs, mu, marker=markers[m], c=colors[m],
                label=labels[m], linewidth=2, markersize=7,
                linestyle=linestyles[m])
        ax.fill_between(snrs, mu - sd, mu + sd,
                        alpha=0.12, color=colors[m])

    ax.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax.set_ylabel('Target Component Correlation')
    ax.set_title(f'Robustness to White Gaussian Noise (mean ± 1σ, n={N_SEEDS})')
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'exp6_noise_robustness.png'))
    plt.close()
    print("-> Saved exp6_noise_robustness.png")

    # Print summary
    print("\n  === THESIS SUMMARY (exp6) ===")
    for si, snr in enumerate(snrs):
        line = f"  SNR {snr:5.1f} dB:"
        for m in methods:
            mu = np.mean(all_corr[m][si])
            sd = np.std(all_corr[m][si])
            line += f"  {labels[m]}={mu:.4f}±{sd:.4f}"
        print(line)

    # Check: does FastSSD win at every SNR in the mean?
    opt_mu = np.mean(all_corr['Opt'], axis=1)
    for m in ['Reg', 'EMD', 'EEMD']:
        m_mu = np.mean(all_corr[m], axis=1)
        wins = np.sum(opt_mu > m_mu)
        print(f"  FastSSD > {labels[m]} at {wins}/{len(snrs)} SNR levels (in mean)")

    return {m: {'mean': np.mean(all_corr[m], axis=1),
                'std': np.std(all_corr[m], axis=1)} for m in methods}


# ═════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import time
    t0 = time.time()
    # r14 = exp14_multiseed()  # Already completed
    r6 = exp6_multiseed()
    print(f"\nTotal time: {time.time() - t0:.1f}s")

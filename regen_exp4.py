"""
Regenerate exp4_complexity_class.png with only the a*N*log(N)+b fit.
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from ssd_optimized import SSD

OUTPUT_DIR = "thesis_figures"
COLOR_OPT = '#2ca02c'

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
    'legend.fontsize': 9, 'figure.dpi': 150, 'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

sizes = [500, 750, 1000, 1500, 2000, 3000, 4000, 5000,
         7000, 10000, 15000, 20000]
Fs = 100
n_repeats = 3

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
    print(f"  N={N:6d}: {avg:.4f}s (mean of {n_repeats})")

valid_sizes = np.array(valid_sizes, dtype=float)
opt_times = np.array(opt_times)

# Fit T = a * N * log(N) + b
def nlogn(x, a, b):
    return a * x * np.log(x) + b

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(valid_sizes, opt_times, 'o', c=COLOR_OPT, markersize=7,
        label='Measured', zorder=5)

popt_nl, _ = curve_fit(nlogn, valid_sizes, opt_times, p0=[1e-7, 0], maxfev=5000)
x_fit = np.linspace(valid_sizes[0], valid_sizes[-1], 300)
ax.plot(x_fit, nlogn(x_fit, *popt_nl), '--', c=COLOR_OPT, alpha=0.7,
        label=r'Fit: $a \cdot N \cdot \log(N) + b$', linewidth=2)

print(f"  N·log(N) fit: a={popt_nl[0]:.2e}, b={popt_nl[1]:.4f}")

# Compute R² for the fit
ss_res = np.sum((opt_times - nlogn(valid_sizes, *popt_nl))**2)
ss_tot = np.sum((opt_times - np.mean(opt_times))**2)
r_squared = 1 - ss_res / ss_tot
print(f"  R² = {r_squared:.4f}")

ax.set_xlabel('Signal Length N')
ax.set_ylabel('Execution Time (s)')
ax.set_title(r'FastSSD Empirical Complexity: $\mathcal{O}(N \log N)$ Fit')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'exp4_complexity_class.png'))
plt.close()
print("-> Saved exp4_complexity_class.png")

from thesis_benchmark_suite_v2 import exp10_output_equivalence, exp11_output_equivalence_arpack
import logging, sys
import numpy as np
from ssd_optimized import SSD
from ssd_regular import RegularSSD

Fs = 100
t2 = np.arange(0, 10, 1/Fs)
sig = np.sin(2*np.pi*(5*t2 + 17.5/10*t2**2))

print("RSVD:")
opt_rsvd = SSD(Fs=Fs, window_length=60, max_components=5, threshold=0.01, svd_solver='rsvd')
comps_opt_rsvd = opt_rsvd.fit(sig)
recon_opt_rsvd = np.sum(comps_opt_rsvd, axis=0) if len(comps_opt_rsvd) > 0 else np.zeros_like(sig)

print("ARPACK:")
opt_arpack = SSD(Fs=Fs, window_length=60, max_components=5, threshold=0.01, svd_solver='arpack')
comps_opt_arpack = opt_arpack.fit(sig)
recon_opt_arpack = np.sum(comps_opt_arpack, axis=0) if len(comps_opt_arpack) > 0 else np.zeros_like(sig)

print("REGULAR:")
reg = RegularSSD(Fs=Fs, window_length=60, max_components=5, threshold=0.01)
comps_reg = reg.fit(sig)
recon_reg = np.sum(comps_reg, axis=0) if len(comps_reg) > 0 else np.zeros_like(sig)

corr_rsvd = np.corrcoef(recon_opt_rsvd.flatten(), recon_reg.flatten())[0, 1]
corr_arpack = np.corrcoef(recon_opt_arpack.flatten(), recon_reg.flatten())[0, 1]

print(f"Corr RSVD: {corr_rsvd}")
print(f"Corr ARPACK: {corr_arpack}")

# Let's see the sum of correlations per component
def best_match(comps1, comps2):
    n_opt = len(comps1)
    n_reg = len(comps2)
    n_min = min(n_opt, n_reg)
    comp_corrs = []
    if n_min > 0:
        corr_matrix = np.zeros((n_opt, n_reg))
        for i in range(n_opt):
            for j in range(n_reg):
                corr_matrix[i, j] = abs(np.corrcoef(comps1[i], comps2[j])[0, 1])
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
    return np.mean(comp_corrs)

print(f"Mean Comp Corr RSVD: {best_match(comps_opt_rsvd, comps_reg)}")
print(f"Mean Comp Corr ARPACK: {best_match(comps_opt_arpack, comps_reg)}")


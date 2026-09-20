from thesis_benchmark_suite_v2 import exp10_output_equivalence
import numpy as np
from ssd_optimized import SSD
from ssd_regular import RegularSSD

Fs = 100
t2 = np.arange(0, 10, 1/Fs)
sig = np.sin(2*np.pi*(5*t2 + 17.5/10*t2**2))
v = sig - np.mean(sig)

# Regular SSD
l = 60
M = np.zeros((len(v), l))
for j in range(l):
    M[:, j] = np.roll(v, j)

U, S, Vt = np.linalg.svd(M, full_matrices=False)
print("Regular SVD:")
print(f"Total energy: {np.sum(S**2)}")
print(f"l * ||v||^2: {l * np.sum(v**2)}")

# Truncation in Regular
tot_e = np.sum(S**2)
cum_e = np.cumsum(S**2)
k_cutoff_reg = np.searchsorted(cum_e, 0.95 * tot_e) + 1
print(f"Regular k_cutoff: {k_cutoff_reg}")

# Now test what SSD does
S_opt = S[:55]  # Simulate ARPACK/RSVD returning 55
tot_e_wrong = np.sum(S_opt**2)
cum_e_wrong = np.cumsum(S_opt**2)
k_cutoff_wrong = np.searchsorted(cum_e_wrong, 0.95 * tot_e_wrong) + 1
print(f"SSD (Wrong total energy) k_cutoff: {k_cutoff_wrong}")

tot_e_correct = l * np.sum(v**2)
k_cutoff_correct = np.searchsorted(cum_e_wrong, 0.95 * tot_e_correct) + 1
print(f"SSD (Correct total energy) k_cutoff: {k_cutoff_correct}")


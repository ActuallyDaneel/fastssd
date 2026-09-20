from thesis_benchmark_suite_v2 import exp10_output_equivalence
import numpy as np
from ssd_optimized import SSD
from ssd_regular import RegularSSD

Fs = 100
t2 = np.arange(0, 10, 1/Fs)
sig = np.sin(2*np.pi*(5*t2 + 17.5/10*t2**2))

print("ARPACK:")
opt_arpack = SSD(Fs=Fs, window_length=60, max_components=5, threshold=0.01, svd_solver='arpack')
comps_opt_arpack = opt_arpack.fit(sig)

print("REGULAR:")
reg = RegularSSD(Fs=Fs, window_length=60, max_components=5, threshold=0.01)
comps_reg = reg.fit(sig)

print(f"Num comps ARPACK: {len(comps_opt_arpack)}")
print(f"Num comps REGULAR: {len(comps_reg)}")

for i in range(len(comps_opt_arpack)):
    if i < len(comps_reg):
        c_opt = comps_opt_arpack[i]
        c_reg = comps_reg[i]
        corr = np.corrcoef(c_opt, c_reg)[0, 1]
        print(f"Comp {i} corr: {corr:.6f}")


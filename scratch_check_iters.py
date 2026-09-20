import time
import numpy as np
from ssd_optimized import SSD

Fs = 100
N = 2000
t = np.arange(N) / Fs
s_clean = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 30 * t)
np.random.seed(42)
s_noisy = s_clean + 0.5 * np.random.randn(N)
L = N // 4

ranks = [10, 20, 40, 60, 100, 150, 200, 300, 400]

for rank in ranks:
    t0 = time.perf_counter()
    opt = SSD(Fs=Fs, window_length=L, svd_rank_limit=rank).fit(s_noisy)
    t_opt = time.perf_counter() - t0
    print(f"Rank={rank:3d} | Components extracted={len(opt)} | Time={t_opt:.4f}s")

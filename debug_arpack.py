import numpy as np
from ssd_optimized import SSD

def test_chirp(solver):
    Fs = 100
    t2 = np.arange(0, 10, 1/Fs)
    sig = np.sin(2*np.pi*(5*t2 + 17.5/10*t2**2))
    print(f"--- SOLVER: {solver} ---")
    opt = SSD(Fs=Fs, window_length=60, max_components=5, threshold=0.01, svd_solver=solver)
    comps = opt.fit(sig)
    print(f"Number of components extracted: {len(comps)}")

test_chirp('rsvd')
test_chirp('arpack')

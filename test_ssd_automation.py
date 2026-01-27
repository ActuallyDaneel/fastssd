import numpy as np
from ssd_optimized import SSD
import matplotlib.pyplot as plt

def test_ssd_automation():
    Fs = 100
    t = np.arange(0, 10, 1/Fs)
    # Signal: 5Hz (dominant) + 20Hz
    # Dominant period = 1/5 = 0.2s.
    # Expected L = 3 * (Fs / 5) = 3 * 20 = 60.
    s = np.sin(2*np.pi*5*t) + 0.5 * np.sin(2*np.pi*20*t)
    
    print("Testing SSD Automation...")
    ssd = SSD(Fs=Fs, window_length='auto')
    
    # We can't easily check internal L without mocking or modifying print, 
    # but we added a print statement in fit().
    
    comps = ssd.fit(s)
    
    print(f"Decomposed into {len(comps)} components")
    
    # Check reconstruction
    recon = np.sum(comps, axis=0)
    residual = s - np.mean(s) - recon
    error = np.sum(residual**2)
    print(f"Reconstruction Error: {error:.4f}")
    
    if error < 1e-2:
        print("SUCCESS: Reconstruction is accurate.")
    else:
        print("FAILURE: Reconstruction error too high.")
        
    # Check if we got reasonable number of components
    # Should be around 2-3 (5Hz, 20Hz, maybe trend/noise)
    if 1 <= len(comps) <= 5:
        print(f"SUCCESS: Reasonable number of components ({len(comps)}).")
    else:
        print(f"WARNING: Unexpected number of components ({len(comps)}).")

if __name__ == "__main__":
    test_ssd_automation()

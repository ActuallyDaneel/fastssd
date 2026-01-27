import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.signal import argrelextrema
import time
from ssd_optimized import SSD

# --- Basic EMD Implementation ---
class EMD:
    def __init__(self, max_imfs=10):
        self.max_imfs = max_imfs

    def fit(self, signal):
        signal = np.array(signal)
        imfs = []
        residue = signal.copy()
        
        for _ in range(self.max_imfs):
            # Sifting process
            h = residue.copy()
            sd = 1.0
            
            # Max iterations for sifting to avoid infinite loops
            for _ in range(100):
                # Find extrema
                max_peaks = argrelextrema(h, np.greater)[0]
                min_peaks = argrelextrema(h, np.less)[0]
                
                if len(max_peaks) < 2 or len(min_peaks) < 2:
                    break
                    
                # Interpolate envelopes
                # Add endpoints to ensure envelope covers whole signal
                max_peaks = np.concatenate(([0], max_peaks, [len(h)-1]))
                min_peaks = np.concatenate(([0], min_peaks, [len(h)-1]))
                
                # Use values at endpoints? 
                # Simple approach: just use signal values
                upper_env = CubicSpline(max_peaks, h[max_peaks])(np.arange(len(h)))
                lower_env = CubicSpline(min_peaks, h[min_peaks])(np.arange(len(h)))
                
                mean_env = (upper_env + lower_env) / 2
                prev_h = h.copy()
                h = h - mean_env
                
                # Check convergence (Standard Deviation)
                # Avoid division by zero
                eps = 1e-7
                sd = np.sum((prev_h - h)**2) / (np.sum(prev_h**2) + eps)
                if sd < 0.2: # Standard stop criterion
                    break
            
            imfs.append(h)
            residue = residue - h
            
            # Stop if residue is monotonic (trend)
            if len(argrelextrema(residue, np.greater)[0]) < 2:
                break
                
        imfs.append(residue)
        return np.array(imfs)

# --- Signal Generators ---

def get_mode_mixing_signal(Fs=100, duration=10):
    t = np.arange(0, duration, 1/Fs)
    # 5Hz continuous
    s1 = np.sin(2*np.pi*5*t)
    # 50Hz burst (intermittent)
    # Burst from t=2 to t=4, and t=6 to t=8
    burst = np.zeros_like(t)
    mask = ((t >= 2) & (t <= 4)) | ((t >= 6) & (t <= 8))
    burst[mask] = 1.0
    s2 = burst * np.sin(2*np.pi*50*t)
    
    return t, s1 + s2

def get_close_freq_signal(Fs=100, duration=10):
    t = np.arange(0, duration, 1/Fs)
    # 10Hz and 12Hz
    s = np.sin(2*np.pi*10*t) + np.sin(2*np.pi*12*t)
    return t, s

def get_impulse_noise_signal(Fs=1000, duration=2):
    t = np.arange(0, duration, 1/Fs)
    # Gaussian noise
    noise = np.random.normal(0, 1, len(t))
    # Impulses every 0.2s (5Hz fault)
    impulses = np.zeros_like(t)
    indices = np.arange(0, len(t), int(Fs/5))
    impulses[indices] = 5.0 # Strong impulses
    
    return t, noise + impulses

def get_massive_signal(points=1000000):
    Fs = 48000
    t = np.arange(points) / Fs
    # Simple mix
    s = np.sin(2*np.pi*50*t) + 0.5*np.random.randn(points)
    return t, s

# --- Tests ---

def get_dominant_frequency(signal, Fs=100):
    if np.all(signal == 0):
        return 0.0
    from scipy.signal import welch
    f, Pxx = welch(signal, Fs, nperseg=min(len(signal), 256))
    idx_max = np.argmax(Pxx)
    return f[idx_max]

def group_components(components, Fs, tolerance=1.0):
    """
    Groups components that have similar dominant frequencies.
    """
    if len(components) == 0:
        return []
        
    # Calculate freq for all components
    freqs = [get_dominant_frequency(c, Fs) for c in components]
    
    # Simple greedy grouping
    grouped_comps = []
    used_indices = set()
    
    for i in range(len(components)):
        if i in used_indices:
            continue
            
        current_group = [components[i]]
        base_freq = freqs[i]
        used_indices.add(i)
        
        for j in range(i + 1, len(components)):
            if j in used_indices:
                continue
                
            if abs(freqs[j] - base_freq) <= tolerance:
                current_group.append(components[j])
                used_indices.add(j)
                
        # Sum the group
        grouped_comps.append(np.sum(current_group, axis=0))
        
    return np.array(grouped_comps)

def plot_comparison(t, signal, ssd_comps, emd_imfs, title, filename):
    n_ssd = len(ssd_comps)
    n_emd = len(emd_imfs)
    
    # Calculate Fs from t
    if len(t) > 1:
        dt = t[1] - t[0]
        Fs = 1/dt
    else:
        Fs = 100
    
    fig, axes = plt.subplots(max(n_ssd, n_emd) + 1, 2, figsize=(15, 3*(max(n_ssd, n_emd)+1)), sharex=True)
    
    # Plot Original
    axes[0, 0].plot(t, signal, 'k')
    axes[0, 0].set_title(f"Original Signal ({title})")
    axes[0, 1].plot(t, signal, 'k')
    axes[0, 1].set_title(f"Original Signal ({title})")
    
    # Plot SSD
    for i in range(n_ssd):
        freq = get_dominant_frequency(ssd_comps[i], Fs)
        axes[i+1, 0].plot(t, ssd_comps[i])
        axes[i+1, 0].set_ylabel(f"SSD C{i+1}")
        axes[i+1, 0].set_title(f"Freq: {freq:.2f} Hz")
        
    # Plot EMD
    for i in range(n_emd):
        freq = get_dominant_frequency(emd_imfs[i], Fs)
        axes[i+1, 1].plot(t, emd_imfs[i])
        axes[i+1, 1].set_ylabel(f"EMD IMF{i+1}")
        axes[i+1, 1].set_title(f"Freq: {freq:.2f} Hz")
        
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved plot to {filename}")

def run_tests():
    print("=== Starting SSD vs EMD Comparison Tests ===")
    
    # 1. Mode Mixing
    print("\n--- Test 1: Mode Mixing Trap ---")
    t, s = get_mode_mixing_signal()
    
    # SSD
    start = time.time()
    ssd = SSD(Fs=100, window_length='auto')
    ssd_comps = ssd.fit(s)
    ssd_comps = group_components(ssd_comps, 100, tolerance=1.0) # Apply grouping
    ssd_time = time.time() - start
    print(f"SSD Time: {ssd_time:.4f}s, Components: {len(ssd_comps)} (Grouped)")
    
    # EMD
    start = time.time()
    emd = EMD()
    emd_imfs = emd.fit(s)
    emd_time = time.time() - start
    print(f"EMD Time: {emd_time:.4f}s, IMFs: {len(emd_imfs)}")
    
    # Check correlation for Mode Mixing
    if len(ssd_comps) > 0:
        c1 = ssd_comps[0]
        # s1 is 5Hz, s2 is 50Hz burst
        # Reconstruct s1, s2 from get_mode_mixing_signal
        _, s_mix = get_mode_mixing_signal()
        t_mix = np.arange(0, 10, 1/100)
        s1_ref = np.sin(2*np.pi*5*t_mix)
        
        corr_s1 = np.corrcoef(c1, s1_ref)[0, 1]
        print(f"  SSD C1 Correlation with 5Hz: {corr_s1:.4f}")
        
        # Residual should contain 50Hz?
        residual = s_mix - c1
        # Construct s2 ref
        burst = np.zeros_like(t_mix)
        mask = ((t_mix >= 2) & (t_mix <= 4)) | ((t_mix >= 6) & (t_mix <= 8))
        burst[mask] = 1.0
        s2_ref = burst * np.sin(2*np.pi*50*t_mix)
        
        corr_res_s2 = np.corrcoef(residual, s2_ref)[0, 1]
        print(f"  Residual Correlation with 50Hz Burst: {corr_res_s2:.4f}")
        
        # Check if C1 also contains 50Hz
        corr_c1_s2 = np.corrcoef(c1, s2_ref)[0, 1]
        print(f"  SSD C1 Correlation with 50Hz Burst: {corr_c1_s2:.4f}")

    plot_comparison(t, s, ssd_comps, emd_imfs, "Mode Mixing", "test_mode_mixing.png")
    
    # 2. Close Frequency
    print("\n--- Test 2: Close Frequency Separation ---")
    t, s = get_close_freq_signal()
    
    # SSD
    start = time.time()
    ssd = SSD(Fs=100, window_length='auto')
    ssd_comps = ssd.fit(s)
    ssd_comps = group_components(ssd_comps, 100, tolerance=0.5) # Tighter tolerance for close freq
    ssd_time = time.time() - start
    print(f"SSD Time: {ssd_time:.4f}s, Components: {len(ssd_comps)} (Grouped)")
    
    # EMD
    start = time.time()
    emd = EMD()
    emd_imfs = emd.fit(s)
    emd_time = time.time() - start
    print(f"EMD Time: {emd_time:.4f}s, IMFs: {len(emd_imfs)}")
    
    plot_comparison(t, s, ssd_comps, emd_imfs, "Close Frequency", "test_close_freq.png")
    
    # 3. Impulse in Noise
    print("\n--- Test 3: Impulse in Noise ---")
    t, s = get_impulse_noise_signal()
    
    # SSD
    start = time.time()
    ssd = SSD(Fs=1000, window_length='auto')
    ssd_comps = ssd.fit(s)
    # No grouping for noise test usually, but let's try loose grouping
    ssd_comps = group_components(ssd_comps, 1000, tolerance=5.0) 
    ssd_time = time.time() - start
    print(f"SSD Time: {ssd_time:.4f}s, Components: {len(ssd_comps)} (Grouped)")
    
    # EMD
    start = time.time()
    emd = EMD(max_imfs=5) # Limit IMFs for noise
    emd_imfs = emd.fit(s)
    emd_time = time.time() - start
    print(f"EMD Time: {emd_time:.4f}s, IMFs: {len(emd_imfs)}")
    
    # Plot only first few for clarity
    plot_comparison(t, s, ssd_comps[:5], emd_imfs[:5], "Impulse in Noise", "test_impulse_noise.png")
    
    # 4. Massive Scale
    print("\n--- Test 4: Massive Scale (1,000,000 points) ---")
    t, s = get_massive_signal()
    
    # SSD
    print("Running SSD on 1M points...")
    start = time.time()
    try:
        # Use svd_rank_limit=10 to save memory for this massive test
        ssd = SSD(Fs=48000, window_length='auto', svd_rank_limit=10)
        # We might want to limit max components for speed in this test
        ssd.max_components = 5 
        ssd_comps = ssd.fit(s)
        ssd_time = time.time() - start
        print(f"SSD Success! Time: {ssd_time:.4f}s")
    except MemoryError:
        print("SSD Failed: MemoryError")
    except Exception as e:
        print(f"SSD Failed: {e}")
        
    # EMD
    print("Skipping EMD for Massive Scale (too slow/inefficient for this demo).")
    # EMD would take forever with Python loops on 1M points.

if __name__ == "__main__":
    run_tests()

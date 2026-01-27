import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from ssd_optimized import SSD
import time

def get_dominant_frequency(signal, Fs):
    """
    Calculates the dominant frequency of a signal using Welch's method.
    """
    if np.all(signal == 0):
        return 0.0, 0.0
        
    f, Pxx = welch(signal, Fs, nperseg=min(len(signal), 1024))
    idx_max = np.argmax(Pxx)
    dom_freq = f[idx_max]
    power = Pxx[idx_max]
    return dom_freq, power

def plot_classified_components(t, original_signal, components, Fs, title, filename):
    """
    Plots components with their classified dominant frequency.
    """
    n_comps = len(components)
    fig, axes = plt.subplots(n_comps + 1, 1, figsize=(10, 2 * (n_comps + 1)), sharex=True)
    
    if n_comps == 0:
        print(f"No components to plot for {title}")
        return

    # Plot Original
    axes[0].plot(t, original_signal, 'k')
    axes[0].set_title(f"Original Signal: {title}")
    axes[0].grid(True, alpha=0.3)
    
    # Plot Components
    for i, comp in enumerate(components):
        freq, power = get_dominant_frequency(comp, Fs)
        
        # Determine label based on frequency
        label = f"SSD C{i+1}: {freq:.2f} Hz"
        
        # Add a descriptive note if it matches expected patterns
        if 4.5 <= freq <= 5.5:
            label += " (Matches 5Hz Signal)"
        elif 45 <= freq <= 55:
            label += " (Matches 50Hz Burst)"
        elif 9.5 <= freq <= 10.5:
            label += " (Matches 10Hz Signal)"
        elif 11.5 <= freq <= 12.5:
            label += " (Matches 12Hz Signal)"
            
        axes[i+1].plot(t, comp, 'b')
        axes[i+1].set_ylabel(f"C{i+1}")
        axes[i+1].set_title(label)
        axes[i+1].grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved classified plot to {filename}")

def run_frequency_verification():
    print("=== Running SSD Frequency Classification Verification ===")
    
    # 1. Mode Mixing Test (5Hz + 50Hz Burst)
    print("\n--- Test 1: Mode Mixing (5Hz + 50Hz Burst) ---")
    Fs = 100
    duration = 10
    t = np.arange(0, duration, 1/Fs)
    
    # 5Hz continuous
    s1 = np.sin(2*np.pi*5*t)
    # 50Hz burst
    burst = np.zeros_like(t)
    mask = ((t >= 2) & (t <= 4)) | ((t >= 6) & (t <= 8))
    burst[mask] = 1.0
    s2 = burst * np.sin(2*np.pi*50*t)
    
    signal = s1 + s2
    
    ssd = SSD(Fs=Fs, window_length='auto')
    comps = ssd.fit(signal)
    
    # Check Residual for the burst if not in components
    recon = np.sum(comps, axis=0)
    residual = signal - np.mean(signal) - recon
    
    # If residual has significant energy, treat it as a component for visualization
    res_freq, res_power = get_dominant_frequency(residual, Fs)
    print(f"Residual Dominant Frequency: {res_freq:.2f} Hz (Power: {res_power:.4f})")
    
    all_comps = list(comps)
    if res_power > 0.01: # Arbitrary threshold for visualization
        print("Adding residual to plot as it contains significant energy.")
        all_comps.append(residual)
        
    plot_classified_components(t, signal, all_comps, Fs, "Mode Mixing (5Hz + 50Hz Burst)", "classified_mode_mixing.png")
    
    # 2. Close Frequency Test (10Hz + 12Hz)
    print("\n--- Test 2: Close Frequency (10Hz + 12Hz) ---")
    Fs = 100
    t = np.arange(0, 10, 1/Fs)
    s = np.sin(2*np.pi*10*t) + np.sin(2*np.pi*12*t)
    
    ssd = SSD(Fs=Fs, window_length='auto')
    comps = ssd.fit(s)
    
    plot_classified_components(t, s, comps, Fs, "Close Frequency (10Hz + 12Hz)", "classified_close_freq.png")

if __name__ == "__main__":
    run_frequency_verification()

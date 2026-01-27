import numpy as np
import time
from ssd_regular import RegularSSD
from ssd_optimized import SSD
import matplotlib.pyplot as plt

def verify_correctness():
    print("=== Verifying SSD Optimizations Correctness ===")
    
    # 1. Generate Test Signal
    Fs = 100
    duration = 5
    t = np.arange(0, duration, 1/Fs)
    
    # Signal: Trend + 2 Oscillations
    # Trend: Quadratic
    trend = 0.5 * t**2 - 2*t + 5
    # Oscillations: 5Hz and 12Hz
    s1 = 2.0 * np.sin(2*np.pi*5*t)
    s2 = 1.0 * np.sin(2*np.pi*12*t)
    
    signal = trend + s1 + s2
    
    print(f"Signal generated: {len(signal)} samples, Fs={Fs}Hz")
    print("Components: Quadratic Trend, 5Hz Sine, 12Hz Sine")
    
    # 2. Setup Parameters
    # We must use fixed parameters to ensure fair comparison
    # Auto window length might vary slightly if PSD estimation differs slightly (though it shouldn't)
    # So we fix L.
    L = 150 
    
    # 3. Run Regular SSD
    print("\n--- Running Regular SSD (Reference) ---")
    start_reg = time.perf_counter()
    ssd_reg = RegularSSD(Fs=Fs, window_length=L)
    comps_reg = ssd_reg.fit(signal)
    end_reg = time.perf_counter()
    time_reg = end_reg - start_reg
    print(f"Regular SSD finished in {time_reg:.4f}s. Extracted {len(comps_reg)} components.")
    
    # 4. Run Optimized SSD
    print("\n--- Running Optimized SSD (Candidate) ---")
    start_opt = time.perf_counter()
    # Use svd_rank_limit >= L to ensure we don't truncate too early for this test, 
    # although for these simple components small rank is fine.
    ssd_opt = SSD(Fs=Fs, window_length=L, svd_rank_limit=L)
    comps_opt = ssd_opt.fit(signal)
    end_opt = time.perf_counter()
    time_opt = end_opt - start_opt
    print(f"Optimized SSD finished in {time_opt:.4f}s. Extracted {len(comps_opt)} components.")
    
    # 5. Compare Results
    print("\n--- Comparison Results ---")
    
    # Check number of components
    if len(comps_reg) != len(comps_opt):
        print(f"WARNING: Number of components differ! Regular: {len(comps_reg)}, Optimized: {len(comps_opt)}")
    
    n_comp = min(len(comps_reg), len(comps_opt))
    
    print(f"{'Comp':<5} | {'Freq Reg':<10} | {'Freq Opt':<10} | {'RMSE':<10} | {'Rel Err %':<10} | {'Status':<6}")
    print("-" * 75)
    
    all_passed = True
    
    from scipy.signal import welch
    def get_dom_freq(sig, fs):
        f, p = welch(sig, fs, nperseg=len(sig))
        return f[np.argmax(p)]

    for i in range(n_comp):
        c_reg = comps_reg[i]
        c_opt = comps_opt[i]
        
        f_reg = get_dom_freq(c_reg, Fs)
        f_opt = get_dom_freq(c_opt, Fs)
        
        # Error metrics
        diff = c_reg - c_opt
        rmse = np.sqrt(np.mean(diff**2))
        
        # Relative error (norm of diff / norm of ref)
        norm_ref = np.sqrt(np.mean(c_reg**2))
        if norm_ref < 1e-9: norm_ref = 1e-9
        rel_err = (rmse / norm_ref) * 100
        
        status = "PASS" if rel_err < 1.0 else "FAIL"
        if status == "FAIL": all_passed = False
        
        print(f"C{i+1:<4} | {f_reg:<10.2f} | {f_opt:<10.2f} | {rmse:<10.2e} | {rel_err:<10.4f} | {status}")

    print("-" * 75)
    
    if all_passed:
        print("\nSUCCESS: All components match within tolerance.")
    else:
        print("\nFAILURE: Significant differences detected.")
        
    # 6. Verify Reconstruction
    recon_reg = np.sum(comps_reg, axis=0)
    recon_opt = np.sum(comps_opt, axis=0)
    
    res_reg = signal - np.mean(signal) - recon_reg
    res_opt = signal - np.mean(signal) - recon_opt
    
    rem_energy_reg = np.sum(res_reg**2)
    rem_energy_opt = np.sum(res_opt**2)
    
    print(f"\nResidual Energy (Regular):   {rem_energy_reg:.6f}")
    print(f"Residual Energy (Optimized): {rem_energy_opt:.6f}")
    
    if abs(rem_energy_reg - rem_energy_opt) < 1e-4:
        print("Residual energies are consistent.")
    else:
        print("WARNING: Residual energies differ.")

if __name__ == "__main__":
    verify_correctness()

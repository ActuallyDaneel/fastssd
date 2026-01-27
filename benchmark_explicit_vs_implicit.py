import numpy as np
import time
import scipy.linalg
from scipy.fft import fft, ifft

def benchmark_matrix_ops():
    print(f"{'N':<10} | {'Explicit (s)':<15} | {'Implicit (s)':<15} | {'Speedup':<10} | {'Memory (Est. MB)':<15}")
    print("-" * 75)

    sizes = [1000, 2000, 5000, 10000, 20000]
    
    for N in sizes:
        # Signal and vector setup
        L = N // 2
        K = N - L + 1
        signal = np.random.randn(N)
        v = np.random.randn(K)
        
        # --- Explicit Method ---
        # Construct Hankel matrix X (L x K)
        mem_mb = (L * K * 8) / (1024 * 1024)
        
        try:
            if mem_mb > 2000: # Skip if > 2GB
                raise MemoryError("Too large")

            # Warmup / Check if it's too slow to loop
            start_check = time.perf_counter()
            c = signal[0:L]
            r = signal[L-1:N]
            X = scipy.linalg.hankel(c, r)
            res_explicit = X @ v
            end_check = time.perf_counter()
            
            single_run_time = end_check - start_check
            
            if single_run_time < 0.1:
                iterations = 10
                start_explicit = time.perf_counter()
                for _ in range(iterations):
                    X = scipy.linalg.hankel(c, r)
                    res_explicit = X @ v
                end_explicit = time.perf_counter()
                time_explicit = (end_explicit - start_explicit) / iterations
            else:
                time_explicit = single_run_time
            
        except MemoryError:
            time_explicit = float('inf')
        except Exception as e:
            time_explicit = float('inf')

        # --- Implicit Method (FFT Convolution) ---
        n_fft = 1
        while n_fft < N + K:
            n_fft <<= 1
            
        # Loop for implicit as it is very fast
        iterations_implicit = 100
        start_implicit = time.perf_counter()
        
        for _ in range(iterations_implicit):
            S_fft = np.fft.rfft(signal, n=n_fft)
            V_fft = np.fft.rfft(v, n=n_fft)
            Res_fft = S_fft * V_fft
            res_implicit_full = np.fft.irfft(Res_fft, n=n_fft)
            res_implicit = res_implicit_full[:L]
        
        end_implicit = time.perf_counter()
        time_implicit = (end_implicit - start_implicit) / iterations_implicit
        
        # Results
        if time_implicit < 1e-9: time_implicit = 1e-9
        
        if time_explicit == float('inf'):
            speedup = "N/A"
            t_exp_str = "OOM/Slow"
        else:
            speedup = f"{time_explicit / time_implicit:.1f}x"
            t_exp_str = f"{time_explicit:.6f}" # More precision
            
        print(f"{N:<10} | {t_exp_str:<15} | {time_implicit:.6f}{'':<9} | {speedup:<10} | {mem_mb:.1f}")
            
        print(f"{N:<10} | {t_exp_str:<15} | {time_implicit:.4f}{'':<11} | {speedup:<10} | {mem_mb:.1f}")

if __name__ == "__main__":
    benchmark_matrix_ops()

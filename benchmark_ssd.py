import numpy as np
import time
import tracemalloc
from ssd_optimized import SSD
from ssd_regular import RegularSSD

def generate_signal(N, Fs=100):
    t = np.arange(0, N/Fs, 1/Fs)
    # A mix of trend and oscillations
    s = 0.5 * t + np.sin(2*np.pi*5*t) + 0.5 * np.sin(2*np.pi*20*t)
    return s

import subprocess
import os
import re

def run_cpp_benchmark():
    print("Running C++ Benchmark...")
    bat_file = os.path.join("ssd_cpp", "build_and_run.bat")
    if not os.path.exists(bat_file):
        print(f"Error: {bat_file} not found.")
        return {}
    
    try:
        # Run the batch file
        # We need to set cwd to ssd_cpp because the bat file expects to be run from there (or uses relative paths)
        # Actually, build_and_run.bat uses relative paths like "bin/benchmark_ssd.exe".
        # So we MUST run it from ssd_cpp directory.
        
        # Run the batch file using cmd /c
        # We are in ssd_cpp directory, so use basename
        bat_name = os.path.basename(bat_file)
        result = subprocess.run(["cmd", "/c", bat_name], cwd="ssd_cpp", capture_output=True, text=True)
        output = result.stdout
        stderr = result.stderr
        print("DEBUG: C++ Output:")
        print(output)
        print("DEBUG: C++ Stderr:")
        print(stderr)
        print("DEBUG: End C++ Output")
        
        # Parse output
        # Format: N | Method | Time | Components
        results = {}
        for line in output.splitlines():
            parts = line.split('|')
            if len(parts) >= 3 and parts[0].strip().isdigit():
                N = int(parts[0].strip())
                time_s = float(parts[2].strip())
                results[N] = time_s
        return results
    except Exception as e:
        print(f"Error running C++ benchmark: {e}")
        return {}

def benchmark():
    lengths = [50000] 
    print(f"{'Length (N)':<15} | {'Method':<15} | {'Time (s)':<15} | {'Peak Memory (MB)':<20}")
    print("-" * 75)
    
    cpp_results = run_cpp_benchmark()
    
    for N in lengths:
        signal = generate_signal(N)
        
        # Benchmark Optimized SSD
        ssd_opt = SSD(Fs=100)
        tracemalloc.start()
        start_time = time.time()
        try:
            ssd_opt.fit(signal)
            end_time = time.time()
            current, peak = tracemalloc.get_traced_memory()
            peak_mb = peak / (1024 * 1024)
            print(f"{N:<15} | {'Optimized (Py)':<15} | {end_time - start_time:<15.4f} | {peak_mb:<20.2f}")
        except Exception as e:
            print(f"{N:<15} | {'Optimized (Py)':<15} | {'Error':<15} | {str(e)}")
        finally:
            tracemalloc.stop()

        # Benchmark C++ SSD
        if N in cpp_results:
            print(f"{N:<15} | {'Optimized (C++)':<15} | {cpp_results[N]:<15.4f} | {'N/A':<20}")
        else:
            print(f"{N:<15} | {'Optimized (C++)':<15} | {'N/A':<15} | {'N/A':<20}")

        # Benchmark Regular SSD (Skip for large N)
        if N <= 3000:
            ssd_reg = RegularSSD(Fs=100)
            tracemalloc.start()
            start_time = time.time()
            try:
                ssd_reg.fit(signal)
                end_time = time.time()
                current, peak = tracemalloc.get_traced_memory()
                peak_mb = peak / (1024 * 1024)
                print(f"{N:<15} | {'Regular (Py)':<15} | {end_time - start_time:<15.4f} | {peak_mb:<20.2f}")
            except MemoryError:
                 print(f"{N:<15} | {'Regular (Py)':<15} | {'OOM':<15} | {'N/A'}")
            except Exception as e:
                print(f"{N:<15} | {'Regular (Py)':<15} | {'Error':<15} | {str(e)}")
            finally:
                tracemalloc.stop()
        
        print("-" * 75)

if __name__ == "__main__":
    benchmark()

# Matrix Operations: Explicit vs Implicit Quantification

This document explicitly quantifies the performance difference between **Explicit Hankel Matrix Construction** and **Implicit FFT-based Convolution** for matrix-vector multiplication, which is the core bottleneck of the SSD algorithm.

## 1. Methodology
We benchmarked the operation $y = Xv$ where:
*   **Explicit Method**: Constructs the full Hankel matrix $X$ ($L \times K$) in memory and computes the dot product $Xv$.
*   **Implicit Method**: Computes the convolution of the signal and $v$ using FFTs ($O(N \log N)$), without ever constructing $X$.

## 2. Benchmark Results

| Signal Length (N) | Explicit Time (s) | Implicit Time (s) | Speedup Factor | Memory (Explicit) |
| :--- | :--- | :--- | :--- | :--- |
| **1,000** | 0.000655 | 0.000071 | **9.3x** | 1.9 MB |
| **2,000** | 0.002607 | 0.000107 | **24.4x** | 7.6 MB |
| **5,000** | 0.018684 | 0.000188 | **99.1x** | 47.7 MB |
| **10,000** | 0.062783 | 0.000334 | **188.2x** | 190.8 MB |
| **20,000** | 0.213571 | 0.000582 | **367.1x** | 763.0 MB |

## 3. Analysis

### Speed
The **Implicit FFT-based method** is orders of magnitude faster.
*   At **N=10,000**, it is **188x faster**.
*   At **N=20,000**, it is **367x faster**.
*   The Explicit method scales quadratically $O(N^2)$ (or worse depending on memory bandwidth), while the Implicit method scales log-linearly $O(N \log N)$.

### Memory
The **Explicit method** is memory prohibitive.
*   For **N=20,000**, the matrix alone requires **763 MB** of RAM.
*   For **N=40,000** (our realtime target), the matrix would require **~3 GB**, likely causing cache thrashing or OOM on standard systems.
*   The **Implicit method** requires negligible memory (just a few vectors of size $N$), fitting entirely in CPU cache, which further accelerates processing.

## Conclusion
Replacing explicit matrix construction with implicit FFT-based convolution is the **single most critical optimization**. It transforms the problem from one that is memory-bound and computationally expensive ($O(N^2)$) to one that is CPU-efficient and scalable ($O(N \log N)$), enabling realtime performance for large windows.

# FastSSD: Accelerating Singular Spectrum Decomposition via Implicit FFT Convolution and Randomized SVD

## Andreas Binder
* **Degree**: Bachelor of Science in Data Science and Artificial Intelligence
* **Institution**: Department of Advanced Computing Sciences, Maastricht University
* **Supervisors**: Prof. R. L. M. Peeters & Dr. J. M. H. Karel
* **Date**: June 2026

---

# Singular Spectrum Decomposition (SSD) & Computational Bottlenecks

### The Essence of SSD
* **Data-driven decomposition**: Projects a 1D non-stationary signal into physically oscillatory components (IMFs).
* **Matrix Embedding**: Embeds the signal $\mathbf{v}$ of length $N$ into an $(N - L + 1) \times L$ trajectory matrix $\mathbf{T}$.
* **SVD Loop**: Iteratively decomposes $\mathbf{T}$, groups singular vectors by frequency, and reconstructs via diagonal averaging.

### The Explicit Bottleneck
* **Memory Complexity**: $\mathcal{O}(N \cdot L)$ explicitly stored elements $\rightarrow$ quadratic growth $\mathcal{O}(N^2)$ for $L \propto N$.
* **Time Complexity**: Full SVD computation scales cubically $\mathcal{O}(N^3)$.
* **Failure Point**: Standard SSD triggers memory exhaustion and crashes on signals with $N > 5{,}000$ samples.

---

# The Proposed FastSSD Framework

```
  ┌─────────────────────────────────────────────────────────┐
  │                   FastSSD Core Pillars                  │
  └────────────────────────────┬────────────────────────────┘
                               │
            ┌──────────────────┴──────────────────┐
            ▼                                     ▼
 ┌──────────────────────┐              ┌──────────────────────┐
 │1. Implicit Operator  │              │2. Iterative Solvers  │
 ├──────────────────────┤              ├──────────────────────┤
 │ Hankel structure map │              │ Matrix-free SVD      │
 │ 1D FFT Convolutions  │              │ Capped rank (K = 60) │
 ├──────────────────────┤              ├──────────────────────┤
 │ Memory: O(N)         │              │ Time: O(N log N)     │
 └──────────────────────┘              └──────────────────────┘
```

### Key Technical Contributions
* **Decouples storage and solver**: We never store the trajectory matrix in memory.
* **Reduces memory footprint**: Scalability shifts from quadratic to strictly linear.
* **Accelerates computation**: Bypasses full-dimensional SVD bottlenecks via matrix-free iterative solvers.

---

# Implicit Trajectory Operators via 1D FFT

### Mathematical Equivalence
* Multiplying a Hankel matrix $\mathbf{T}$ by a vector $\mathbf{x}$ is equivalent to a sliding cross-correlation.
* We compute this product implicitly in the frequency domain using the Fast Fourier Transform:
  $$\mathbf{M}\mathbf{x} = \text{slice}\Big(\mathcal{F}^{-1}\big(\mathcal{F}(\mathbf{v}_{padded}) \cdot \mathcal{F}(\mathbf{x}_{rev})\big)\Big)$$
* For the transpose product $\mathbf{M}^T\mathbf{y}$, we use the complex conjugate of the signal's FFT:
  $$\mathbf{M}^T\mathbf{y} = \text{slice}\Big(\mathcal{F}^{-1}\big(\mathcal{F}(\mathbf{v}_{padded})^* \cdot \mathcal{F}(\mathbf{y})\big)\Big)$$

### Implementation Details
* **Zero-Padding**: Signals are padded to $N + L - 1$ to prevent circular wrap-around artifacts.
* **Exact Precision**: Achieves machine-level precision equivalence ($\approx 10^{-12}$) compared to explicit multiplication.

---

# Matrix-Free SVD Solver Architecture

### Why Iterative Solvers?
* We **never** explicitly build the large trajectory matrix $\mathbf{T}$.
* Iterative solvers only require access to $\mathbf{T}$ via matrix-vector products:
  * Forward multiplication: $\mathbf{M}\mathbf{x}$
  * Transpose multiplication: $\mathbf{M}^T\mathbf{y}$
* By plugging our implicit FFT operators into these solvers, we enable low-memory SVD computation.

### Decoupled Design
* The implicit FFT convolution is the **core innovation** (engine).
* The SVD solver is **pluggable**: we can swap in different iterative methods depending on the application constraints (e.g., ARPACK, rSVD, Jacobi-Davidson).

---

# Solver Comparison: ARPACK vs. Randomized SVD

### Bounded-Rank Randomized SVD (rSVD)
* **Advantages**:
  * **Predictable Runtime**: Fixed computational cost per iteration, independent of singular value distribution.
  * **Full Determinism**: Integrating a fixed random seed guarantees 100% reproducible output.
* **Limitations**:
  * **Approximated Spectrum**: Provides an approximation of the top singular vectors (accuracy bound $\approx 10^{-12}$).
  * **Oversampling Dependency**: Requires tuning the oversampling parameter ($p$) to ensure low-energy features are not missed.

### ARPACK (SciPy's Iterative Lanczos Solver)
* **Advantages**:
  * **Exact Eigenvalues**: Converges to the exact leading singular values up to machine precision.
  * **No Random Projection**: No probabilistic error bounds or oversampling parameters to tune.
* **Limitations**:
  * **Gap-Dependency (Stalling)**: Convergence stalls when singular values are closely clustered (common in low-SNR/high-noise regimes).
  * **Runtime Inconsistency**: Exhibits non-deterministic runtimes and floating-point drift across hardware architectures.

---

# Noise Divergence & Bounded-Rank Regularization

### The Divergence Phenomenon
* Below $15\text{ dB}$ SNR, FastSSD and standard SSD outputs begin to diverge mathematically.
* However, FastSSD achieves **higher correlation with the clean ground-truth signal** than standard SSD.

### The Regularization Mechanism
* **Standard SSD**: Calculates its stopping threshold on the full singular spectrum, incorporating high-frequency noise.
* **FastSSD**: Rank limit $K=60$ acts as a hard filter (or regularization boundary). It cuts off the noise floor.
* **Result**: Rank truncation provides implicit denoising under low SNR conditions.

---

# Experimental Verification: Computational Scalability

### Empirical Benchmark Findings
* **Memory Scaling**:
  * Standard SSD: Quadratic curve $\mathcal{O}(N^2)$, crashing due to memory exhaustion at $5{,}000$ samples.
  * FastSSD: Flat, strictly linear curve $\mathcal{O}(N)$, consuming $< 40\text{ MB}$ at $20{,}000$ samples.
* **Time Scaling**:
  * Standard SSD: Cubic execution time $\mathcal{O}(N^3)$, scaling poorly beyond $3{,}000$ samples.
  * FastSSD: Near-linear $\mathcal{O}(N \log N)$, running $20{,}000$ samples in seconds.

### The Scaling Boundary
* The implicit FFT operator breaks the memory barrier, extending the practical limits of SSD by orders of magnitude.

---

# Conclusion & Core Contributions

### Key Research Question Answers
* **RQ1 (Memory)**: Hankel structures map exactly to 1D FFT convolutions, reducing memory from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$.
* **RQ2 (Deterministic Speed)**: Fixed-seed rSVD achieves $\mathcal{O}(N \log N)$ time without stochastic drift.
* **RQ3 (Noise)**: Enforcing a rank-limit acts as a bounded-rank regularizer, outperforming standard SSD in noise.
* **RQ4 (Autonomy)**: Dominant spectral heuristics automate embedding dimension $L$ parameter-free.

### Societal & Future Work
* **Edge Deployment**: Enables real-time analysis on low-power biomedical wearables and industrial sensors.
* **Future Work**: Parallel GPU acceleration and adaptive rank-limit estimation.

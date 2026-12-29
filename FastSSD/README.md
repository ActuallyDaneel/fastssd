# FastSSD

**FastSSD: Accelerating Singular Spectrum Decomposition via Implicit FFT Convolution and Randomized SVD**

FastSSD is a computationally optimized implementation of Singular Spectrum Decomposition (SSD) that reduces runtime from O(N³) to O(N log N) and memory from O(N²) to O(N), enabling decomposition of signals with hundreds of thousands of samples.

## Requirements

- Python 3.10+
- NumPy
- SciPy

```bash
pip install numpy scipy
```

For optional streaming / GPU batch acceleration (`FastSSD/streaming.py`), PyTorch is also supported (`pip install torch`). Core `FastSSD/fastssd.py` remains pure NumPy and SciPy with no PyTorch dependency.

## Quick Start

```python
import numpy as np
from FastSSD import SSD  # or: from fastssd import SSD

# Create a test signal
Fs = 100  # Sampling rate (Hz)
t = np.arange(0, 10, 1 / Fs)
signal = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 20 * t)

# Decompose (uses boundary_mode='hankel' by default)
ssd = SSD(Fs=Fs)
components = ssd.fit(signal)

print(f"Extracted {len(components)} components")
```

## API Reference

### `SSD(Fs, threshold=0.01, max_components=1000, window_length='auto', svd_rank_limit=60, svd_solver='rsvd', boundary_mode='hankel', verbose=False)`

#### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `Fs` | `int` / `float` | *required* | Sampling frequency in Hz. |
| `threshold` | `float` | `0.01` | Residual energy ratio at which extraction stops. Lower values extract more components. |
| `max_components` | `int` | `1000` | Maximum number of components to extract. |
| `window_length` | `int` / `'auto'` | `'auto'` | Embedding dimension L. When `'auto'`, it is estimated from the signal's dominant frequency as L = 3 × (Fs / f_max). |
| `svd_rank_limit` | `int` | `60` | Maximum number of singular values computed per iteration. Controls the trade-off between speed and approximation accuracy. |
| `svd_solver` | `str` | `'rsvd'` | SVD solver to use. Options: `'rsvd'` (randomized SVD, default) or `'arpack'` (deterministic iterative solver). |
| `boundary_mode` | `str` | `'hankel'` | Trajectory matrix boundary handling. Options: `'hankel'` (default), `'reflect'`, or `'circular'`. |
| `verbose` | `bool` | `False` | Print diagnostic information (auto-selected window length, ARPACK fallback warnings). |

#### Methods

##### `.fit(signal) → np.ndarray`

Decomposes the input signal into oscillatory/trend components.

- **Input**: 1-D array-like of length N.
- **Returns**: 2-D NumPy array of shape `(n_components, N)`, where each row is an extracted component ordered by extraction sequence (dominant frequency first).

## Boundary Modes

FastSSD supports three trajectory operators for oscillatory decomposition:

| Mode | Operator | Speed (`N=50,000` vs original) | Best For |
|---|---|---|---|
| `'hankel'` *(default)* | Non-circular Hankel matrix `H_ij = v[i+j]` with exact analytic anti-diagonal averaging | **1.76× faster** (2.48s vs 4.38s) | General-purpose and non-periodic signals — avoids both circular wrap-around ringing and reflection slope cusps. |
| `'reflect'` | Even-symmetric mirror `[v, v[::-1]]` before circular FFT (right half discarded) | 0.92× (4.74s vs 4.38s, due to 2× FFT length) | Smoothing endpoint value discontinuities on non-stationary chirps. |
| `'circular'` | Original circular shift matrix `M_ij = v[(i-j) % N]` | **1.97× faster** (2.22s vs 4.38s) | Strictly periodic signals and legacy thesis parity (`max |diff| < 1e-13` vs `ssd_optimized.py`). |

Measured non-periodic jump-boundary edge RMSE (`v[0] != v[-1]`): `'hankel'` = **0.0084** (2 components), `'reflect'` = 0.2723 (4 components), `'circular'` = 0.4416 (6 components).

## Examples

### Basic Decomposition

```python
import numpy as np
from FastSSD import SSD

Fs = 100
t = np.arange(0, 10, 1 / Fs)
signal = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)

ssd = SSD(Fs=Fs)
components = ssd.fit(signal)

# Verify reconstruction
reconstructed = np.sum(components, axis=0)
original_centered = signal - np.mean(signal)
error = np.sum((reconstructed - original_centered) ** 2)
print(f"Reconstruction error: {error:.2e}")
```

### Legacy Thesis Parity (`boundary_mode='circular'`)

```python
ssd = SSD(Fs=100, boundary_mode='circular')
components = ssd.fit(signal)
```

### Manual Window Length & ARPACK Solver

```python
# Fixed embedding dimension with deterministic ARPACK solver
ssd = SSD(Fs=1000, window_length=200, svd_solver='arpack', boundary_mode='hankel')
components = ssd.fit(signal)
```

### Large-Scale Signal

```python
# FastSSD scales to hundreds of thousands of samples
Fs = 12000
t = np.arange(0, 30, 1 / Fs)  # 360,000 samples
signal = np.sin(2 * np.pi * 100 * t) + 0.3 * np.random.randn(len(t))

ssd = SSD(Fs=Fs, window_length=100, max_components=5)
components = ssd.fit(signal)
```

## Streaming & GPU Acceleration (`streaming.py`)

For real-time, zero-lookahead sliding-window decomposition and batched GPU execution, `FastSSD/streaming.py` provides `SlidingWindowSSD` (optional dependency: `pip install torch`):

- Strictly causal sliding windows `x[t-W+1 : t+1]` (`max |full - trunc| <= 1e-13` in float64).
- Mode-permutation invariant projection into fixed physical frequency bands (`B_low`, `B_mid`, `B_high`, `B_res`) via `BandSpec` / `BandSpec.from_hz`.
- Causal mirror-padded Hilbert instantaneous amplitude, phase, and frequency features at the live edge (`hilbert_edge`).
- Batched PyTorch execution on CUDA GPUs or CPU (~3,259 windows/s for `W=128, L=32`, `boundary_mode='hankel'`, fp32 on RTX 4080 SUPER).

```python
import numpy as np
from FastSSD.streaming import BandSpec, SlidingWindowSSD, extract_series_features

Fs = 100.0
bands = BandSpec.from_hz(fs=Fs, low_max_hz=4.0, mid_max_hz=16.0)
ssd = SlidingWindowSSD(window=128, embed_len=32, boundary_mode="hankel", bands=bands)

series = np.sin(2 * np.pi * 10.0 * np.arange(1000) / Fs)
features = extract_series_features(series, ssd, batch_size=512)  # shape: (1000, 29)
```

## How It Works

FastSSD replaces the main computational bottlenecks in standard SSD:

1. **Implicit Real-FFT Operators**: Instead of constructing the N×L trajectory matrix explicitly, FastSSD computes matrix-vector products via block-wise real-FFT (`rfft`/`irfft`) convolution with `scipy.fft.next_fast_len` padding. This reduces memory from O(N²) to O(N) and cuts FFT work roughly in half compared to complex FFTs.

2. **Randomized SVD**: Instead of computing the full SVD, FastSSD uses a randomized low-rank approximation that targets only the top-K singular components. This reduces per-iteration cost from O(N³) to O(KN log N).

3. **Vectorized Single-IFFT Reconstruction**: Instead of running a separate inverse FFT/convolution per selected singular triplet, FastSSD accumulates frequency-domain products across selected triplets in bounded-memory blocks and performs a single inverse FFT per iteration, using exact closed-form weights for Hankel anti-diagonal averaging.

A fixed random seed (`RandomState(42)`) ensures full reproducibility despite the randomized computation.

## Tests & Benchmarks

Run the verification suite (requires NumPy, SciPy; runs PyTorch streaming tests when installed):

```bash
python FastSSD/tests/test_fastssd.py
```

## Citation

If you use FastSSD in your research, please cite:

```
A. Binder, "FastSSD: Accelerating Singular Spectrum Decomposition via Implicit FFT
Convolution and Randomized SVD," B.Sc. thesis, Dept. Advanced Computing Sciences,
Maastricht University, 2025.
```

## License

This code was developed as part of a bachelor thesis at Maastricht University.

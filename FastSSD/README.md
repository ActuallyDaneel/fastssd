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

## Quick Start

```python
import numpy as np
from fastssd import SSD

# Create a test signal
Fs = 100  # Sampling rate (Hz)
t = np.arange(0, 10, 1/Fs)
signal = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 20 * t)

# Decompose
ssd = SSD(Fs=Fs)
components = ssd.fit(signal)

print(f"Extracted {len(components)} components")
```

## API Reference

### `SSD(Fs, threshold=0.01, max_components=1000, window_length='auto', svd_rank_limit=60, svd_solver='rsvd')`

#### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `Fs` | `int` / `float` | *required* | Sampling frequency in Hz. |
| `threshold` | `float` | `0.01` | Residual energy ratio at which extraction stops. Lower values extract more components. |
| `max_components` | `int` | `1000` | Maximum number of components to extract. |
| `window_length` | `int` / `'auto'` | `'auto'` | Embedding dimension L. When `'auto'`, it is estimated from the signal's dominant frequency as L = 3 × (Fs / f_max). |
| `svd_rank_limit` | `int` | `60` | Maximum number of singular values computed per iteration. Controls the trade-off between speed and approximation accuracy. |
| `svd_solver` | `str` | `'rsvd'` | SVD solver to use. Options: `'rsvd'` (randomized SVD, default) or `'arpack'` (deterministic iterative solver). |

#### Methods

##### `.fit(signal) → np.ndarray`

Decomposes the input signal into oscillatory components.

- **Input**: 1-D array-like of length N.
- **Returns**: 2-D NumPy array of shape `(n_components, N)`, where each row is an extracted component ordered by extraction sequence (dominant frequency first).

## Examples

### Basic Decomposition

```python
import numpy as np
from fastssd import SSD

Fs = 100
t = np.arange(0, 10, 1/Fs)
signal = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)

ssd = SSD(Fs=Fs)
components = ssd.fit(signal)

# Verify reconstruction
reconstructed = np.sum(components, axis=0)
original_centered = signal - np.mean(signal)
error = np.sum((reconstructed - original_centered)**2)
print(f"Reconstruction error: {error:.2e}")
```

### Manual Window Length

```python
# Use a fixed embedding dimension instead of auto-detection
ssd = SSD(Fs=1000, window_length=200)
components = ssd.fit(signal)
```

### Using ARPACK Solver

```python
# Deterministic solver (no random seed dependency)
ssd = SSD(Fs=100, svd_solver='arpack')
components = ssd.fit(signal)
```

### Large-Scale Signal

```python
# FastSSD scales to hundreds of thousands of samples
Fs = 12000
t = np.arange(0, 30, 1/Fs)  # 360,000 samples
signal = np.sin(2 * np.pi * 100 * t) + 0.3 * np.random.randn(len(t))

ssd = SSD(Fs=Fs, window_length=100, max_components=5)
components = ssd.fit(signal)
```

## How It Works

FastSSD replaces two computational bottlenecks in standard SSD:

1. **Implicit FFT Operators**: Instead of constructing the N×L trajectory matrix explicitly, FastSSD computes matrix-vector products via FFT convolution. This reduces memory from O(N²) to O(N).

2. **Randomized SVD**: Instead of computing the full SVD, FastSSD uses a randomized low-rank approximation that targets only the top-K singular components. This reduces per-iteration cost from O(N³) to O(KN log N).

A fixed random seed (`RandomState(42)`) ensures full reproducibility despite the randomized computation.

## Citation

If you use FastSSD in your research, please cite:

```
A. Binder, "FastSSD: Accelerating Singular Spectrum Decomposition via Implicit FFT
Convolution and Randomized SVD," B.Sc. thesis, Dept. Advanced Computing Sciences,
Maastricht University, 2025.
```

## License

This code was developed as part of a bachelor thesis at Maastricht University.

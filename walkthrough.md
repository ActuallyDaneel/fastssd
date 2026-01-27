# Walkthrough - Automated Parameter Selection for SSD

I have implemented the "Modernized SSD" features to make the algorithm parameter-free.

## Changes Implemented

### 1. Automated Window Length ($L$)
- **Goal**: Automatically determine the window length based on the signal's dominant frequency.
- **Implementation**: Added `_estimate_window_length` method.
    - Performs a fast FFT on the raw signal.
    - Identifies the dominant frequency $f_{max}$.
    - Sets $L = 3 \cdot (Fs / f_{max})$ (capturing 3 periods).
- **Result**: The user can now pass `window_length='auto'` (default) instead of manually tuning it.

### 2. Automated Component Selection ($K$)
- **Goal**: Automatically determine the number of SVD components to retain, avoiding noise.
- **Implementation**: Modified the SVD step in `fit`.
    - Calculates the cumulative energy of singular values.
    - Truncates the SVD rank when cumulative energy exceeds **95%**.
    - This effectively implements the "Scree Plot Method" dynamically.

## Verification Results

I ran a test script `test_ssd_automation.py` with a synthetic signal:
- **Signal**: 5Hz (dominant) + 20Hz sinusoid at Fs=100Hz.
- **Expected Window Length**: Period of 5Hz is 0.2s. 3 periods = 0.6s. $0.6 \times 100 = 60$ samples.

### Output
```
Testing SSD Automation...
Auto-selected Window Length L=60
Decomposed into 2 components
Reconstruction Error: 0.0000
SUCCESS: Reconstruction is accurate.
SUCCESS: Reasonable number of components (2).
```

The system correctly estimated $L=60$ and extracted the 2 expected components with near-zero error.

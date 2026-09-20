import numpy as np
import pytest
from scipy.linalg import svd, hankel
from ssd_optimized import SSD

# --- Helpers for Explicit Matrix Generation ---

def make_explicit_hankel(v, l):
    """
    Construct explicit Hankel matrix where H_ij = v[i+j].
    H is of size L_row x l, where L_row = N - l + 1
    """
    N = len(v)
    L_row = N - l + 1
    c = v[:L_row]
    r = v[L_row - 1:]
    return hankel(c, r)

def make_explicit_circular(v, l):
    """
    Construct explicitly the matrix M used for circular structures.
    M_ij = v[(i - j) % N]
    N x l matrix.
    """
    N = len(v)
    M = np.zeros((N, l))
    for j in range(l):
        # np.roll shifts by j positively, which means value m moves to m+j
        # New value at i comes from i-j.
        M[:, j] = np.roll(v, j)
    return M

# --- Fixtures ---

@pytest.fixture
def sample_signal():
    np.random.seed(42)
    Fs = 100
    t = np.arange(0, 5, 1/Fs)
    # 5 Hz sine + 20 Hz sine + noise
    s = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.1 * np.random.randn(len(t))
    return s

@pytest.fixture
def ssd_instance():
    return SSD(Fs=100)

# --- Matrix Operations Tests ---

def test_matvec_hankel_fft(ssd_instance):
    np.random.seed(0)
    N = 100
    l = 30
    v = np.random.randn(N)
    H_explicit = make_explicit_hankel(v, l)
    
    k = 5
    X = np.random.randn(l, k)
    
    # Explicit matvec
    Y_explicit = H_explicit @ X
    
    # Implicit matvec
    Y_implicit = ssd_instance._matvec_hankel_fft(v, X)
    
    np.testing.assert_allclose(Y_implicit, Y_explicit, atol=1e-10)

def test_rmatvec_hankel_fft(ssd_instance):
    np.random.seed(1)
    N = 100
    l = 30
    L_row = N - l + 1
    v = np.random.randn(N)
    H_explicit = make_explicit_hankel(v, l)
    
    k = 5
    Y = np.random.randn(L_row, k)
    
    # Explicit rmatvec
    Z_explicit = H_explicit.T @ Y
    
    # Implicit rmatvec
    Z_implicit = ssd_instance._rmatvec_hankel_fft(v, Y)
    
    np.testing.assert_allclose(Z_implicit, Z_explicit, atol=1e-10)


def test_matvec_m_fft(ssd_instance):
    np.random.seed(2)
    N = 100
    l = 30
    v = np.random.randn(N)
    M_explicit = make_explicit_circular(v, l)
    
    k = 5
    X = np.random.randn(l, k)
    v_fft = np.fft.fft(v)
    
    # Explicit matvec
    Y_explicit = M_explicit @ X
    
    # Implicit matvec
    Y_implicit = ssd_instance._matvec_m_fft(v_fft, X, N)
    
    np.testing.assert_allclose(Y_implicit, Y_explicit, atol=1e-10)

def test_rmatvec_m_fft(ssd_instance):
    np.random.seed(3)
    N = 100
    l = 30
    v = np.random.randn(N)
    M_explicit = make_explicit_circular(v, l)
    
    k = 5
    Y = np.random.randn(N, k)
    v_fft = np.fft.fft(v)
    
    # Explicit rmatvec
    Z_explicit = M_explicit.T @ Y
    
    # Implicit rmatvec
    Z_implicit = ssd_instance._rmatvec_m_fft(v_fft, Y, l)
    
    np.testing.assert_allclose(Z_implicit, Z_explicit, atol=1e-10)

# --- SVD Tests ---

def test_randomized_svd_generic(ssd_instance):
    np.random.seed(4)
    # Target matrix
    l_row = 100
    l_col = 30
    k_target = 10
    
    # Build a specific low-rank matrix to properly test RSVD
    M_full = np.random.randn(l_row, l_col)
    U_full, S_full, Vt_full = svd(M_full, full_matrices=False)
    
    # Heavily decay singular values past k_target to ensure it picks up the top accurately
    S_decay = np.copy(S_full)
    S_decay[k_target:] *= 1e-5
    
    M_lr = U_full @ np.diag(S_decay) @ Vt_full
    
    def matvec_lr(X):
        return M_lr @ X
    
    def rmatvec_lr(Y):
        return M_lr.T @ Y
        
    U_lr, S_lr, Vt_lr = ssd_instance._randomized_svd_generic(matvec_lr, rmatvec_lr, k_target, l_col=l_col, n_iter=10)
    
    # Top k_target singular values should match the modified S_decay
    np.testing.assert_allclose(S_lr[:k_target], S_decay[:k_target], atol=1e-6)
    
    # Reconstructed matrix from rank k_target RSVD should closely approximate M_lr
    recon = U_lr @ np.diag(S_lr) @ Vt_lr
    np.testing.assert_allclose(recon, M_lr, atol=1e-4)


# --- Reconstruction Tests ---

def test_reconstruct_component_hankel(ssd_instance):
    np.random.seed(5)
    L_row = 50
    L_col = 20
    k = 2
    U = np.random.randn(L_row, k)
    Vt = np.random.randn(k, L_col)
    S = np.array([10.0, 5.0])
    
    # Explicit matrix A
    A = np.zeros((L_row, L_col))
    for i in range(k):
        A += S[i] * np.outer(U[:, i], Vt[i, :])
        
    # Standard diagonal averaging of Hankel (anti-diagonals i+j = c)
    N = L_row + L_col - 1
    expected_recon = np.zeros(N)
    for c in range(N):
        diag_vals = []
        for i in range(L_row):
            j = c - i
            if 0 <= j < L_col:
                diag_vals.append(A[i, j])
        expected_recon[c] = np.mean(diag_vals)
        
    actual_recon = ssd_instance._reconstruct_component_hankel(U, S, Vt, L_row, L_col)
    
    np.testing.assert_allclose(actual_recon, expected_recon)

def test_reconstruct_component_circular(ssd_instance):
    np.random.seed(6)
    N = 100
    l = 30
    k = 2
    U = np.random.randn(N, k)
    Vt = np.random.randn(k, l)
    S = np.array([10.0, 5.0])
    
    A = np.zeros((N, l))
    for i in range(k):
        A += S[i] * np.outer(U[:, i], Vt[i, :])
        
    # Circular diagonal averaging
    expected_recon = np.zeros(N)
    for t in range(N):
        diag_vals = []
        for j in range(l):
            i = (j + t) % N
            diag_vals.append(A[i, j])
        expected_recon[t] = np.mean(diag_vals)
        
    actual_recon = ssd_instance._reconstruct_component_circular(U, S, Vt, [0, 1], N, l)
    
    np.testing.assert_allclose(actual_recon, expected_recon)


# --- Signal Processing Tool Tests ---

def test_compute_psd(ssd_instance, sample_signal):
    freqs, psd = ssd_instance._compute_psd(sample_signal)
    assert len(freqs) == len(psd)
    assert len(freqs) > 1
    assert freqs[0] == 0.0
    assert freqs[-1] <= ssd_instance.Fs / 2 + 1e-5

def test_estimate_window_length(ssd_instance):
    Fs = 100
    t = np.arange(0, 10, 1/Fs)
    # pure sine at 10Hz
    s = np.sin(2 * np.pi * 10 * t)
    
    L_est = ssd_instance._estimate_window_length(s)
    
    # 10 Hz Dominant, default formula fits within bounds. 
    # alpha=3.0 -> 3 * 100 / 10 = 30
    assert L_est == 30

def test_gauss_fit(ssd_instance):
    freqs = np.linspace(0, 50, 500)
    # Artificial peak at index 100
    # Create simple drop off 
    psd = np.zeros_like(freqs)
    psd[100] = 1.0 # peak
    psd[101] = 0.8
    psd[102] = (2/3) # this is the right edge of 2/3 peak
    psd[103:] = 0.1
    
    # Let's set it safely.
    psd[102] = 0.6
    
    dom_idx = 100
    width = ssd_instance._gauss_fit(freqs, psd, dom_idx)
    
    # Drop below 2/3 happens at idx=102. width is freqs[102]-freqs[100] * 2.5
    expected_width = (freqs[102] - freqs[100]) * 2.5
    assert np.isclose(width, expected_width, atol=1e-5)


# --- E2E `fit()` Validation ---

def test_fit_simple_signal():
    np.random.seed(7)
    Fs = 100
    t = np.arange(0, 5, 1/Fs)
    s1 = np.sin(2 * np.pi * 5 * t)
    s2 = 2 * np.sin(2 * np.pi * 15 * t)
    s = s1 + s2
    
    ssd = SSD(Fs=Fs, threshold=1e-3, svd_rank_limit=20)
    comps = ssd.fit(s)
    
    assert len(comps) >= 2
    recon = np.sum(comps, axis=0)
    var = s - np.mean(s)
    # Reconstruction should be reasonably close for pure cleanly separated sines
    assert np.allclose(recon, var, atol=0.1)
    
def test_fit_trend():
    np.random.seed(8)
    Fs = 100
    t = np.arange(0, 10, 1/Fs)
    # Huge slow trend
    trend = 5 * t
    # Tiny oscillation
    osc = 0.5 * np.sin(2 * np.pi * 10 * t)
    s = trend + osc
    
    ssd = SSD(Fs=Fs, threshold=1e-2)
    comps = ssd.fit(s)
    
    assert len(comps) >= 1
    
    recon = np.sum(comps, axis=0)
    var = s - np.mean(s)
    
    # Very generous bound due to polynomial/large bounds
    assert np.allclose(recon, var, atol=2.0)

def test_edge_cases():
    ssd = SSD(Fs=100, max_components=2)
    
    # 1. Constant signal
    s_const = np.ones(100)
    comps = ssd.fit(s_const)
    assert len(comps) == 0 # Residual energy == 0 out of the gate
    
    # 2. Too short signal
    # welch handles small signals by using smaller nperseg.
    s_short = np.random.randn(10)
    try:
        comps_short = ssd.fit(s_short)
        assert True
    except Exception as e:
        pytest.fail(f"fit() failed on short signal: {e}")

if __name__ == '__main__':
    pytest.main(["-v", __file__])

import numpy as np
from scipy.signal import welch, fftconvolve
from scipy.optimize import curve_fit
from scipy.linalg import svd, qr
from scipy.sparse.linalg import svds, LinearOperator
import time

class SSD:
    def __init__(self, Fs, threshold=0.01, max_components=1000, window_length='auto', svd_rank_limit=60, svd_solver='rsvd'):
        self.Fs = Fs
        self.threshold = threshold
        self.max_components = max_components
        self.window_length = window_length
        self.svd_rank_limit = svd_rank_limit
        self.svd_solver = svd_solver
        self.components = []

    def fit(self, signal):
        """
        Decompose the signal into components.
        """
        signal = np.array(signal)
        N = len(signal)
        v = signal - np.mean(signal)
        if np.sum(v**2) < 1e-12:
            return np.array([])
            
        self.components = []
        
        residual = v.copy()
        residual_energy_ratio = 1.0
        
        # 1. Automating Window Length (L)
        # "Spectral Estimation Initialization"
        if self.window_length == 'auto':
            # Run a quick FFT on the raw signal to find dominant frequency
            L_est = self._estimate_window_length(v)
            print(f"Auto-selected Window Length L={L_est}")
        else:
            L_est = self.window_length

        k = 0
        while residual_energy_ratio > self.threshold and k < self.max_components:
            k += 1
            v_iter = residual.copy()
            v_iter = v_iter - np.mean(v_iter)
            
            # Power Spectral Density
            freqs, psd = self._compute_psd(v_iter)
            dom_freq_idx = np.argmax(psd)
            dom_freq = freqs[dom_freq_idx]
            
            # DEBUG
            # print(f"Iteration {k}: Dom Freq={dom_freq:.2f} Hz, Residual Energy Ratio={residual_energy_ratio:.4f}")
            
            # Trend detection (first iteration)
            if k == 1 and (dom_freq / self.Fs < 1e-5):
                # print("DEBUG: Trend detection branch")
                l = N // 3
                
                # Hankel Matrix for Trend
                L_row = N - l + 1
                L_col = l
                
                # Define matrix-vector products for Hankel
                def matvec_hankel(X):
                    return self._matvec_hankel_fft(v_iter, X)
                    
                def rmatvec_hankel(Y):
                    return self._rmatvec_hankel_fft(v_iter, Y)
                
                # SVD with implicit Hankel multiplication
                # We only need k=1 for trend usually, but let's ask for a few more to be safe
                k_trend = 5
                if self.svd_solver == 'arpack':
                    lin_op = LinearOperator((L_row, L_col), matvec=matvec_hankel, rmatvec=rmatvec_hankel)
                    k_trend_arpack = min(k_trend, min(L_row, L_col) - 1)
                    k_trend_arpack = max(1, k_trend_arpack) # Ensure at least 1
                    try:
                        U, S, Vt = svds(lin_op, k=k_trend_arpack, solver='arpack')
                        idx_sorted = np.argsort(S)[::-1]
                        U = U[:, idx_sorted]
                        S = S[idx_sorted]
                        Vt = Vt[idx_sorted, :]
                    except Exception as e:
                        print(f"ARPACK svds failed for Hankel trend: {e}. Falling back to rSVD.")
                        U, S, Vt = self._randomized_svd_generic(matvec_hankel, rmatvec_hankel, k_trend, L_col, n_iter=3)
                else:
                    U, S, Vt = self._randomized_svd_generic(matvec_hankel, rmatvec_hankel, k_trend, L_col, n_iter=3)
                
                # Reconstruct
                component = self._reconstruct_component_hankel(U, S, Vt, L_row, L_col)
                
            else:
                # Oscillatory component
                # Gaussian fit to estimate bandwidth
                delta_f = self._gauss_fit(freqs, psd, dom_freq_idx)
                
                # Estimate window length
                if self.window_length == 'auto':
                    l = L_est
                else:
                    if isinstance(self.window_length, int):
                        l = self.window_length
                    else:
                        l = int(self.Fs / dom_freq * 1.2)
                        if l <= 2 or l > N // 3:
                            l = N // 3
                
                # Ensure bounds
                if l > N // 2: l = N // 2
                if l < 4: l = 4
                
                # Circular Matrix for Oscillations
                # Precompute FFT of v for fast circular convolution
                v_fft = np.fft.fft(v_iter)
                
                def matvec_circular(X):
                    return self._matvec_m_fft(v_fft, X, N)
                    
                def rmatvec_circular(Y):
                    return self._rmatvec_m_fft(v_fft, Y, l)
                
                # SVD with implicit matrix multiplication
                k_pre = min(l, self.svd_rank_limit) 
                k_rsvd = k_pre + 5
                if k_rsvd > l: k_rsvd = l
                
                if self.svd_solver == 'arpack':
                    lin_op = LinearOperator((N, l), matvec=matvec_circular, rmatvec=rmatvec_circular)
                    k_rsvd_arpack = min(k_rsvd, min(N, l) - 1)
                    k_rsvd_arpack = max(1, k_rsvd_arpack)
                    try:
                        U, S, Vt = svds(lin_op, k=k_rsvd_arpack, solver='arpack')
                        # Sort singular values in descending order, arpack may not guarantee order
                        # but typically returns smallest magnitude, we asked for largest (svds default)
                    except Exception as e:
                        print(f"ARPACK svds failed for Circular oscillatory: {e}. Falling back to rSVD.")
                        U, S, Vt = self._randomized_svd_generic(matvec_circular, rmatvec_circular, k_rsvd, l, n_iter=2)
                else:
                    U, S, Vt = self._randomized_svd_generic(matvec_circular, rmatvec_circular, k_rsvd, l, n_iter=2)
                
                # Sort singular values
                idx_sorted = np.argsort(S)[::-1]
                U = U[:, idx_sorted]
                S = S[idx_sorted]
                Vt = Vt[idx_sorted, :]
                
                # Energy Thresholding
                singular_values_sq = S**2
                total_energy = np.sum(singular_values_sq)
                cumulative_energy = np.cumsum(singular_values_sq)
                
                threshold_energy = 0.95 * total_energy
                k_cutoff = np.searchsorted(cumulative_energy, threshold_energy) + 1
                k_cutoff = max(1, k_cutoff)
                
                # print(f"  SVD Energy: Total={total_energy:.2f}, Cutoff={k_cutoff}, Top S^2={singular_values_sq[:5]}")
                
                # Truncate
                U = U[:, :k_cutoff]
                S = S[:k_cutoff]
                Vt = Vt[:k_cutoff, :]
                
                n_svd = k_cutoff 
                
                # Select components
                f_min = dom_freq - delta_f
                f_max = dom_freq + delta_f
                
                selected_indices = []
                
                U_fft = np.abs(np.fft.rfft(U, axis=0))
                freqs_fft = np.fft.rfftfreq(N, 1/self.Fs)
                
                # Create a list to track deviations
                deviations = []
                
                for i in range(n_svd):
                    idx_max = np.argmax(U_fft[:, i])
                    f_dom_comp = freqs_fft[idx_max]
                    
                    deviation = abs(f_dom_comp - dom_freq)
                    deviations.append((i, deviation))
                    
                    if f_min < f_dom_comp < f_max:
                        selected_indices.append(i)
                
                if not selected_indices:
                    # Pick the component with the minimum frequency deviation
                    best_comp = min(deviations, key=lambda x: x[1])[0]
                    selected_indices.append(best_comp) 
                
                # Reconstruct
                component = self._reconstruct_component_circular(U, S, Vt, selected_indices, N, l)
                
                # comp_energy = np.sum(component**2)
                # print(f"  Component Energy: {comp_energy:.2f}")

            # Update residual
            residual = residual - component
            self.components.append(component)
            
            # Check convergence
            current_energy = np.sum(residual**2)
            original_energy = np.sum(v**2)
            residual_energy_ratio = current_energy / original_energy
            
            # print(f"  End of Iteration {k}: Residual Energy Ratio={residual_energy_ratio:.4f}")
            
            # print(f"Component {k}: Freq={dom_freq:.2f}, Residual Energy={residual_energy_ratio:.4f}")

        return np.array(self.components)

    def _compute_psd(self, signal):
        f, Pxx = welch(signal, self.Fs, nperseg=min(4096, len(signal)))
        return f, Pxx

    def _estimate_window_length(self, signal):
        """
        Estimates the optimal window length L based on the dominant frequency.
        L = alpha * (Fs / f_max)
        """
        # Run a quick, low-res FFT on the raw signal
        # We can downsample if the signal is huge, but FFT is fast.
        freqs, psd = self._compute_psd(signal)
        
        # Find Dominant Frequency (f_max)
        # Ignore DC component (0 Hz)
        idx_max = np.argmax(psd[1:]) + 1
        f_max = freqs[idx_max]
        
        if f_max <= 0:
            f_max = 1e-5 # Avoid div by zero
            
        # Set L = alpha * (SamplingRate / f_max)
        # Usually, capturing 3–5 periods of the dominant wave is optimal.
        alpha = 3.0
        L = int(alpha * (self.Fs / f_max))
        
        # Bounds check
        N = len(signal)
        if L > N // 2:
            L = N // 2
        if L < 4:
            L = 4
            
        return L

    def _gauss_fit(self, freqs, psd, dom_freq_idx):
        # Simplified Gaussian fit or just use width at half max
        # The Matlab code fits 3 gaussians.
        # For speed, let's approximate width.
        # Find width where PSD drops to 2/3 of peak (from Matlab code)
        
        peak_val = psd[dom_freq_idx]
        target = (2/3) * peak_val
        
        # Search right
        idx_right = dom_freq_idx
        for i in range(dom_freq_idx, len(psd)):
            if psd[i] < target:
                idx_right = i
                break
        
        width = abs(freqs[idx_right] - freqs[dom_freq_idx])
        return width * 2.5 # Factor from Matlab code

    def _randomized_svd_generic(self, matvec, rmatvec, k, l_col, n_iter=10):
        """
        Generic Randomized SVD using implicit matrix-vector products.
        matvec(X): computes M * X
        rmatvec(Y): computes M.T * Y
        l_col: number of columns in M (for random matrix generation)
        """
        try:
            # 1. Generate random test matrix Omega (l_col x k) using a fixed seed for determinism
            rng = np.random.RandomState(42)  # Fixed-seed constraint as per thesis proposal
            Omega = rng.randn(l_col, k)
            
            # 2. Compute Y = M * Omega
            Y = matvec(Omega)
            
            # 3. Power iterations Y = M * M.T * Y
            for _ in range(n_iter):
                Y = rmatvec(Y) # M.T * Y
                Y = matvec(Y)  # M * (M.T * Y)
                
            # 4. QR decomposition
            Q, _ = qr(Y, mode='economic', overwrite_a=True, check_finite=False)
            
            # 5. Form B = Q.T * M
            # We compute B.T = M.T * Q
            BT = rmatvec(Q)
            
            # 6. SVD of small matrix B.T (l_col x k)
            U_hat, S, Vt_hat = svd(BT, full_matrices=False)
            
            U_approx = np.dot(Q, Vt_hat.T)
            V_approx = U_hat 
            
            return U_approx, S, V_approx.T
        except MemoryError as e:
            print(f"MemoryError in _randomized_svd_generic: {e}")
            raise e
        except Exception as e:
            print(f"Error in _randomized_svd_generic: {e}")
            raise e

    def _matvec_hankel_fft(self, v, X):
        """
        Computes Y = H * X where H is Hankel matrix of v.
        H_ij = v[i+j].
        Uses fftconvolve.
        """
        # H is L_row x L_col
        # X is L_col x k
        # Y is L_row x k
        
        L_col = X.shape[0] if X.ndim == 1 else X.shape[0]
        k = 1 if X.ndim == 1 else X.shape[1]
        X_2d = X.reshape(-1, 1) if X.ndim == 1 else X
        
        N = len(v)
        L_row = N - L_col + 1
        
        # Reverse X for correlation via convolution
        # X_rev: rows are reversed time indices
        X_rev = X_2d[::-1, :]
        
        # FFT size should be at least N
        n_fft = N
        
        # Compute FFTs
        V_fft = np.fft.rfft(v, n=n_fft)
        X_fft = np.fft.rfft(X_rev, n=n_fft, axis=0)
        
        # Multiply in frequency domain
        # Broadcasting V_fft (N,) across columns of X_fft (N, k)
        Y_fft = V_fft[:, np.newaxis] * X_fft
        
        # Inverse FFT
        Y_full = np.fft.irfft(Y_fft, n=n_fft, axis=0)
        
        # Extract valid part
        # 'valid' convolution of v (N) and x (L_col)
        # Result starts at index L_col - 1
        # Length L_row
        start_idx = L_col - 1
        Y = Y_full[start_idx : start_idx + L_row, :]
            
        return Y.flatten() if X.ndim == 1 else Y

    def _rmatvec_hankel_fft(self, v, Y):
        """
        Computes Z = H.T * Y.
        H.T_ji = H_ij = v[i+j].
        Z_j = sum_i v[i+j] Y_i.
        """
        # Y is L_row x k
        # Z is L_col x k
        # This is correlation of v and Y_reversed.
        
        L_row = Y.shape[0] if Y.ndim == 1 else Y.shape[0]
        k = 1 if Y.ndim == 1 else Y.shape[1]
        Y_2d = Y.reshape(-1, 1) if Y.ndim == 1 else Y
        
        N = len(v)
        L_col = N - L_row + 1
        
        # Reverse Y
        Y_rev = Y_2d[::-1, :]
        
        n_fft = N
        V_fft = np.fft.rfft(v, n=n_fft)
        Y_fft = np.fft.rfft(Y_rev, n=n_fft, axis=0)
        
        Z_fft = V_fft[:, np.newaxis] * Y_fft
        Z_full = np.fft.irfft(Z_fft, n=n_fft, axis=0)
        
        # Extract valid part
        # 'valid' convolution of v (N) and y (L_row)
        # Result starts at L_row - 1
        start_idx = L_row - 1
        Z = Z_full[start_idx : start_idx + L_col, :]
            
        return Z.flatten() if Y.ndim == 1 else Z

    def _matvec_m_fft(self, v_fft, X, N):
        """
        Computes Y = M * X using FFT.
        M is N x l (circular shifts of v).
        Optimized for memory by processing in blocks.
        """
        l = X.shape[0] if X.ndim == 1 else X.shape[0]
        k = 1 if X.ndim == 1 else X.shape[1]
        X_2d = X.reshape(-1, 1) if X.ndim == 1 else X
        
        Y = np.zeros((N, k))
        
        # Block size to keep memory usage low
        # Each block needs ~ 3 * N * block_size * 16 bytes (complex)
        # Target < 100MB per block?
        # N=1M -> 16MB per vector.
        # 3 * 16MB = 48MB per vector.
        # Block size 5 is safe.
        block_size = 16
        
        for i in range(0, k, block_size):
            end = min(i + block_size, k)
            X_block = X_2d[:, i:end]
            w = end - i
            
            X_padded = np.zeros((N, w))
            X_padded[:l, :] = X_block
            
            X_fft = np.fft.fft(X_padded, axis=0)
            Y_fft = v_fft[:, np.newaxis] * X_fft
            Y_block = np.fft.ifft(Y_fft, axis=0).real
            
            Y[:, i:end] = Y_block
            
        return Y.flatten() if X.ndim == 1 else Y

    def _rmatvec_m_fft(self, v_fft, Y, l):
        """
        Computes Z = M.T * Y using FFT.
        Optimized for memory by processing in blocks.
        """
        N_shape = Y.shape[0] if Y.ndim == 1 else Y.shape[0]
        k = 1 if Y.ndim == 1 else Y.shape[1]
        Y_2d = Y.reshape(-1, 1) if Y.ndim == 1 else Y
        
        Z = np.zeros((l, k))
        
        block_size = 16
        
        for i in range(0, k, block_size):
            end = min(i + block_size, k)
            Y_block = Y_2d[:, i:end]
            
            Y_fft = np.fft.fft(Y_block, axis=0)
            Z_fft = np.conj(v_fft[:, np.newaxis]) * Y_fft
            Z_block = np.fft.ifft(Z_fft, axis=0).real
            
            Z[:, i:end] = Z_block[:l, :]
            
        return Z.flatten() if Y.ndim == 1 else Z

    def _reconstruct_component_hankel(self, U, S, Vt, L_row, L_col):
        # Reconstruct from U * S * Vt for Hankel matrix
        # Component is diagonal average of X_rec
        # X_rec = sum(s_i * u_i * v_i^T)
        
        # We can sum the matrices first then average, or average each rank-1 then sum.
        # Average each rank-1 is better.
        
        n_comp = len(S)
        recon = np.zeros(L_row + L_col - 1)
        count = np.zeros(L_row + L_col - 1)
        
        # Weights for Hankel averaging
        # 1, 2, ..., min(L_row, L_col), ..., 1
        # Can be computed analytically.
        
        for k in range(n_comp):
            u = U[:, k]
            v = Vt[k, :] # Vt is V transposed
            s = S[k]
            
            # Rank-1 matrix A = s * u * v^T
            # Diagonal sums = correlation(v, u) (check orientation)
            # A_ij = u_i * v_j
            # Diag k: sum_{i,j: i+j=k} A_ij (Hankel)
            # Hankel diagonals are anti-diagonals of the matrix.
            # Wait, standard SSA uses Hankel where anti-diagonals are constant.
            # Matlab code:
            # M(k,:) = v2(k:k+(l-1)); -> Row k is slice.
            # M_ij = v2[i+j] (approx).
            # So M is Hankel.
            # Anti-diagonals (i+j=const) correspond to signal samples.
            
            # Convolution u * v gives sums of anti-diagonals!
            # (u * v)_k = sum_m u_m v_{k-m}
            # Let i=m, j=k-m => i+j=k.
            # So u_i * v_j where i+j=k.
            # Yes! For Hankel, we use convolution.
            
            diag_sums = fftconvolve(u, v) * s
            recon += diag_sums
            
        # Normalize
        # Count of elements in each anti-diagonal for L_row x L_col matrix
        # Convolve ones
        ones_u = np.ones(L_row)
        ones_v = np.ones(L_col)
        weights = fftconvolve(ones_u, ones_v)
        
        return recon / weights

    def _reconstruct_component_circular(self, U, S, Vt, indices, N, l):
        # Circular matrix reconstruction
        # M_ij = v[(i - j) % N]
        # This is a Toeplitz-like / Circulant structure.
        # Diagonals (i-j=k) are constant.
        # We need to sum along diagonals i-j=k.
        # i - j = k (mod N)
        
        # Rank-1 A = u * v^T
        # Sum along diagonals i-j=k.
        # This is cyclic cross-correlation.
        
        recon = np.zeros(N)
        
        for k in indices:
            u = U[:, k]
            v = Vt[k, :]
            s = S[k]
            
            # Cross-correlation: sum_i u_i v_{i-k}
            # = ifft(fft(u) * conj(fft(v)))
            
            # We want sum_{i,j: i-j=d} u_i v_j
            # Let j = i - d.
            # sum_i u_i v_{i-d}
            # This is exactly correlation at lag d.
            
            # Using FFT
            # corr = ifft(fft(u) * conj(fft(v)))
            # This gives correlation for lags 0 to N-1.
            
            # Note: v is length l, u is length N.
            # We need to pad v to length N?
            # M is N x l.
            # v is length l.
            # The matrix multiplication was U * S * Vt.
            # U is N x k, Vt is k x l.
            # So u is N, v is l.
            
            # We treat v as length N with zeros?
            # No, the definition of M was:
            # M[:, j] = roll(signal, j)
            # So M_ij = signal[(i-j)%N]
            # We want to recover 'signal'.
            # The averaging is along diagonals i-j=const.
            
            # Contribution of component k to signal:
            # A = s * u * v^T.
            # We average A along diagonals.
            # d_t = mean of A_ij such that (i-j)%N = t.
            
            # Sum for lag t: sum_{i,j: (i-j)%N = t} u_i v_j
            # = sum_j v_j * (sum_{i: i=j+t} u_i) ?
            # = sum_j v_j * u_{(j+t)%N}
            # This is circular correlation of u and v.
            
            v_padded = np.zeros(N)
            v_padded[:len(v)] = v
            
            # Circular correlation
            # corr[t] = sum_j u_{(j+t)} v_j
            # = ifft(fft(u) * conj(fft(v_padded))) ?
            # Let's check.
            # F(u) * conj(F(v)) -> correlation.
            # Yes.
            
            cc = np.fft.ifft(np.fft.fft(u) * np.conj(np.fft.fft(v_padded))).real * s
            
            # But wait, the lag definition.
            # If M_ij = s[(i-j)], then diagonal i-j=t corresponds to s[t].
            # We computed sum_{i-j=t} u_i v_j.
            # So result[t] corresponds to s[t].
            
            recon += cc
            
        # Normalize
        # Each diagonal has 'l' elements?
        # M is N x l.
        # For each t in 0..N-1, how many pairs (i,j) satisfy (i-j)%N = t?
        # i in 0..N-1, j in 0..l-1.
        # For a fixed j, i is determined mod N.
        # So exactly one i for each j.
        # Since j ranges 0..l-1, there are exactly 'l' pairs for every t.
        # So we just divide by l.
        
        return recon / l

if __name__ == "__main__":
    # Simple test
    Fs = 100
    t = np.arange(0, 10, 1/Fs)
    s = np.sin(2*np.pi*5*t) + np.sin(2*np.pi*20*t)
    
    ssd = SSD(Fs=Fs)
    comps = ssd.fit(s)
    
    print(f"Decomposed into {len(comps)} components")
    print(f"Reconstruction error: {np.sum((np.sum(comps, axis=0) - (s - np.mean(s)))**2)}")

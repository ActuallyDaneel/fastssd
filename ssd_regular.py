import numpy as np
from scipy.signal import welch
from scipy.linalg import svd, hankel, toeplitz
import time

class RegularSSD:
    def __init__(self, Fs, threshold=0.01, max_components=1000, window_length='auto'):
        self.Fs = Fs
        self.threshold = threshold
        self.max_components = max_components
        self.window_length = window_length
        self.components = []

    def fit(self, signal):
        """
        Decompose the signal into components using standard SVD and explicit matrices.
        """
        signal = np.array(signal)
        N = len(signal)
        v = signal - np.mean(signal)
        self.components = []
        
        residual = v.copy()
        residual_energy_ratio = 1.0
        
        # 1. Automating Window Length (L)
        if self.window_length == 'auto':
            L_est = self._estimate_window_length(v)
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
            
            # Trend detection (first iteration)
            if k == 1 and (dom_freq / self.Fs < 1e-5):
                l = N // 3
                
                # Explicit Hankel Matrix
                # H is L_row x L_col
                # L_col = l
                # L_row = N - l + 1
                
                # scipy.linalg.hankel(c, r)
                # c = first column, r = last row
                # first column: v[0]...v[L_row-1]
                # last row: v[L_row-1]...v[N-1]
                
                L_col = l
                L_row = N - l + 1
                
                c = v_iter[:L_row]
                r = v_iter[L_row-1:]
                H = hankel(c, r)
                
                # Standard SVD
                U, S, Vt = svd(H, full_matrices=False)
                
                # Reconstruct (using first component usually sufficient for trend, 
                # but we'll use same logic as optimized if possible, or just first few)
                # For fairness, let's use a fixed number or energy threshold.
                # Optimized uses k_trend=5. Let's use 5.
                k_trend = min(5, len(S))
                
                U = U[:, :k_trend]
                S = S[:k_trend]
                Vt = Vt[:k_trend, :]
                
                # Diagonal Averaging for Hankel
                component = self._diagonal_averaging_hankel(U, S, Vt, L_row, L_col)
                
            else:
                # Oscillatory component
                delta_f = self._gauss_fit(freqs, psd, dom_freq_idx)
                
                if self.window_length == 'auto':
                    l = L_est
                else:
                    if isinstance(self.window_length, int):
                        l = self.window_length
                    else:
                        l = int(self.Fs / dom_freq * 1.2)
                        if l <= 2 or l > N // 3:
                            l = N // 3
                
                if l > N // 2: l = N // 2
                if l < 4: l = 4
                
                # Explicit Circular Matrix (Toeplitz-like)
                # M_ij = v[(i-j)%N]
                # This is a circulant matrix, but rectangular N x l
                # Column j is v rolled by j.
                
                M = np.zeros((N, l))
                for j in range(l):
                    M[:, j] = np.roll(v_iter, j)
                    
                # Standard SVD
                U, S, Vt = svd(M, full_matrices=False)
                
                # Energy Thresholding
                singular_values_sq = S**2
                total_energy = np.sum(singular_values_sq)
                cumulative_energy = np.cumsum(singular_values_sq)
                
                threshold_energy = 0.95 * total_energy
                k_cutoff = np.searchsorted(cumulative_energy, threshold_energy) + 1
                k_cutoff = max(1, k_cutoff)
                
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
                
                deviations = []
                
                for i in range(n_svd):
                    idx_max = np.argmax(U_fft[:, i])
                    f_dom_comp = freqs_fft[idx_max]
                    
                    deviation = abs(f_dom_comp - dom_freq)
                    deviations.append((i, deviation))
                    
                    if f_min < f_dom_comp < f_max:
                        selected_indices.append(i)
                
                if not selected_indices:
                    best_comp = min(deviations, key=lambda x: x[1])[0]
                    selected_indices.append(best_comp)
                
                # Reconstruct
                component = self._reconstruct_component_circular(U, S, Vt, selected_indices, N, l)

            residual = residual - component
            self.components.append(component)
            
            current_energy = np.sum(residual**2)
            original_energy = np.sum(v**2)
            residual_energy_ratio = current_energy / original_energy

        return np.array(self.components)

    def _compute_psd(self, signal):
        f, Pxx = welch(signal, self.Fs, nperseg=min(4096, len(signal)))
        return f, Pxx

    def _estimate_window_length(self, signal):
        freqs, psd = self._compute_psd(signal)
        idx_max = np.argmax(psd[1:]) + 1
        f_max = freqs[idx_max]
        if f_max <= 0: f_max = 1e-5
        alpha = 3.0
        L = int(alpha * (self.Fs / f_max))
        N = len(signal)
        if L > N // 2: L = N // 2
        if L < 4: L = 4
        return L

    def _gauss_fit(self, freqs, psd, dom_freq_idx):
        peak_val = psd[dom_freq_idx]
        target = (2/3) * peak_val
        idx_right = dom_freq_idx
        for i in range(dom_freq_idx, len(psd)):
            if psd[i] < target:
                idx_right = i
                break
        width = abs(freqs[idx_right] - freqs[dom_freq_idx])
        return width * 2.5

    def _diagonal_averaging_hankel(self, U, S, Vt, L_row, L_col):
        # Reconstruct matrix X = U * S * Vt
        X_rec = np.dot(U * S, Vt)
        
        # Diagonal averaging
        # Hankel matrix diagonals are anti-diagonals
        # For each k in 0..L_row+L_col-2
        # Average X_ij where i+j=k
        
        N = L_row + L_col - 1
        recon = np.zeros(N)
        
        for k in range(N):
            # Find all (i,j) such that i+j=k
            # 0 <= i < L_row
            # 0 <= j < L_col
            # j = k - i
            # 0 <= k - i < L_col => k - L_col < i <= k
            
            start_i = max(0, k - L_col + 1)
            end_i = min(L_row - 1, k)
            
            vals = []
            for i in range(start_i, end_i + 1):
                j = k - i
                vals.append(X_rec[i, j])
            
            if vals:
                recon[k] = np.mean(vals)
                
        return recon

    def _reconstruct_component_circular(self, U, S, Vt, indices, N, l):
        recon = np.zeros(N)
        
        # Reconstruct full matrix for selected components
        # X_rec = sum(s_i * u_i * v_i^T)
        
        X_rec = np.zeros((N, l))
        for k in indices:
            X_rec += S[k] * np.outer(U[:, k], Vt[k, :])
            
        # Circular diagonal averaging
        # M_ij = v[(i-j)%N]
        # We average along diagonals i-j=t (mod N)
        
        for t in range(N):
            # Find all (i,j) such that (i-j)%N = t
            # For each j in 0..l-1, i = (j+t)%N
            
            vals = []
            for j in range(l):
                i = (j + t) % N
                vals.append(X_rec[i, j])
                
            recon[t] = np.mean(vals)
            
        return recon

import numpy as np
from scipy.fft import next_fast_len
from scipy.linalg import svd, qr
from scipy.signal import welch
from scipy.sparse.linalg import svds, LinearOperator

VALID_BOUNDARY_MODES = ("hankel", "reflect", "circular")


class SSD:
    def __init__(
        self,
        Fs,
        threshold=0.01,
        max_components=1000,
        window_length='auto',
        svd_rank_limit=60,
        svd_solver='rsvd',
        boundary_mode='hankel',
        verbose=False,
    ):
        if boundary_mode not in VALID_BOUNDARY_MODES:
            raise ValueError(
                f"Invalid boundary_mode {boundary_mode!r}. "
                f"Expected one of {VALID_BOUNDARY_MODES}."
            )
        self.Fs = Fs
        self.threshold = threshold
        self.max_components = max_components
        self.window_length = window_length
        self.svd_rank_limit = svd_rank_limit
        self.svd_solver = svd_solver
        self.boundary_mode = boundary_mode
        self.verbose = bool(verbose)
        self.components = []

    def fit(self, signal):
        """
        Decompose a 1-D signal into oscillatory/trend components.
        """
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 1:
            raise ValueError(f"Expected a 1-D signal, got shape {signal.shape}.")

        N = len(signal)
        if N == 0:
            return np.array([])

        v = signal - np.mean(signal)
        original_energy = float(np.sum(v**2))
        if original_energy < 1e-12:
            return np.array([])

        self.components = []

        residual = v.copy()
        residual_energy_ratio = 1.0

        # 1. Automating Window Length (L)
        # "Spectral Estimation Initialization"
        if self.window_length == 'auto':
            L_est = self._estimate_window_length(v)
            if self.verbose:
                print(f"Auto-selected Window Length L={L_est}")
        else:
            L_est = self.window_length

        k = 0
        while residual_energy_ratio > self.threshold and k < self.max_components:
            k += 1
            v_iter = residual - np.mean(residual)

            # Power Spectral Density
            freqs, psd = self._compute_psd(v_iter)
            dom_freq_idx = int(np.argmax(psd))
            dom_freq = freqs[dom_freq_idx]

            # Trend detection (first iteration)
            if k == 1 and (dom_freq / self.Fs < 1e-5):
                l = N // 3

                # Hankel Matrix for Trend
                L_row = N - l + 1
                L_col = l
                n_fft_h = next_fast_len(N, real=True)
                v_fft_h = np.fft.rfft(v_iter, n=n_fft_h)

                def matvec_hankel(X):
                    return self._matvec_hankel_fft(v_iter, X, v_fft=v_fft_h, n_fft=n_fft_h)

                def rmatvec_hankel(Y):
                    return self._rmatvec_hankel_fft(v_iter, Y, v_fft=v_fft_h, n_fft=n_fft_h)

                # SVD with implicit Hankel multiplication
                k_trend = 5
                if self.svd_solver == 'arpack':
                    lin_op = LinearOperator((L_row, L_col), matvec=matvec_hankel, rmatvec=rmatvec_hankel)
                    k_trend_arpack = max(1, min(k_trend, min(L_row, L_col) - 1))
                    try:
                        U, S, Vt = svds(lin_op, k=k_trend_arpack, solver='arpack')
                        idx_sorted = np.argsort(S)[::-1]
                        U = U[:, idx_sorted]
                        S = S[idx_sorted]
                        Vt = Vt[idx_sorted, :]
                    except Exception as e:
                        if self.verbose:
                            print(f"ARPACK svds failed for Hankel trend: {e}. Falling back to rSVD.")
                        U, S, Vt = self._randomized_svd_generic(
                            matvec_hankel, rmatvec_hankel, k_trend, L_col, n_iter=3
                        )
                else:
                    U, S, Vt = self._randomized_svd_generic(
                        matvec_hankel, rmatvec_hankel, k_trend, L_col, n_iter=3
                    )

                # Reconstruct via vectorized single-IFFT Hankel averaging
                component = self._reconstruct_component_hankel(U, S, Vt, L_row, L_col)

            else:
                # Oscillatory component
                delta_f = self._gauss_fit(freqs, psd, dom_freq_idx)

                # Estimate window length
                if self.window_length == 'auto':
                    l = L_est
                elif isinstance(self.window_length, int):
                    l = self.window_length
                else:
                    l = int(self.Fs / dom_freq * 1.2) if dom_freq > 0 else N // 3
                    if l <= 2 or l > N // 3:
                        l = N // 3

                # Ensure safe bounds
                l = min(l, N // 2)
                l = max(l, min(4, max(2, N // 2)))

                # Build implicit trajectory operator according to boundary_mode
                if self.boundary_mode == 'hankel':
                    L_row = N - l + 1
                    L_col = l
                    n_fft_h = next_fast_len(N, real=True)
                    v_fft = np.fft.rfft(v_iter, n=n_fft_h)

                    def matvec_op(X):
                        return self._matvec_hankel_fft(v_iter, X, v_fft=v_fft, n_fft=n_fft_h)

                    def rmatvec_op(Y):
                        return self._rmatvec_hankel_fft(v_iter, Y, v_fft=v_fft, n_fft=n_fft_h)

                    op_shape = (L_row, L_col)
                elif self.boundary_mode == 'reflect':
                    v_work = np.concatenate([v_iter, v_iter[::-1]])
                    N_work = 2 * N
                    v_fft = np.fft.rfft(v_work)

                    def matvec_op(X):
                        return self._matvec_m_fft(v_fft, X, N_work)

                    def rmatvec_op(Y):
                        return self._rmatvec_m_fft(v_fft, Y, l)

                    op_shape = (N_work, l)
                else:  # 'circular' (legacy thesis behavior)
                    N_work = N
                    v_fft = np.fft.rfft(v_iter)

                    def matvec_op(X):
                        return self._matvec_m_fft(v_fft, X, N_work)

                    def rmatvec_op(Y):
                        return self._rmatvec_m_fft(v_fft, Y, l)

                    op_shape = (N_work, l)

                # SVD with implicit matrix multiplication
                k_pre = min(l, self.svd_rank_limit)
                k_rsvd = min(k_pre + 5, l)

                if self.svd_solver == 'arpack':
                    lin_op = LinearOperator(op_shape, matvec=matvec_op, rmatvec=rmatvec_op)
                    k_rsvd_arpack = max(1, min(k_rsvd, min(op_shape) - 1))
                    try:
                        U, S, Vt = svds(lin_op, k=k_rsvd_arpack, solver='arpack')
                    except Exception as e:
                        if self.verbose:
                            print(
                                f"ARPACK svds failed for {self.boundary_mode} oscillatory: {e}. "
                                "Falling back to rSVD."
                            )
                        U, S, Vt = self._randomized_svd_generic(matvec_op, rmatvec_op, k_rsvd, l, n_iter=2)
                else:
                    U, S, Vt = self._randomized_svd_generic(matvec_op, rmatvec_op, k_rsvd, l, n_iter=2)

                # Sort singular values descending
                idx_sorted = np.argsort(S)[::-1]
                U = U[:, idx_sorted]
                S = S[idx_sorted]
                Vt = Vt[idx_sorted, :]

                # Energy Thresholding (95% of captured singular energy)
                singular_values_sq = S**2
                total_energy = np.sum(singular_values_sq)
                cumulative_energy = np.cumsum(singular_values_sq)

                threshold_energy = 0.95 * total_energy
                k_cutoff = max(1, min(len(S), int(np.searchsorted(cumulative_energy, threshold_energy)) + 1))

                # Truncate
                U = U[:, :k_cutoff]
                S = S[:k_cutoff]
                Vt = Vt[:k_cutoff, :]

                n_svd = k_cutoff

                # Select components matching dominant frequency band
                f_min = dom_freq - delta_f
                f_max = dom_freq + delta_f

                selected_indices = []
                U_fft = np.abs(np.fft.rfft(U, axis=0))
                freqs_fft = np.fft.rfftfreq(U.shape[0], 1 / self.Fs)

                deviations = []
                for i in range(n_svd):
                    idx_max = int(np.argmax(U_fft[:, i]))
                    f_dom_comp = freqs_fft[idx_max]

                    deviation = abs(f_dom_comp - dom_freq)
                    deviations.append((i, deviation))

                    if f_min < f_dom_comp < f_max:
                        selected_indices.append(i)

                if not selected_indices:
                    best_comp = min(deviations, key=lambda x: x[1])[0]
                    selected_indices.append(best_comp)

                # Reconstruct with vectorized single-IFFT accumulation
                if self.boundary_mode == 'hankel':
                    component = self._reconstruct_component_hankel(
                        U, S, Vt, L_row, L_col, indices=selected_indices
                    )
                elif self.boundary_mode == 'reflect':
                    component = self._reconstruct_component_circular(
                        U, S, Vt, selected_indices, N_work, l
                    )[:N]
                else:
                    component = self._reconstruct_component_circular(
                        U, S, Vt, selected_indices, N_work, l
                    )

            # Update residual
            residual = residual - component
            self.components.append(component)

            # Check convergence
            current_energy = float(np.sum(residual**2))
            residual_energy_ratio = current_energy / original_energy

        return np.array(self.components)

    def _compute_psd(self, signal):
        f, Pxx = welch(signal, self.Fs, nperseg=min(4096, len(signal)))
        return f, Pxx

    def _estimate_window_length(self, signal):
        """
        Estimates the optimal window length L based on the dominant frequency.
        L = alpha * (Fs / f_max)
        """
        freqs, psd = self._compute_psd(signal)

        # Find Dominant Frequency (f_max), ignoring DC (0 Hz)
        idx_max = int(np.argmax(psd[1:])) + 1
        f_max = freqs[idx_max]

        if f_max <= 0:
            f_max = 1e-5

        alpha = 3.0
        L = int(alpha * (self.Fs / f_max))

        N = len(signal)
        if L > N // 2:
            L = N // 2
        if L < 4:
            L = 4

        return L

    def _gauss_fit(self, freqs, psd, dom_freq_idx):
        """
        Approximate spectral bandwidth where PSD drops to 2/3 of peak.
        """
        peak_val = psd[dom_freq_idx]
        target = (2 / 3) * peak_val

        idx_right = dom_freq_idx
        for i in range(dom_freq_idx, len(psd)):
            if psd[i] < target:
                idx_right = i
                break

        width = abs(freqs[idx_right] - freqs[dom_freq_idx])
        return width * 2.5

    def _randomized_svd_generic(self, matvec, rmatvec, k, l_col, n_iter=10):
        """
        Generic Randomized SVD using implicit matrix-vector products.
        matvec(X): computes M * X
        rmatvec(Y): computes M.T * Y
        l_col: number of columns in M (for random matrix generation)
        """
        rng = np.random.RandomState(42)  # Fixed-seed constraint for determinism
        Omega = rng.randn(l_col, k)

        Y = matvec(Omega)

        for _ in range(n_iter):
            Y = rmatvec(Y)
            Y = matvec(Y)

        Q, _ = qr(Y, mode='economic', overwrite_a=True, check_finite=False)
        BT = rmatvec(Q)
        U_hat, S, Vt_hat = svd(BT, full_matrices=False)

        U_approx = np.dot(Q, Vt_hat.T)
        V_approx = U_hat

        return U_approx, S, V_approx.T

    def _matvec_hankel_fft(self, v, X, v_fft=None, n_fft=None):
        """
        Computes Y = H * X where H is Hankel matrix of v (H_ij = v[i+j]),
        shape (L_row, L_col), using block-wise real FFT convolution.
        """
        L_col = X.shape[0]
        k = 1 if X.ndim == 1 else X.shape[1]
        X_2d = X.reshape(-1, 1) if X.ndim == 1 else X

        N = len(v)
        L_row = N - L_col + 1
        if n_fft is None:
            n_fft = next_fast_len(N, real=True)
        if v_fft is None:
            v_fft = np.fft.rfft(v, n=n_fft)

        Y = np.zeros((L_row, k), dtype=np.float64)
        start_idx = L_col - 1
        block_size = 16

        for i in range(0, k, block_size):
            end = min(i + block_size, k)
            X_rev = X_2d[::-1, i:end]
            X_fft = np.fft.rfft(X_rev, n=n_fft, axis=0)
            Y_fft = v_fft[:, np.newaxis] * X_fft
            Y_full = np.fft.irfft(Y_fft, n=n_fft, axis=0)
            Y[:, i:end] = Y_full[start_idx : start_idx + L_row, :]

        return Y.ravel() if X.ndim == 1 else Y

    def _rmatvec_hankel_fft(self, v, Y, v_fft=None, n_fft=None):
        """
        Computes Z = H.T * Y where H is Hankel matrix of v (H_ij = v[i+j]),
        using block-wise real FFT convolution.
        """
        L_row = Y.shape[0]
        k = 1 if Y.ndim == 1 else Y.shape[1]
        Y_2d = Y.reshape(-1, 1) if Y.ndim == 1 else Y

        N = len(v)
        L_col = N - L_row + 1
        if n_fft is None:
            n_fft = next_fast_len(N, real=True)
        if v_fft is None:
            v_fft = np.fft.rfft(v, n=n_fft)

        Z = np.zeros((L_col, k), dtype=np.float64)
        start_idx = L_row - 1
        block_size = 16

        for i in range(0, k, block_size):
            end = min(i + block_size, k)
            Y_rev = Y_2d[::-1, i:end]
            Y_fft = np.fft.rfft(Y_rev, n=n_fft, axis=0)
            Z_fft = v_fft[:, np.newaxis] * Y_fft
            Z_full = np.fft.irfft(Z_fft, n=n_fft, axis=0)
            Z[:, i:end] = Z_full[start_idx : start_idx + L_col, :]

        return Z.ravel() if Y.ndim == 1 else Z

    def _matvec_m_fft(self, v_fft, X, N):
        """
        Computes Y = M * X using FFT, where M is N x l (circular shifts of v).
        Supports both real-FFT (rfft) and full-FFT (fft) spectra for v_fft.
        """
        l = X.shape[0]
        k = 1 if X.ndim == 1 else X.shape[1]
        X_2d = X.reshape(-1, 1) if X.ndim == 1 else X

        use_rfft = (len(v_fft) == N // 2 + 1) and (N > 2)
        Y = np.zeros((N, k), dtype=np.float64)
        block_size = 16

        for i in range(0, k, block_size):
            end = min(i + block_size, k)
            X_block = X_2d[:, i:end]
            w = end - i

            X_padded = np.zeros((N, w), dtype=np.float64)
            X_padded[:l, :] = X_block

            if use_rfft:
                X_fft = np.fft.rfft(X_padded, axis=0)
                Y_fft = v_fft[:, np.newaxis] * X_fft
                Y_block = np.fft.irfft(Y_fft, n=N, axis=0)
            else:
                X_fft = np.fft.fft(X_padded, axis=0)
                Y_fft = v_fft[:, np.newaxis] * X_fft
                Y_block = np.fft.ifft(Y_fft, axis=0).real

            Y[:, i:end] = Y_block

        return Y.ravel() if X.ndim == 1 else Y

    def _rmatvec_m_fft(self, v_fft, Y, l):
        """
        Computes Z = M.T * Y using FFT.
        Supports both real-FFT (rfft) and full-FFT (fft) spectra for v_fft.
        """
        N = Y.shape[0]
        k = 1 if Y.ndim == 1 else Y.shape[1]
        Y_2d = Y.reshape(-1, 1) if Y.ndim == 1 else Y

        use_rfft = (len(v_fft) == N // 2 + 1) and (N > 2)
        v_conj = np.conj(v_fft)[:, np.newaxis]
        Z = np.zeros((l, k), dtype=np.float64)
        block_size = 16

        for i in range(0, k, block_size):
            end = min(i + block_size, k)
            Y_block = Y_2d[:, i:end]

            if use_rfft:
                Y_fft = np.fft.rfft(Y_block, axis=0)
                Z_fft = v_conj * Y_fft
                Z_block = np.fft.irfft(Z_fft, n=N, axis=0)
            else:
                Y_fft = np.fft.fft(Y_block, axis=0)
                Z_fft = v_conj * Y_fft
                Z_block = np.fft.ifft(Z_fft, axis=0).real

            Z[:, i:end] = Z_block[:l, :]

        return Z.ravel() if Y.ndim == 1 else Z

    def _reconstruct_component_hankel(self, U, S, Vt, L_row, L_col, indices=None):
        """
        Vectorized exact Hankel anti-diagonal averaging via a single inverse FFT.
        Accumulates frequency-domain products across selected singular triplets
        in bounded-memory blocks before transforming back to time domain.
        """
        if indices is None:
            indices = list(range(len(S)))
        else:
            indices = list(indices)

        N_out = L_row + L_col - 1
        if not indices:
            return np.zeros(N_out, dtype=np.float64)

        n_fft = next_fast_len(N_out, real=True)
        freq_acc = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
        block_size = 16

        for i in range(0, len(indices), block_size):
            idx_blk = indices[i : i + block_size]
            U_blk = U[:, idx_blk] * S[idx_blk]
            V_blk = Vt[idx_blk, :].T
            FU = np.fft.rfft(U_blk, n=n_fft, axis=0)
            FV = np.fft.rfft(V_blk, n=n_fft, axis=0)
            freq_acc += np.sum(FU * FV, axis=1)

        recon = np.fft.irfft(freq_acc, n=n_fft)[:N_out]

        # Exact closed-form count of elements per anti-diagonal: 1, 2, ..., min(L_row, L_col), ..., 1
        idx = np.arange(N_out)
        L_min = min(L_row, L_col)
        weights = np.minimum(np.minimum(idx + 1, N_out - idx), L_min).astype(np.float64)
        return recon / weights

    def _reconstruct_component_circular(self, U, S, Vt, indices, N, l):
        """
        Vectorized circular diagonal averaging via a single inverse FFT.
        Accumulates frequency-domain cross-correlation products across selected
        singular triplets in bounded-memory blocks before transforming back.
        """
        indices = list(indices)
        if not indices:
            return np.zeros(N, dtype=np.float64)

        freq_acc = np.zeros(N // 2 + 1, dtype=np.complex128)
        block_size = 16

        for i in range(0, len(indices), block_size):
            idx_blk = indices[i : i + block_size]
            w = len(idx_blk)
            U_blk = U[:, idx_blk] * S[idx_blk]
            V_pad = np.zeros((N, w), dtype=np.float64)
            V_pad[:l, :] = Vt[idx_blk, :].T
            FU = np.fft.rfft(U_blk, axis=0)
            FV = np.fft.rfft(V_pad, axis=0)
            freq_acc += np.sum(FU * np.conj(FV), axis=1)

        return np.fft.irfft(freq_acc, n=N) / l


if __name__ == "__main__":
    # Simple smoke test
    Fs = 100
    t = np.arange(0, 10, 1 / Fs)
    s = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 20 * t)

    for mode in VALID_BOUNDARY_MODES:
        ssd = SSD(Fs=Fs, boundary_mode=mode)
        comps = ssd.fit(s)
        err = np.sum((np.sum(comps, axis=0) - (s - np.mean(s))) ** 2)
        print(f"[{mode}] Decomposed into {len(comps)} components, reconstruction error: {err:.2e}")

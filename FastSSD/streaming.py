"""Batched, strictly causal Sliding-Window FastSSD with optional PyTorch acceleration.

This companion module extends core FastSSD with:
  1. Strict causal sliding windows x[t-W+1 : t+1] (zero future leakage).
  2. Live-edge boundary discontinuity fixes ('reflect', 'hankel', 'circular').
  3. Mode-permutation invariance via fixed embedding length L and projection into
     fixed physical frequency bands (B_low, B_mid, B_high, B_res), plus causal
     mirror-padded Hilbert instantaneous amplitude, phase, and frequency features.
  4. Batched PyTorch execution (CUDA GPU or CPU) with fixed-seed deterministic
     randomized SVD.

PyTorch is an optional dependency; core ``FastSSD/fastssd.py`` requires only
NumPy and SciPy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None

VALID_BOUNDARY_MODES = ("hankel", "reflect", "circular")


@dataclass(frozen=True)
class BandSpec:
    """Frequency band edges in normalized cycles per sample (Nyquist = 0.5).

    Bands:
      - B_low : f < low_max
      - B_mid : low_max <= f <= mid_max
      - B_high: f > mid_max
    """

    low_max: float
    mid_max: float

    def __post_init__(self) -> None:
        if not (0.0 < self.low_max < self.mid_max < 0.5):
            raise ValueError(
                f"Band edges must satisfy 0 < low_max < mid_max < 0.5, "
                f"got low_max={self.low_max}, mid_max={self.mid_max}."
            )

    @classmethod
    def from_hz(cls, fs: float, low_max_hz: float, mid_max_hz: float) -> "BandSpec":
        """Create a BandSpec from physical frequencies in Hz and sampling rate ``fs``."""
        if fs <= 0.0:
            raise ValueError(f"Sampling rate fs must be positive, got {fs}.")
        return cls(low_max=low_max_hz / fs, mid_max=mid_max_hz / fs)


DEFAULT_BANDS = BandSpec(low_max=1.0 / 24.0, mid_max=1.0 / 6.0)

FEATURE_NAMES = [
    # Band endpoint values (4)
    "low_val", "mid_val", "high_val", "res_val",
    # Band endpoint velocities c[t] - c[t-1] (4)
    "low_vel", "mid_vel", "high_vel", "res_vel",
    # Band endpoint accelerations (2)
    "low_acc", "mid_acc",
    # Band energy fractions (4)
    "low_efrac", "mid_efrac", "high_efrac", "res_efrac",
    # Spectral structure scalars (4)
    "trend_osc_ratio", "band_entropy", "spec_entropy", "dom_freq_norm",
    # Causal Hilbert features on B_mid (5)
    "mid_amp", "mid_cosphi", "mid_sinphi", "mid_inst_freq", "mid_z",
    # Causal Hilbert features on B_low (4)
    "low_amp", "low_cosphi", "low_sinphi", "low_z",
    # Extra edge summary (2)
    "mid_turn", "high_efrac_ratio",
]


class SlidingWindowSSD:
    """Batched PyTorch implementation of strictly causal Sliding-Window FastSSD."""

    def __init__(
        self,
        window: int = 128,
        embed_len: int = 32,
        max_components: int = 4,
        svd_rank: int = 10,
        n_power_iter: int = 2,
        energy_threshold: float = 0.05,
        mode_energy_frac: float = 0.95,
        boundary_mode: str = "hankel",
        bands: BandSpec = DEFAULT_BANDS,
        seed: int = 42,
        device: Optional[str] = None,
        dtype=None,
    ):
        if torch is None:
            raise ImportError(
                "PyTorch is required for SlidingWindowSSD. Install with: pip install torch"
            )
        if boundary_mode not in VALID_BOUNDARY_MODES:
            raise ValueError(
                f"Invalid boundary_mode {boundary_mode!r}. "
                f"Expected one of {VALID_BOUNDARY_MODES}."
            )
        if not (4 <= embed_len <= window // 2):
            raise ValueError(
                f"embed_len must be in [4, window // 2], got embed_len={embed_len}, window={window}."
            )

        self.W = int(window)
        self.L = int(embed_len)
        self.max_components = int(max_components)
        self.svd_rank = min(int(svd_rank), self.L)
        self.n_power_iter = int(n_power_iter)
        self.energy_threshold = float(energy_threshold)
        self.mode_energy_frac = float(mode_energy_frac)
        self.boundary_mode = boundary_mode
        self.bands = bands
        self.seed = int(seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.dtype = torch.float64 if dtype is None else dtype
        self.cdtype = torch.complex128 if self.dtype == torch.float64 else torch.complex64

        # Effective decomposition length N_eff
        self.N_eff = 2 * self.W if boundary_mode == "reflect" else self.W
        self.L_row = self.N_eff - self.L + 1
        self.L_col = self.L

        # Deterministic fixed test matrix Omega (seeded once; identical for every window)
        rng = np.random.RandomState(self.seed)
        k_rsvd = min(self.svd_rank + 4, self.L_col)
        omega_np = rng.randn(self.L_col, k_rsvd)
        self.Omega = torch.tensor(omega_np, device=self.device, dtype=self.dtype)
        self.k_rsvd = k_rsvd

        # Precompute Hann window & frequencies for PSD (on original length W)
        self.hann = torch.hann_window(self.W, periodic=False, device=self.device, dtype=self.dtype)
        self.freqs_W = torch.fft.rfftfreq(self.W, d=1.0, device=self.device, dtype=self.dtype)
        self.freqs_N = torch.fft.rfftfreq(self.N_eff, d=1.0, device=self.device, dtype=self.dtype)

        # Precompute exact analytic Hankel anti-diagonal averaging weights
        if self.boundary_mode == "hankel":
            n_conv = self.L_row + self.L_col - 1
            n_fft = 1 << (n_conv - 1).bit_length()
            idx = torch.arange(n_conv, device=self.device, dtype=self.dtype)
            l_min = float(min(self.L_row, self.L_col))
            w = torch.minimum(torch.minimum(idx + 1.0, float(n_conv) - idx), torch.full_like(idx, l_min))
            self.hankel_weights = w.clamp(min=1.0)
            self.n_fft_hankel_conv = n_fft
            self.n_fft_hankel_mv = 1 << (self.N_eff - 1).bit_length()
        else:
            self.hankel_weights = None
            self.n_fft_hankel_conv = 0
            self.n_fft_hankel_mv = 0

        # Precompute Hilbert multiplier for causal mirror-padded length 2*W
        N_h = 2 * self.W
        h_mult = torch.zeros(N_h, device=self.device, dtype=self.dtype)
        h_mult[0] = 1.0
        h_mult[1 : N_h // 2] = 2.0
        h_mult[N_h // 2] = 1.0
        self.hilbert_mult = h_mult

    # ------------------------------------------------------------------ FFT matvecs
    def _matvec_circ(self, v_fft: "torch.Tensor", X: "torch.Tensor") -> "torch.Tensor":
        """Y = M * X, where M is (B, N_eff, L) circular shifts of v."""
        B, L, k = X.shape
        X_pad = torch.zeros((B, self.N_eff, k), device=X.device, dtype=X.dtype)
        X_pad[:, :L, :] = X
        X_fft = torch.fft.fft(X_pad, dim=1)
        Y_fft = v_fft.unsqueeze(-1) * X_fft
        return torch.fft.ifft(Y_fft, dim=1).real

    def _rmatvec_circ(self, v_fft: "torch.Tensor", Y: "torch.Tensor") -> "torch.Tensor":
        """Z = M^T * Y."""
        Y_fft = torch.fft.fft(Y, dim=1)
        Z_fft = torch.conj(v_fft).unsqueeze(-1) * Y_fft
        return torch.fft.ifft(Z_fft, dim=1).real[:, : self.L, :]

    def _matvec_hankel(self, V_fft: "torch.Tensor", X: "torch.Tensor") -> "torch.Tensor":
        """Y = H * X, where H_ij = v[i+j] has shape (L_row, L_col)."""
        n_fft = self.n_fft_hankel_mv
        X_rev = torch.flip(X, dims=[1])
        X_fft = torch.fft.rfft(X_rev, n=n_fft, dim=1)
        Y_full = torch.fft.irfft(V_fft.unsqueeze(-1) * X_fft, n=n_fft, dim=1)
        start = self.L_col - 1
        return Y_full[:, start : start + self.L_row, :]

    def _rmatvec_hankel(self, V_fft: "torch.Tensor", Y: "torch.Tensor") -> "torch.Tensor":
        """Z = H^T * Y."""
        n_fft = self.n_fft_hankel_mv
        Y_rev = torch.flip(Y, dims=[1])
        Y_fft = torch.fft.rfft(Y_rev, n=n_fft, dim=1)
        Z_full = torch.fft.irfft(V_fft.unsqueeze(-1) * Y_fft, n=n_fft, dim=1)
        start = self.L_row - 1
        return Z_full[:, start : start + self.L_col, :]

    # ------------------------------------------------------------------ Batched rSVD
    def _batched_rsvd(
        self, matvec, rmatvec, B: int
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Deterministic fixed-seed batched randomized SVD."""
        Omega = self.Omega.unsqueeze(0).expand(B, -1, -1)
        Y = matvec(Omega)
        for _ in range(self.n_power_iter):
            Y = rmatvec(Y)
            Y = matvec(Y)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        BT = rmatvec(Q)
        U_hat, S, Vh_hat = torch.linalg.svd(BT, full_matrices=False)
        U = torch.bmm(Q, Vh_hat.transpose(-1, -2))
        Vt = U_hat.transpose(-1, -2)
        return U, S, Vt

    # ------------------------------------------------------------------ PSD & bandwidth
    def _psd_dom_and_bw(
        self, v_w: "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Compute Hann-windowed periodogram PSD, dominant freq, and 2/3-peak bandwidth."""
        vw = v_w * self.hann.unsqueeze(0)
        psd = torch.fft.rfft(vw, dim=-1).abs().pow(2)
        psd_nodc = psd.clone()
        psd_nodc[:, 0] = 0.0
        dom_idx = torch.argmax(psd_nodc, dim=-1)
        dom_freq = self.freqs_W[dom_idx]
        peak_val = psd_nodc.gather(1, dom_idx.unsqueeze(1)).squeeze(1)

        F = psd_nodc.shape[1]
        grid = torch.arange(F, device=v_w.device).unsqueeze(0)
        below = (grid > dom_idx.unsqueeze(1)) & (psd_nodc < (2.0 / 3.0) * peak_val.unsqueeze(1))
        has_below = below.any(dim=1)
        first_below = torch.where(has_below, below.float().argmax(dim=1), torch.full_like(dom_idx, F - 1))
        width = (self.freqs_W[first_below] - dom_freq).abs()
        df = 1.0 / self.W
        delta_f = torch.maximum(width * 2.5, torch.full_like(width, 1.5 * df))
        return psd_nodc, dom_freq, delta_f

    # ------------------------------------------------------------------ Vectorized reconstruction
    def _reconstruct_circ(
        self, U: "torch.Tensor", S: "torch.Tensor", Vt: "torch.Tensor", mask: "torch.Tensor"
    ) -> "torch.Tensor":
        """Vectorized single-IFFT circular diagonal averaging."""
        B, N, k = U.shape
        w_sk = (S * mask.to(S.dtype)).unsqueeze(1)
        Uw = U * w_sk
        V_pad = torch.zeros((B, k, N), device=U.device, dtype=U.dtype)
        V_pad[:, :, : self.L] = Vt
        FU = torch.fft.fft(Uw, dim=1)
        FV = torch.fft.fft(V_pad.transpose(1, 2), dim=1)
        prod = (FU * torch.conj(FV)).sum(dim=-1)
        return torch.fft.ifft(prod, dim=1).real / float(self.L)

    def _reconstruct_hankel(
        self, U: "torch.Tensor", S: "torch.Tensor", Vt: "torch.Tensor", mask: "torch.Tensor"
    ) -> "torch.Tensor":
        """Vectorized single-IFFT exact Hankel anti-diagonal averaging."""
        n_fft = self.n_fft_hankel_conv
        w_sk = (S * mask.to(S.dtype)).unsqueeze(1)
        Uw = U * w_sk
        FU = torch.fft.rfft(Uw, n=n_fft, dim=1)
        FV = torch.fft.rfft(Vt.transpose(1, 2), n=n_fft, dim=1)
        prod = (FU * FV).sum(dim=-1)
        recon = torch.fft.irfft(prod, n=n_fft, dim=1)[:, : self.N_eff]
        return recon / self.hankel_weights.unsqueeze(0)

    # ------------------------------------------------------------------ Full decomposition
    def decompose(
        self, windows: np.ndarray | "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Decompose a batch of causal windows ``(B, W)``.

        Returns:
          bands: ``(B, 4, W)`` tensor -> ``[B_low, B_mid, B_high, B_res]``
          dom_freq_init: ``(B,)`` initial dominant frequency in cycles/sample ``[0, 0.5]``
          spec_entropy: ``(B,)`` normalized spectral entropy of centered signal ``[0, 1]``
        """
        with torch.no_grad():
            if isinstance(windows, np.ndarray):
                X = torch.tensor(windows, device=self.device, dtype=self.dtype)
            else:
                X = windows.to(device=self.device, dtype=self.dtype)
            if X.ndim != 2 or X.shape[1] != self.W:
                raise ValueError(f"Expected windows of shape (B, {self.W}), got {tuple(X.shape)}.")

            B = X.shape[0]
            v0 = X - X.mean(dim=-1, keepdim=True)
            orig_energy = v0.pow(2).sum(dim=-1).clamp(min=1e-24)
            active = v0.pow(2).sum(dim=-1) > 1e-18

            psd0, dom_freq_init, _ = self._psd_dom_and_bw(v0)
            p_norm = psd0 / psd0.sum(dim=-1, keepdim=True).clamp(min=1e-24)
            spec_ent = (
                -(p_norm * torch.log(p_norm.clamp(min=1e-24))).sum(dim=-1)
                / math.log(max(2, psd0.shape[1] - 1))
            )

            if self.boundary_mode == "reflect":
                residual = torch.cat([v0, torch.flip(v0, dims=[-1])], dim=-1)
            else:
                residual = v0.clone()

            bands = torch.zeros((B, 4, self.W), device=self.device, dtype=self.dtype)
            res_ratio = torch.ones(B, device=self.device, dtype=self.dtype)

            for _ in range(self.max_components):
                still = active & (res_ratio > self.energy_threshold)
                if not still.any():
                    break

                v_iter = residual - residual.mean(dim=-1, keepdim=True)
                v_w = v_iter[:, : self.W]
                _, dom_freq, delta_f = self._psd_dom_and_bw(v_w)

                if self.boundary_mode == "hankel":
                    V_fft = torch.fft.rfft(v_iter, n=self.n_fft_hankel_mv, dim=-1)
                    U, S, Vt = self._batched_rsvd(
                        lambda Z: self._matvec_hankel(V_fft, Z),
                        lambda Z: self._rmatvec_hankel(V_fft, Z),
                        B,
                    )
                    U_fft_len = self.L_row
                else:
                    v_fft = torch.fft.fft(v_iter, dim=-1)
                    U, S, Vt = self._batched_rsvd(
                        lambda Z: self._matvec_circ(v_fft, Z),
                        lambda Z: self._rmatvec_circ(v_fft, Z),
                        B,
                    )
                    U_fft_len = self.N_eff

                s_sq = S.pow(2)
                tot_e = s_sq.sum(dim=-1, keepdim=True).clamp(min=1e-24)
                cum_e = torch.cumsum(s_sq, dim=-1)
                prev_cum = torch.cat(
                    [torch.zeros((B, 1), device=self.device, dtype=self.dtype), cum_e[:, :-1]],
                    dim=-1,
                )
                in_energy = prev_cum < self.mode_energy_frac * tot_e
                in_energy[:, 0] = True

                U_fft = torch.fft.rfft(U, dim=1).abs()
                U_fft[:, 0, :] = 0.0
                f_u = torch.fft.rfftfreq(U_fft_len, d=1.0, device=self.device, dtype=self.dtype)
                idx_u = torch.argmax(U_fft, dim=1)
                f_comp = f_u[idx_u]

                dev = (f_comp - dom_freq.unsqueeze(1)).abs()
                sel = in_energy & (dev <= delta_f.unsqueeze(1))
                no_match = ~sel.any(dim=-1)
                if no_match.any():
                    dev_masked = dev.masked_fill(~in_energy, 1e9)
                    best_i = torch.argmin(dev_masked, dim=-1)
                    fb = torch.zeros_like(sel)
                    fb.scatter_(1, best_i.unsqueeze(1), True)
                    sel = torch.where(no_match.unsqueeze(1), fb, sel)

                if self.boundary_mode == "hankel":
                    comp_full = self._reconstruct_hankel(U, S, Vt, sel)
                else:
                    comp_full = self._reconstruct_circ(U, S, Vt, sel)

                comp_full = comp_full * still.to(self.dtype).unsqueeze(-1)
                comp_w = comp_full[:, : self.W]
                residual = residual - comp_full

                # Project strictly by physical frequency band to avoid mode permutation
                b_low = dom_freq < self.bands.low_max
                b_mid = (dom_freq >= self.bands.low_max) & (dom_freq <= self.bands.mid_max)
                b_high = dom_freq > self.bands.mid_max
                bands[:, 0, :] += comp_w * (b_low & still).to(self.dtype).unsqueeze(-1)
                bands[:, 1, :] += comp_w * (b_mid & still).to(self.dtype).unsqueeze(-1)
                bands[:, 2, :] += comp_w * (b_high & still).to(self.dtype).unsqueeze(-1)

                res_ratio = residual[:, : self.W].pow(2).sum(dim=-1) / orig_energy

            bands[:, 3, :] = (
                (v0 - bands[:, 0, :] - bands[:, 1, :] - bands[:, 2, :])
                * active.to(self.dtype).unsqueeze(-1)
            )
            return bands, dom_freq_init, spec_ent

    # ------------------------------------------------------------------ Causal Hilbert
    def hilbert_edge(
        self, sig: "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Causal analytic signal at live edge ``t`` via mirror-padding past data only.

        Returns ``(amp_t, cos_phi_t, sin_phi_t, inst_freq_t, zscore_t)``.
        """
        s_pad = torch.cat([sig, torch.flip(sig, dims=[-1])], dim=-1)
        F_s = torch.fft.fft(s_pad, dim=-1)
        z = torch.fft.ifft(F_s * self.hilbert_mult.unsqueeze(0), dim=-1)
        z_t = z[:, self.W - 1]
        z_tm1 = z[:, self.W - 2]
        amp = z_t.abs()
        amp_safe = amp.clamp(min=1e-12)
        cosphi = z_t.real / amp_safe
        sinphi = z_t.imag / amp_safe
        phi_t = torch.angle(z_t)
        phi_tm1 = torch.angle(z_tm1)
        dphi = phi_t - phi_tm1
        dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
        inst_freq = dphi / (2.0 * math.pi)
        sd = sig.std(dim=-1).clamp(min=1e-12)
        zscore = sig[:, -1] / sd

        zero_band = amp < 1e-10
        cosphi = torch.where(zero_band, torch.zeros_like(cosphi), cosphi)
        sinphi = torch.where(zero_band, torch.zeros_like(sinphi), sinphi)
        inst_freq = torch.where(zero_band, torch.zeros_like(inst_freq), inst_freq)
        return amp, cosphi, sinphi, inst_freq, zscore

    # ------------------------------------------------------------------ Feature extraction
    def extract_features(
        self, windows: np.ndarray | "torch.Tensor", batch_size: int = 1024
    ) -> np.ndarray:
        """Extract 29 mode-invariant causal spectral features for ``(N, W)`` windows.

        Returns a float64 NumPy array of shape ``(N, len(FEATURE_NAMES))``.
        """
        with torch.no_grad():
            if isinstance(windows, torch.Tensor):
                X_all = windows.detach().cpu().numpy()
            else:
                X_all = np.asarray(windows, dtype=np.float64)
            N = X_all.shape[0]
            if N == 0:
                return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)

            out = np.zeros((N, len(FEATURE_NAMES)), dtype=np.float64)
            for i0 in range(0, N, batch_size):
                i1 = min(i0 + batch_size, N)
                xb = torch.tensor(X_all[i0:i1], device=self.device, dtype=self.dtype)
                bands, dom_freq, spec_ent = self.decompose(xb)

                v0 = xb - xb.mean(dim=-1, keepdim=True)
                tot_e = v0.pow(2).sum(dim=-1).clamp(min=1e-24)

                vals = bands[:, :, -1]
                vels = bands[:, :, -1] - bands[:, :, -2]
                acc_low = bands[:, 0, -1] - 2.0 * bands[:, 0, -2] + bands[:, 0, -3]
                acc_mid = bands[:, 1, -1] - 2.0 * bands[:, 1, -2] + bands[:, 1, -3]
                efracs = bands.pow(2).sum(dim=-1) / tot_e.unsqueeze(-1)

                trend_osc = (efracs[:, 0] / (efracs[:, 1] + efracs[:, 2] + 1e-6)).clamp(max=20.0)
                p_b = (efracs / efracs.sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-12)
                band_ent = -(p_b * torch.log(p_b)).sum(dim=-1) / math.log(4.0)

                mid_amp, mid_cos, mid_sin, mid_ifreq, mid_z = self.hilbert_edge(bands[:, 1, :])
                low_amp, low_cos, low_sin, _, low_z = self.hilbert_edge(bands[:, 0, :])

                v_mid_prev = bands[:, 1, -2] - bands[:, 1, -3]
                v_mid_curr = vels[:, 1]
                mid_turn = torch.where(
                    v_mid_curr * v_mid_prev < 0.0,
                    -torch.sign(v_mid_curr),
                    torch.zeros_like(v_mid_curr),
                )
                high_ratio = (efracs[:, 2] / (efracs[:, 1] + 1e-6)).clamp(max=20.0)

                feats = torch.cat(
                    [
                        vals,
                        vels,
                        torch.stack([acc_low, acc_mid], dim=-1),
                        efracs,
                        torch.stack([trend_osc, band_ent, spec_ent, dom_freq * 2.0], dim=-1),
                        torch.stack([mid_amp, mid_cos, mid_sin, mid_ifreq, mid_z], dim=-1),
                        torch.stack([low_amp, low_cos, low_sin, low_z], dim=-1),
                        torch.stack([mid_turn, high_ratio], dim=-1),
                    ],
                    dim=-1,
                )
                out[i0:i1] = feats.cpu().numpy()

            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def make_sliding_windows(x: np.ndarray, window: int) -> np.ndarray:
    """Create causal sliding windows of shape ``(len(x) - window + 1, window)``."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < window:
        return np.zeros((0, window), dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(x, window).copy()


def extract_series_features(
    series: np.ndarray,
    ssd: SlidingWindowSSD,
    batch_size: int = 1024,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a ``(len(series), len(FEATURE_NAMES))`` strictly causal feature array.

    Rows ``t < ssd.W - 1`` are zero-filled. If ``valid_mask`` is provided, only
    masked indices ``t >= ssd.W - 1`` are evaluated.
    """
    T = len(series)
    n_f = len(FEATURE_NAMES)
    out = np.zeros((T, n_f), dtype=np.float64)
    if T < ssd.W:
        return out
    wins = np.lib.stride_tricks.sliding_window_view(np.asarray(series, dtype=np.float64), ssd.W)
    if valid_mask is not None:
        idx = np.flatnonzero(valid_mask[ssd.W - 1 :])
        if len(idx) == 0:
            return out
        feats = ssd.extract_features(wins[idx], batch_size=batch_size)
        out[idx + ssd.W - 1] = feats
    else:
        feats = ssd.extract_features(wins, batch_size=batch_size)
        out[ssd.W - 1 :] = feats
    return out

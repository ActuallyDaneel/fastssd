"""Comprehensive verification & benchmark suite for FastSSD upgrades."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
from scipy.signal import fftconvolve

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from FastSSD import SSD
from FastSSD.fastssd import VALID_BOUNDARY_MODES
from ssd_optimized import SSD as LegacySSD


def _naive_reconstruct_circular(U, S, Vt, indices, N, l):
    recon = np.zeros(N, dtype=np.float64)
    for k in indices:
        u = U[:, k]
        v = Vt[k, :]
        s = S[k]
        v_padded = np.zeros(N, dtype=np.float64)
        v_padded[: len(v)] = v
        recon += np.fft.ifft(np.fft.fft(u) * np.conj(np.fft.fft(v_padded))).real * s
    return recon / l


def _naive_reconstruct_hankel(U, S, Vt, L_row, L_col, indices=None):
    if indices is None:
        indices = range(len(S))
    recon = np.zeros(L_row + L_col - 1, dtype=np.float64)
    for k in indices:
        recon += fftconvolve(U[:, k], Vt[k, :]) * S[k]
    weights = fftconvolve(np.ones(L_row), np.ones(L_col))
    return recon / weights


def test_legacy_parity():
    print("\n=== Test 1: Legacy Parity (boundary_mode='circular' vs ssd_optimized.py) ===")
    rng = np.random.RandomState(0)
    Fs = 100.0

    # Multi-sine
    t = np.arange(0, 10, 1 / Fs)
    s_multi = np.sin(2 * np.pi * 5 * t) + 0.6 * np.sin(2 * np.pi * 20 * t)
    # Trend + sine
    s_trend = 0.05 * np.arange(len(t)) + np.sin(2 * np.pi * 7 * t)
    # Noisy multi-sine
    s_noisy = s_multi + 0.2 * rng.randn(len(t))

    for name, sig, kw in [
        ("multi_sine", s_multi, dict(Fs=Fs, threshold=0.01, max_components=10)),
        ("trend_sine", s_trend, dict(Fs=Fs, threshold=0.02, max_components=10)),
        ("noisy_multi", s_noisy, dict(Fs=Fs, threshold=0.05, max_components=8, window_length=80)),
    ]:
        old = LegacySSD(**kw).fit(sig)
        new = SSD(**kw, boundary_mode="circular").fit(sig)
        assert old.shape == new.shape, f"{name}: shape mismatch {old.shape} vs {new.shape}"
        max_diff = float(np.max(np.abs(old - new)))
        print(f"  {name:14s}: shape={new.shape}, max|diff|={max_diff:.3e}")
        assert max_diff < 1e-10, f"{name}: max|diff|={max_diff} >= 1e-10"
    print("  PASS")


def test_vectorized_reconstruction():
    print("\n=== Test 2: Vectorized Single-IFFT Reconstruction Equivalence ===")
    rng = np.random.RandomState(123)
    ssd = SSD(Fs=100.0)

    for N, l in [(256, 32), (257, 35), (1000, 64), (50, 10)]:
        k = 20
        U = rng.randn(N, k)
        S = np.abs(rng.randn(k)) + 0.1
        Vt = rng.randn(k, l)
        indices = [0, 2, 5, 11, 16, 17, 19]

        c_naive = _naive_reconstruct_circular(U, S, Vt, indices, N, l)
        c_vec = ssd._reconstruct_component_circular(U, S, Vt, indices, N, l)
        err_c = float(np.max(np.abs(c_naive - c_vec)))
        assert err_c < 1e-12, f"circular N={N}, l={l}: err={err_c}"

        L_row = N - l + 1
        U_h = rng.randn(L_row, k)
        h_naive_all = _naive_reconstruct_hankel(U_h, S, Vt, L_row, l)
        h_vec_all = ssd._reconstruct_component_hankel(U_h, S, Vt, L_row, l)
        err_h_all = float(np.max(np.abs(h_naive_all - h_vec_all)))
        assert err_h_all < 1e-12, f"hankel all N={N}, l={l}: err={err_h_all}"

        h_naive_sel = _naive_reconstruct_hankel(U_h, S, Vt, L_row, l, indices=indices)
        h_vec_sel = ssd._reconstruct_component_hankel(U_h, S, Vt, L_row, l, indices=indices)
        err_h_sel = float(np.max(np.abs(h_naive_sel - h_vec_sel)))
        assert err_h_sel < 1e-12, f"hankel sel N={N}, l={l}: err={err_h_sel}"

        # Analytic weights check
        idx = np.arange(N)
        w_analytic = np.minimum(np.minimum(idx + 1, N - idx), min(L_row, l)).astype(np.float64)
        w_conv = fftconvolve(np.ones(L_row), np.ones(l))
        err_w = float(np.max(np.abs(w_analytic - w_conv)))
        assert err_w < 1e-12, f"weights N={N}, l={l}: err={err_w}"

        print(
            f"  N={N:4d}, l={l:2d}: circ_err={err_c:.2e}, "
            f"hankel_all={err_h_all:.2e}, hankel_sel={err_h_sel:.2e}, w_err={err_w:.2e}"
        )

    # Empty indices edge case
    assert np.all(ssd._reconstruct_component_circular(U, S, Vt, [], N, l) == 0.0)
    assert np.all(ssd._reconstruct_component_hankel(U_h, S, Vt, L_row, l, indices=[]) == 0.0)
    print("  PASS")


def _edge_rmse(est, truth, k=20):
    err = est - truth
    edge = np.concatenate([err[:k], err[-k:]])
    return float(np.sqrt(np.mean(edge**2)))


def _best_comp_match(comps, target):
    """Find best correlation/RMSE component or cumulative subset approximation."""
    # Single best correlated component
    best_rmse = np.inf
    for c in comps:
        rmse = float(np.sqrt(np.mean((c - target) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
    return best_rmse


def test_boundary_modes_and_arpack():
    print("\n=== Test 3: Boundary Modes, Accuracy, Edge Cases & ARPACK ===")
    Fs = 100.0
    rng = np.random.RandomState(7)

    # Constant / zero signal
    for mode in VALID_BOUNDARY_MODES:
        assert len(SSD(Fs=Fs, boundary_mode=mode).fit(np.full(200, 3.5))) == 0
        assert len(SSD(Fs=Fs, boundary_mode=mode).fit(np.array([]))) == 0

    # Invalid boundary_mode raises ValueError
    assert SSD(Fs=Fs).boundary_mode == "hankel"
    try:
        SSD(Fs=Fs, boundary_mode="invalid")
        raise AssertionError("Expected ValueError for invalid boundary_mode")
    except ValueError:
        pass

    # Standard signals convergence check
    t = np.arange(0, 10, 1 / Fs)
    s_periodic = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
    s_trend = 0.03 * np.arange(len(t)) + np.sin(2 * np.pi * 6 * t)
    s_noisy = s_periodic + (np.sqrt(np.mean(s_periodic**2)) / np.sqrt(10 ** (5 / 10))) * rng.randn(len(t))

    # Non-periodic jump-boundary signal (v[0] != v[-1])
    N_np = 603
    t_np = np.arange(N_np) / Fs
    c1 = np.cos(2 * np.pi * 3.37 * t_np + 0.4)
    c2 = 0.6 * np.sin(2 * np.pi * 11.73 * t_np + 1.1)
    s_jump = c1 + c2

    # FM chirp (non-stationary)
    t_ch = np.arange(800) / Fs
    f0, f1 = 2.0, 15.0
    phase = 2 * np.pi * (f0 * t_ch + 0.5 * (f1 - f0) * (t_ch**2) / t_ch[-1])
    s_chirp = np.sin(phase)

    # Prime length N = 2003
    t_p = np.arange(2003) / Fs
    s_prime = np.sin(2 * np.pi * 5 * t_p) + 0.5 * np.sin(2 * np.pi * 17 * t_p)

    print("  Convergence (residual energy ratio):")
    for name, sig, kw in [
        ("periodic", s_periodic, dict(Fs=Fs, threshold=0.01, max_components=15)),
        ("trend+osc", s_trend, dict(Fs=Fs, threshold=0.02, max_components=20)),
        ("noisy_5dB", s_noisy, dict(Fs=Fs, threshold=0.05, max_components=20, window_length=80)),
        ("prime_2003", s_prime, dict(Fs=Fs, threshold=0.02, max_components=20)),
    ]:
        v = sig - np.mean(sig)
        e0 = np.sum(v**2)
        ratios = {}
        for mode in VALID_BOUNDARY_MODES:
            comps = SSD(**kw, boundary_mode=mode).fit(sig)
            recon = np.sum(comps, axis=0)
            ratios[mode] = float(np.sum((v - recon) ** 2) / e0)
            assert np.all(np.isfinite(comps)), f"NaN/Inf in {name}/{mode}"
            assert ratios[mode] <= kw["threshold"] + 1e-6 or len(comps) == kw["max_components"]
        print(f"    {name:12s}: " + ", ".join(f"{m}={ratios[m]:.4f}" for m in VALID_BOUNDARY_MODES))

    # Boundary accuracy on jump signal & FM chirp
    jump_edge = {}
    chirp_edge = {}
    for mode in VALID_BOUNDARY_MODES:
        comps_j = SSD(Fs=Fs, threshold=0.01, max_components=6, window_length=60, boundary_mode=mode).fit(s_jump)
        # Match component closest to dominant c1 (or sum if split? compare full recon + edge of dominant)
        # Evaluate edge RMSE of the reconstructed signal with 2 components (low truncation error)
        recon_j = np.sum(comps_j, axis=0)
        v_j = s_jump - np.mean(s_jump)
        jump_edge[mode] = _edge_rmse(comps_j[0], c1 - np.mean(c1), k=20)
        j_total_edge = _edge_rmse(recon_j, v_j, k=20)

        comps_c = SSD(Fs=Fs, threshold=0.05, max_components=6, window_length=50, boundary_mode=mode).fit(s_chirp)
        recon_c = np.sum(comps_c, axis=0)
        v_c = s_chirp - np.mean(s_chirp)
        chirp_edge[mode] = _edge_rmse(recon_c, v_c, k=25)
        print(
            f"  [jump/chirp] {mode:8s}: jump_c1_edge_rmse={jump_edge[mode]:.4f}, "
            f"jump_tot_edge={j_total_edge:.4f} (n={len(comps_j)}), "
            f"chirp_edge_rmse={chirp_edge[mode]:.4f} (n={len(comps_c)})"
        )

    assert (
        jump_edge["reflect"] < jump_edge["circular"] or jump_edge["hankel"] < jump_edge["circular"]
    ), f"Expected reflect/hankel to beat circular on jump signal: {jump_edge}"

    # ARPACK solver compatibility on all 3 boundary modes
    print("  ARPACK solver check:")
    for mode in VALID_BOUNDARY_MODES:
        comps = SSD(Fs=Fs, threshold=0.05, max_components=5, window_length=50, svd_solver="arpack", boundary_mode=mode).fit(s_jump)
        assert len(comps) > 0 and comps.shape[1] == len(s_jump)
        assert np.all(np.isfinite(comps))
        print(f"    arpack [{mode:8s}]: shape={comps.shape} OK")

    print("  PASS")


def test_dependency_isolation():
    print("\n=== Test 4: Core Dependency Isolation (no torch) ===")
    code = (
        "import sys; "
        f"sys.path.insert(0, {REPO_ROOT!r}); "
        "import FastSSD; from FastSSD import SSD; from FastSSD.fastssd import SSD as SSD2; "
        "assert 'torch' not in sys.modules, 'torch was unexpectedly imported!'; "
        "print('  torch in sys.modules:', 'torch' in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    print(proc.stdout.strip())
    print("  PASS")


def test_speed_benchmark():
    print("\n=== Test 5: Speed Benchmark (Legacy vs Upgraded) ===")
    rng = np.random.RandomState(42)
    Fs = 1000.0
    for N in (20_000, 50_000):
        t = np.arange(N) / Fs
        sig = np.sin(2 * np.pi * 25 * t) + 0.5 * np.sin(2 * np.pi * 80 * t) + 0.25 * rng.randn(N)
        kw = dict(Fs=Fs, window_length=100, max_components=5, threshold=0.001)

        # Warmup small call
        _ = LegacySSD(**kw).fit(sig[:2000])
        _ = SSD(**kw, boundary_mode="circular").fit(sig[:2000])

        t0 = time.perf_counter()
        old = LegacySSD(**kw).fit(sig)
        t_old = time.perf_counter() - t0

        timings = {}
        for mode in ("circular", "reflect", "hankel"):
            t0 = time.perf_counter()
            new = SSD(**kw, boundary_mode=mode).fit(sig)
            timings[mode] = time.perf_counter() - t0
            if mode == "circular":
                diff = float(np.max(np.abs(old - new)))
                assert diff < 1e-10, f"N={N} parity diff={diff}"

        print(
            f"  N={N:6d}: legacy={t_old:.3f}s | "
            f"circ={timings['circular']:.3f}s ({t_old / timings['circular']:.2f}x) | "
            f"reflect={timings['reflect']:.3f}s ({t_old / timings['reflect']:.2f}x) | "
            f"hankel={timings['hankel']:.3f}s ({t_old / timings['hankel']:.2f}x)"
        )
    print("  PASS")


def test_streaming_module():
    print("\n=== Test 6: SlidingWindowSSD (streaming.py) ===")
    from FastSSD.streaming import (
        BandSpec,
        FEATURE_NAMES,
        SlidingWindowSSD,
        extract_series_features,
        make_sliding_windows,
    )
    import torch

    # BandSpec.from_hz validation
    bs = BandSpec.from_hz(fs=100.0, low_max_hz=2.0, mid_max_hz=10.0)
    assert abs(bs.low_max - 0.02) < 1e-12 and abs(bs.mid_max - 0.10) < 1e-12
    for bad in [(100.0, 0.0, 10.0), (100.0, 20.0, 10.0), (100.0, 5.0, 60.0), (0.0, 1.0, 5.0)]:
        try:
            BandSpec.from_hz(*bad)
            raise AssertionError(f"Expected ValueError for BandSpec.from_hz{bad}")
        except ValueError:
            pass

    rng = np.random.RandomState(42)
    T_full = 220
    T_cut = 180
    W = 128
    L = 32
    t = np.arange(T_full, dtype=np.float64)
    x_full = np.sin(2 * np.pi * t / 20.0) + 0.5 * np.sin(2 * np.pi * t / 7.0) + 0.2 * rng.randn(T_full)
    x_cut = x_full[:T_cut]

    # Zero-lookahead truncation test on CPU fp64 for all 3 modes
    assert SlidingWindowSSD(device="cpu").boundary_mode == "hankel"
    for mode in VALID_BOUNDARY_MODES:
        ssd = SlidingWindowSSD(window=W, embed_len=L, boundary_mode=mode, device="cpu", dtype=torch.float64)
        f_full = extract_series_features(x_full, ssd, batch_size=32)
        f_cut = extract_series_features(x_cut, ssd, batch_size=32)
        assert f_full.shape == (T_full, len(FEATURE_NAMES))
        max_diff = float(np.max(np.abs(f_full[:T_cut] - f_cut)))
        print(f"  Zero-lookahead [{mode:8s}]: max|full - trunc| = {max_diff:.2e}")
        assert max_diff < 1e-12, f"Lookahead detected in {mode}: {max_diff}"

    # Live-edge boundary ablation on noisy sine + FM chirp
    n_win = 120
    t_w = np.arange(W, dtype=np.float64)
    clean_s = np.sin(2 * np.pi * t_w / 17.3 + 0.7)
    wins_s = np.stack([clean_s + 0.3 * rng.randn(W) for _ in range(n_win)], axis=0)

    f0, f1 = 1.0 / 32.0, 1.0 / 7.5
    phi = 2 * np.pi * (f0 * t_w + 0.5 * (f1 - f0) * (t_w**2) / (W - 1))
    clean_c = np.sin(phi)
    wins_c = np.stack([clean_c + 0.2 * rng.randn(W) for _ in range(n_win)], axis=0)

    edge_s = {}
    edge_c = {}
    for mode in VALID_BOUNDARY_MODES:
        ssd = SlidingWindowSSD(window=W, embed_len=L, boundary_mode=mode, device="cpu", dtype=torch.float64)
        bs_s, _, _ = ssd.decompose(wins_s)
        rec_s = bs_s[:, :3, :].sum(dim=1).cpu().numpy()
        edge_s[mode] = float(np.sqrt(np.mean((rec_s[:, -8:] - clean_s[-8:]) ** 2)))

        bs_c, _, _ = ssd.decompose(wins_c)
        rec_c = bs_c[:, :3, :].sum(dim=1).cpu().numpy()
        edge_c[mode] = float(np.sqrt(np.mean((rec_c[:, -8:] - clean_c[-8:]) ** 2)))
        print(f"  Live-edge [{mode:8s}]: sine_edge_rmse={edge_s[mode]:.4f}, chirp_edge_rmse={edge_c[mode]:.4f}")

    assert edge_s["reflect"] < edge_s["circular"] or edge_s["hankel"] < edge_s["circular"]
    assert edge_c["reflect"] < edge_c["circular"] or edge_c["hankel"] < edge_c["circular"]

    # Throughput check (CUDA if available, else CPU)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wins_bench = make_sliding_windows(np.random.randn(2048 + W - 1), W)
    for mode in ("reflect", "hankel"):
        ssd = SlidingWindowSSD(window=W, embed_len=L, boundary_mode=mode, device=dev, dtype=torch.float32)
        _ = ssd.extract_features(wins_bench[:128], batch_size=128)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = ssd.extract_features(wins_bench, batch_size=512)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        assert feats.shape == (len(wins_bench), len(FEATURE_NAMES))
        assert np.all(np.isfinite(feats))
        print(f"  Throughput [{dev}/{mode:7s}/fp32]: {len(wins_bench) / dt:,.0f} win/s ({dt:.3f}s for {len(wins_bench)} wins)")

    print("  PASS")


if __name__ == "__main__":
    test_legacy_parity()
    test_vectorized_reconstruction()
    test_boundary_modes_and_arpack()
    test_dependency_isolation()
    test_speed_benchmark()
    test_streaming_module()
    print("\nALL TESTS PASSED")

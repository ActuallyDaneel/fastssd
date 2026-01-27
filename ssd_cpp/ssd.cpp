#include "ssd.hpp"
#include <algorithm>
#include <numeric>
#include <random>
#include <iomanip>
#include <iostream>
#include <chrono>
#include <cstring>
#include "fftw3.h"

// ==========================================
// FFT Implementation (FFTW Wrapper)
// ==========================================



ComplexVector SSD::rfft(const Vector& a, int n_padded) {
    int n = a.size();
    int p = 1;
    if(n_padded != -1) {
        p = n_padded;
    } else {
        while (p < n) p <<= 1;
    }
    
    fftw_complex* in = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * p);
    fftw_complex* out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * p);
    
    for(int i=0; i<p; ++i) {
        in[i][0] = (i < n) ? a[i] : 0.0;
        in[i][1] = 0.0;
    }
    
    fftw_plan plan = fftw_plan_dft_1d(p, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(plan);
    
    ComplexVector res(p);
    for(int i=0; i<p; ++i) {
        res[i] = std::complex<double>(out[i][0], out[i][1]);
    }
    
    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);
    
    return res;
}

Vector SSD::irfft(const ComplexVector& a, int n) {
    int p = a.size();
    
    fftw_complex* in = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * p);
    fftw_complex* out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * p);
    
    for(int i=0; i<p; ++i) {
        in[i][0] = a[i].real();
        in[i][1] = a[i].imag();
    }
    
    fftw_plan plan = fftw_plan_dft_1d(p, in, out, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(plan);
    
    Vector res(n);
    for(int i=0; i<n; ++i) {
        res[i] = out[i][0] / p;
    }
    
    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);
    
    return res;
}

// ==========================================
// Matrix Utils
// ==========================================

Matrix SSD::mat_mul(const Matrix& A, const Matrix& B) {
    int m = A.size();
    int n = A[0].size();
    int p = B[0].size();
    Matrix C(m, Vector(p, 0.0));
    
    for(int i=0; i<m; ++i) {
        for(int k=0; k<n; ++k) {
            double val = A[i][k];
            if(std::abs(val) > 1e-12) {
                for(int j=0; j<p; ++j) {
                    C[i][j] += val * B[k][j];
                }
            }
        }
    }
    return C;
}

Matrix SSD::transpose(const Matrix& A) {
    int m = A.size();
    int n = A[0].size();
    Matrix T(n, Vector(m));
    for(int i=0; i<m; ++i)
        for(int j=0; j<n; ++j)
            T[j][i] = A[i][j];
    return T;
}

Matrix SSD::qr_economic(const Matrix& A) {
    int m = A.size();
    int n = A[0].size();
    Matrix Q(m, Vector(n));
    
    Q = A;
    
    for(int i=0; i<n; ++i) {
        double norm = 0;
        for(int k=0; k<m; ++k) norm += Q[k][i] * Q[k][i];
        norm = sqrt(norm);
        
        if(norm > 1e-12) {
            for(int k=0; k<m; ++k) Q[k][i] /= norm;
        }
        
        for(int j=i+1; j<n; ++j) {
            double dot = 0;
            for(int k=0; k<m; ++k) dot += Q[k][i] * Q[k][j];
            for(int k=0; k<m; ++k) Q[k][j] -= dot * Q[k][i];
        }
    }
    return Q;
}

void SSD::svd_small(const Matrix& A, Matrix& U, Vector& S, Matrix& Vt) {
    int m = A.size();
    int n = A[0].size();
    
    Matrix C(n, Vector(n, 0.0));
    for(int i=0; i<n; ++i) {
        for(int j=i; j<n; ++j) {
            double sum = 0;
            for(int k=0; k<m; ++k) sum += A[k][i] * A[k][j];
            C[i][j] = sum;
            C[j][i] = sum;
        }
    }
    
    Matrix V(n, Vector(n, 0.0));
    for(int i=0; i<n; ++i) V[i][i] = 1.0;
    
    int max_iter = 100;
    for(int iter=0; iter<max_iter; ++iter) {
        double max_off_diag = 0.0;
        int p = 0, q = 0;
        for(int i=0; i<n; ++i) {
            for(int j=i+1; j<n; ++j) {
                if(std::abs(C[i][j]) > max_off_diag) {
                    max_off_diag = std::abs(C[i][j]);
                    p = i; q = j;
                }
            }
        }
        
        if(max_off_diag < 1e-15) break;
        
        double theta = 0.5 * atan2(2*C[p][q], C[p][p] - C[q][q]);
        double c = cos(theta);
        double s = sin(theta);
        
        for(int i=0; i<n; ++i) {
            double vip = V[i][p];
            double viq = V[i][q];
            V[i][p] = c*vip - s*viq;
            V[i][q] = s*vip + c*viq;
        }
        
        double cpp = C[p][p];
        double cqq = C[q][q];
        double cpq = C[p][q];
        
        C[p][p] = c*c*cpp - 2*s*c*cpq + s*s*cqq;
        C[q][q] = s*s*cpp + 2*s*c*cpq + c*c*cqq;
        C[p][q] = 0;
        C[q][p] = 0;
        
        for(int i=0; i<n; ++i) {
            if(i != p && i != q) {
                double cip = C[i][p];
                double ciq = C[i][q];
                C[i][p] = c*cip - s*ciq;
                C[p][i] = C[i][p];
                C[i][q] = s*cip + c*ciq;
                C[q][i] = C[i][q];
            }
        }
    }
    
    S.resize(n);
    std::vector<std::pair<double, int>> s_indices(n);
    for(int i=0; i<n; ++i) {
        S[i] = sqrt(std::max(0.0, C[i][i]));
        s_indices[i] = {S[i], i};
    }
    
    std::sort(s_indices.rbegin(), s_indices.rend());
    
    Vector S_sorted(n);
    Matrix V_sorted(n, Vector(n));
    
    for(int i=0; i<n; ++i) {
        S_sorted[i] = s_indices[i].first;
        int orig_idx = s_indices[i].second;
        for(int j=0; j<n; ++j) V_sorted[j][i] = V[j][orig_idx];
    }
    
    S = S_sorted;
    V = V_sorted;
    
    Vt = transpose(V);
    
    U = Matrix(m, Vector(n));
    for(int i=0; i<n; ++i) {
        if(S[i] > 1e-12) {
            for(int k=0; k<m; ++k) {
                double val = 0;
                for(int j=0; j<n; ++j) val += A[k][j] * V[j][i];
                U[k][i] = val / S[i];
            }
        }
    }
}

// ==========================================
// SSD Implementation
// ==========================================

SSD::SSD(double Fs, double threshold, int max_components, int window_length, int svd_rank_limit)
    : Fs(Fs), threshold(threshold), max_components(50), window_length(window_length), svd_rank_limit(svd_rank_limit) {}

std::vector<Vector> SSD::fit(const Vector& signal) {
    int N = signal.size();
    
    double mean = std::accumulate(signal.begin(), signal.end(), 0.0) / N;
    Vector v(N);
    for(int i=0; i<N; ++i) v[i] = signal[i] - mean;
    
    components.clear();
    Vector residual = v;
    double original_energy = 0;
    for(double x : v) original_energy += x*x;
    
    double residual_energy_ratio = 1.0;
    
    int L_est = window_length;
    if(window_length == -1) {
        L_est = estimate_window_length(v);
    }
    
    int k = 0;
    while(residual_energy_ratio > threshold && k < max_components) {
        k++;
        Vector v_iter = residual;
        double mean_iter = std::accumulate(v_iter.begin(), v_iter.end(), 0.0) / N;
        for(double& x : v_iter) x -= mean_iter;
        
        auto [freqs, psd] = compute_psd(v_iter);
        int dom_freq_idx = 0;
        double max_psd = -1;
        for(int i=0; i<psd.size(); ++i) {
            if(psd[i] > max_psd) {
                max_psd = psd[i];
                dom_freq_idx = i;
            }
        }
        double dom_freq = freqs[dom_freq_idx];
        
        Vector component;
        
        // Trend Detection: Relaxed condition (index <= 1)
        if(dom_freq_idx <= 1) {
            int l = N / 3;
            int L_row = N - l + 1;
            int L_col = l;
            
            auto matvec = [&](const Matrix& X) { return matvec_hankel_fft(v_iter, X); };
            auto rmatvec = [&](const Matrix& Y) { return rmatvec_hankel_fft(v_iter, Y); };
            
            int k_trend = 5;
            Matrix U, Vt;
            Vector S;
            randomized_svd_generic(matvec, rmatvec, k_trend, L_col, 5, U, S, Vt);
            
            component = reconstruct_component_hankel(U, S, Vt, L_row, L_col);
        } else {
            auto t0 = std::chrono::high_resolution_clock::now();
            double delta_f = gauss_fit(freqs, psd, dom_freq_idx);
            auto t1 = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> d_gauss = t1 - t0;
            
            int l = L_est;
            if(window_length != -1) l = window_length;
            else {
                 l = (int)(Fs / dom_freq * 1.2);
                 if(l <= 2 || l > N/3) l = N/3;
            }
            if(l > N/2) l = N/2;
            if(l < 4) l = 4;
            
            // FFT-based Circular Matrix Ops
            int p = N; // Use N for true circular convolution
            // while(p < N + l) p <<= 1; // Removed power of 2 padding
            
            // Pre-allocate FFTW resources and working buffers
            fftw_complex* fft_in = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * p);
            fftw_complex* fft_out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * p);
            fftw_plan plan_fwd = fftw_plan_dft_1d(p, fft_in, fft_out, FFTW_FORWARD, FFTW_ESTIMATE);
            fftw_plan plan_bwd = fftw_plan_dft_1d(p, fft_in, fft_out, FFTW_BACKWARD, FFTW_ESTIMATE);
            
            // Working buffers to avoid allocation in loops
            ComplexVector temp_fft_res(p);
            Vector temp_vec_res(p);
            
            auto rfft_fast_inplace = [&](const Vector& a, ComplexVector& out) {
                int n = a.size();
                for(int i=0; i<n; ++i) {
                    fft_in[i][0] = a[i];
                    fft_in[i][1] = 0.0;
                }
                // Zero padding
                if (n < p) {
                    memset(fft_in + n, 0, (p - n) * sizeof(fftw_complex));
                }
                fftw_execute(plan_fwd);
                for(int i=0; i<p; ++i) out[i] = std::complex<double>(fft_out[i][0], fft_out[i][1]);
            };
            
            auto irfft_fast_inplace = [&](const ComplexVector& a, Vector& out) {
                for(int i=0; i<p; ++i) {
                    fft_in[i][0] = a[i].real();
                    fft_in[i][1] = a[i].imag();
                }
                fftw_execute(plan_bwd);
                double scale = 1.0 / p;
                for(int i=0; i<p; ++i) out[i] = fft_out[i][0] * scale;
            };

            // Compute v_fft once
            ComplexVector v_fft(p);
            rfft_fast_inplace(v_iter, v_fft);
            
            auto matvec_fft = [&](const Matrix& X) {
                int k_in = X[0].size();
                Matrix Y(N, Vector(k_in));
                
                for(int j=0; j<k_in; ++j) {
                    Vector x_col(l);
                    for(int i=0; i<l; ++i) x_col[i] = X[i][j];

                    rfft_fast_inplace(x_col, temp_fft_res);
                    
                    for(int i=0; i<p; ++i) temp_fft_res[i] *= v_fft[i];
                    
                    irfft_fast_inplace(temp_fft_res, temp_vec_res);
                    
                    for(int i=0; i<N; ++i) {
                        Y[i][j] = temp_vec_res[i]; // Direct copy, no wrap
                    }
                }
                return Y;
            };
            
            auto rmatvec_fft = [&](const Matrix& Y) {
                int k_in = Y[0].size();
                Matrix Z(l, Vector(k_in));
                
                for(int j=0; j<k_in; ++j) {
                    Vector y_col(N);
                    for(int i=0; i<N; ++i) y_col[i] = Y[i][j];
                    
                    rfft_fast_inplace(y_col, temp_fft_res);
                    
                    for(int i=0; i<p; ++i) temp_fft_res[i] *= std::conj(v_fft[i]);
                    
                    irfft_fast_inplace(temp_fft_res, temp_vec_res);
                    
                    for(int i=0; i<l; ++i) {
                        Z[i][j] = temp_vec_res[i]; // Direct copy
                    }
                }
                return Z;
            };
            
            int k_pre = std::min(l, svd_rank_limit);
            int k_rsvd = std::min(l, k_pre + 5);
            
            Matrix U, Vt;
            Vector S;
            
            // Reduced power iterations from 5 to 2 for speed
            randomized_svd_generic(matvec_fft, rmatvec_fft, k_rsvd, l, 2, U, S, Vt);
            
            double total_energy = 0;
            for(double s : S) total_energy += s*s;
            double cum_energy = 0;
            int k_cutoff = 1;
            for(int i=0; i<S.size(); ++i) {
                cum_energy += S[i]*S[i];
                if(cum_energy >= 0.95 * total_energy) {
                    k_cutoff = i + 1;
                    break;
                }
            }
            
            double f_min = dom_freq - delta_f;
            double f_max = dom_freq + delta_f;
            std::vector<int> selected_indices;
            
            for(int i=0; i<k_cutoff; ++i) {
                Vector u_col(N);
                for(int r=0; r<N; ++r) u_col[r] = U[r][i];
                
                rfft_fast_inplace(u_col, temp_fft_res);
                double max_mag = -1;
                int idx_max = 0;
                int n_fft = temp_fft_res.size();
                for(int f=0; f<n_fft/2; ++f) {
                    double mag = std::abs(temp_fft_res[f]);
                    if(mag > max_mag) {
                        max_mag = mag;
                        idx_max = f;
                    }
                }
                double f_dom_comp = idx_max * Fs / n_fft;
                
                if(f_dom_comp > f_min && f_dom_comp < f_max) {
                    selected_indices.push_back(i);
                }
            }
            
            if(selected_indices.empty()) {
                selected_indices.push_back(0);
            }
            
            // Direct reconstruction
            component.assign(N, 0.0);
            for(int idx : selected_indices) {
                for(int t=0; t<N; ++t) {
                    double sum = 0;
                    // sum_{i-j=t} u_i v_j
                    // j goes 0..l-1. i = (j+t)%N.
                    for(int j=0; j<l; ++j) {
                        int i = (j + t) % N;
                        sum += U[i][idx] * Vt[idx][j];
                    }
                    component[t] += sum * S[idx];
                }
            }
            for(int i=0; i<N; ++i) component[i] /= l;
            
            fftw_destroy_plan(plan_fwd);
            fftw_destroy_plan(plan_bwd);
            fftw_free(fft_in);
            fftw_free(fft_out);
        }
        
        for(int i=0; i<N; ++i) residual[i] -= component[i];
        components.push_back(component);
        
        double current_energy = 0;
        for(double x : residual) current_energy += x*x;
        residual_energy_ratio = current_energy / original_energy;
    }
    
    return components;
}

std::vector<Vector> SSD::fit_overlapping(const Vector& signal, int window_size, double overlap) {
    int N = signal.size();
    int step = window_size * (1.0 - overlap);
    if(step <= 0) step = 1;
    
    std::vector<Vector> stitched_components;
    Vector weight_sum(N, 0.0);
    
    int ramp_len = window_size * overlap / 2;
    Vector window_func(window_size);
    for(int i=0; i<window_size; ++i) {
        if(i < ramp_len) {
            window_func[i] = (double)i / ramp_len;
        } else if(i >= window_size - ramp_len) {
            window_func[i] = (double)(window_size - 1 - i) / ramp_len;
        } else {
            window_func[i] = 1.0;
        }
    }
    
    int current_pos = 0;
    
    while(current_pos < N) {
        int actual_len = std::min(window_size, N - current_pos);
        
        Vector window_segment(window_size, 0.0);
        for(int i=0; i<actual_len; ++i) window_segment[i] = signal[current_pos + i];
        
        std::vector<Vector> window_comps = this->fit(window_segment);
        
        if(window_comps.size() > stitched_components.size()) {
            stitched_components.resize(window_comps.size(), Vector(N, 0.0));
        }
        
        for(size_t c=0; c<window_comps.size(); ++c) {
            for(int i=0; i<actual_len; ++i) {
                int global_idx = current_pos + i;
                stitched_components[c][global_idx] += window_comps[c][i] * window_func[i];
            }
        }
        
        for(int i=0; i<actual_len; ++i) {
            int global_idx = current_pos + i;
            weight_sum[global_idx] += window_func[i];
        }
        
        current_pos += step;
        
        if(current_pos >= N) break;
    }
    
    for(size_t c=0; c<stitched_components.size(); ++c) {
        for(int i=0; i<N; ++i) {
            if(weight_sum[i] > 1e-6) {
                stitched_components[c][i] /= weight_sum[i];
            }
        }
    }
    
    return stitched_components;
}

// ==========================================
// Helpers
// ==========================================

std::pair<Vector, Vector> SSD::compute_psd(const Vector& signal) {
    int N = signal.size();
    Vector windowed_signal = signal;
    for(int i=0; i<N; ++i) {
        double w = 0.5 * (1.0 - cos(2.0 * PI * i / (N - 1)));
        windowed_signal[i] *= w;
    }
    
    ComplexVector sig_fft = rfft(windowed_signal);
    int p = sig_fft.size();
    
    Vector psd(p/2 + 1);
    Vector freqs(p/2 + 1);
    
    for(int i=0; i<=p/2; ++i) {
        double mag = std::abs(sig_fft[i]);
        psd[i] = (mag * mag) / N;
        freqs[i] = i * Fs / p;
    }
    return {freqs, psd};
}

int SSD::estimate_window_length(const Vector& signal) {
    auto [freqs, psd] = compute_psd(signal);
    int idx_max = 1;
    double max_val = -1;
    for(int i=1; i<psd.size(); ++i) {
        if(psd[i] > max_val) {
            max_val = psd[i];
            idx_max = i;
        }
    }
    double f_max = freqs[idx_max];
    if(f_max <= 1e-5) f_max = 1e-5;
    
    int L = (int)(3.0 * Fs / f_max);
    int N = signal.size();
    if(L > N/2) L = N/2;
    if(L < 4) L = 4;
    return L;
}

double SSD::gauss_fit(const Vector& freqs, const Vector& psd, int dom_freq_idx) {
    double peak = psd[dom_freq_idx];
    double target = 2.0/3.0 * peak;
    int idx_right = dom_freq_idx;
    for(int i=dom_freq_idx; i<psd.size(); ++i) {
        if(psd[i] < target) {
            idx_right = i;
            break;
        }
    }
    double width = std::abs(freqs[idx_right] - freqs[dom_freq_idx]);
    return width * 2.5;
}

void SSD::randomized_svd_generic(
    std::function<Matrix(const Matrix&)> matvec,
    std::function<Matrix(const Matrix&)> rmatvec,
    int k, int l_col, int n_iter,
    Matrix& U, Vector& S, Matrix& Vt
) {
    std::default_random_engine generator;
    std::normal_distribution<double> distribution(0.0, 1.0);
    
    Matrix Omega(l_col, Vector(k));
    for(int i=0; i<l_col; ++i)
        for(int j=0; j<k; ++j)
            Omega[i][j] = distribution(generator);
            
    Matrix Y = matvec(Omega);
    
    for(int i=0; i<n_iter; ++i) {
        Y = rmatvec(Y);
        Y = matvec(Y);
    }
    
    Matrix Q = qr_economic(Y);
    Matrix BT = rmatvec(Q);
    
    Matrix U_hat, Vt_hat;
    svd_small(BT, U_hat, S, Vt_hat);
    
    Matrix Vt_hat_T = transpose(Vt_hat);
    U = mat_mul(Q, Vt_hat_T);
    Vt = transpose(U_hat);
}

// ==========================================
// Implicit Ops (Hankel only, Circular replaced by direct)
// ==========================================

Matrix SSD::matvec_hankel_fft(const Vector& v, const Matrix& X) {
    int L_col = X.size();
    int k = X[0].size();
    int N = v.size();
    int L_row = N - L_col + 1;
    
    int p = 1;
    while(p < N) p <<= 1;
    
    ComplexVector V_fft = rfft(v, p);
    
    Matrix Y(L_row, Vector(k));
    
    for(int j=0; j<k; ++j) {
        Vector x_col(L_col);
        for(int i=0; i<L_col; ++i) x_col[i] = X[L_col - 1 - i][j];
        
        ComplexVector X_fft = rfft(x_col, p);
        for(int i=0; i<p; ++i) X_fft[i] *= V_fft[i];
        
        Vector y_full = irfft(X_fft, p);
        
        for(int i=0; i<L_row; ++i) {
            Y[i][j] = y_full[L_col - 1 + i];
        }
    }
    return Y;
}

Matrix SSD::rmatvec_hankel_fft(const Vector& v, const Matrix& Y) {
    int L_row = Y.size();
    int k = Y[0].size();
    int N = v.size();
    int L_col = N - L_row + 1;
    
    int p = 1;
    while(p < N) p <<= 1;
    ComplexVector V_fft = rfft(v, p);
    
    Matrix Z(L_col, Vector(k));
    
    for(int j=0; j<k; ++j) {
        Vector y_col(L_row);
        for(int i=0; i<L_row; ++i) y_col[i] = Y[L_row - 1 - i][j];
        
        ComplexVector Y_fft = rfft(y_col, p);
        for(int i=0; i<p; ++i) Y_fft[i] *= V_fft[i];
        
        Vector z_full = irfft(Y_fft, p);
        
        for(int i=0; i<L_col; ++i) {
            Z[i][j] = z_full[L_row - 1 + i];
        }
    }
    return Z;
}

// Circular Matrix Ops using FFT
// M is N x l. M_ij = v[(i-j)%N].
// Y = M * X. Y_ij = sum_m v[(i-m)%N] * X_mj.
// This is circular convolution of v and column of X.
Matrix SSD::matvec_m_fft(const ComplexVector& v_fft, const Matrix& X, int N) {
    return Matrix(); // Placeholder, implemented in fit lambda
}

Matrix SSD::rmatvec_m_fft(const ComplexVector& v_fft, const Matrix& Y, int l) {
    return Matrix(); // Placeholder
}

Vector SSD::reconstruct_component_hankel(const Matrix& U, const Vector& S, const Matrix& Vt, int L_row, int L_col) {
    int n_comp = S.size();
    int N = L_row + L_col - 1;
    Vector recon(N, 0.0);
    Vector weights(N, 0.0);
    
    for(int i=0; i<L_row; ++i) {
        for(int j=0; j<L_col; ++j) {
            weights[i+j] += 1.0;
        }
    }
    
    for(int k=0; k<n_comp; ++k) {
        Vector u(L_row);
        for(int i=0; i<L_row; ++i) u[i] = U[i][k];
        
        Vector v(L_col);
        for(int i=0; i<L_col; ++i) v[i] = Vt[k][i];
        
        int p = 1;
        while(p < N) p <<= 1;
        
        ComplexVector U_fft = rfft(u, p);
        ComplexVector V_fft = rfft(v, p);
        for(int i=0; i<p; ++i) U_fft[i] *= V_fft[i];
        
        Vector conv = irfft(U_fft, p);
        
        for(int i=0; i<N; ++i) recon[i] += conv[i] * S[k];
    }
    
    for(int i=0; i<N; ++i) recon[i] /= weights[i];
    return recon;
}

Vector SSD::reconstruct_component_circular(const Matrix& U, const Vector& S, const Matrix& Vt, const std::vector<int>& indices, int N, int l) {
    // Replaced by direct implementation inside fit
    return Vector();
}

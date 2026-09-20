#ifndef SSD_HPP
#define SSD_HPP

#include <vector>
#include <string>
#include <complex>
#include <cmath>
#include <iostream>
#include <functional>

// Constants
const double PI = 3.14159265358979323846;

// Typedefs
using Vector = std::vector<double>;
using ComplexVector = std::vector<std::complex<double>>;
using Matrix = std::vector<std::vector<double>>;

class SSD {
public:
    SSD(double Fs, double threshold = 0.01, int max_components = 1000, int window_length = -1, int svd_rank_limit = 50);

    // Main method to decompose signal
    std::vector<Vector> fit(const Vector& signal);
    
    // Overlapping windows processing
    // signal: input signal
    // window_size: size of each processing window (e.g. 3000)
    // overlap: overlap ratio (e.g. 0.5 for 50%)
    std::vector<Vector> fit_overlapping(const Vector& signal, int window_size, double overlap = 0.5);

private:
    double Fs;
    double threshold;
    int max_components;
    int window_length; // -1 for auto
    int svd_rank_limit;
    std::vector<Vector> components;

    // Helpers
    int estimate_window_length(const Vector& signal);
    std::pair<Vector, Vector> compute_psd(const Vector& signal); // returns {freqs, psd}
    double gauss_fit(const Vector& freqs, const Vector& psd, int dom_freq_idx);
    
    // Linear Algebra / Math
    void randomized_svd_generic(
        std::function<Matrix(const Matrix&)> matvec,
        std::function<Matrix(const Matrix&)> rmatvec,
        int k, int l_col, int n_iter,
        Matrix& U, Vector& S, Matrix& Vt
    );

    // Implicit Matrix Ops
    Matrix matvec_hankel_fft(const Vector& v, const Matrix& X);
    Matrix rmatvec_hankel_fft(const Vector& v, const Matrix& Y);
    
    Matrix matvec_m_fft(const ComplexVector& v_fft, const Matrix& X, int N);
    Matrix rmatvec_m_fft(const ComplexVector& v_fft, const Matrix& Y, int l);

    // Reconstruction
    Vector reconstruct_component_hankel(const Matrix& U, const Vector& S, const Matrix& Vt, int L_row, int L_col);
    Vector reconstruct_component_circular(const Matrix& U, const Vector& S, const Matrix& Vt, const std::vector<int>& indices, int N, int l);

    // FFT Utils
    // static void fft(ComplexVector& a, bool invert); // Replaced by FFTW
    static ComplexVector rfft(const Vector& a, int n_padded = -1);
    static Vector irfft(const ComplexVector& a, int n);
    
    // Matrix Utils
    static Matrix mat_mul(const Matrix& A, const Matrix& B);
    static Matrix transpose(const Matrix& A);
    static Matrix qr_economic(const Matrix& A); // Returns Q
    static void svd_small(const Matrix& A, Matrix& U, Vector& S, Matrix& Vt); // For small matrices
};

#endif // SSD_HPP

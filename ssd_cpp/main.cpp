#include "ssd.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <numeric>
#include <iomanip>

// Generate signal (Audio-like)
Vector generate_signal(int N, double Fs = 44100.0) {
    Vector s(N);
    for(int i=0; i<N; ++i) {
        double t = i / Fs;
        // 440Hz (A4) and 1000Hz
        s[i] = 0.5 * sin(2 * PI * 440 * t) + 0.5 * sin(2 * PI * 1000 * t);
    }
    return s;
}

int main() {
    std::vector<int> lengths = {3000, 10000, 40000};
    double Fs = 44100.0;
    
    std::cout << std::left << std::setw(10) << "N" 
              << " | " << std::setw(15) << "Time (s)" 
              << " | " << std::setw(15) << "Audio (s)"
              << " | " << std::setw(15) << "Factor"
              << " | " << std::setw(15) << "Status"
              << std::endl;
    std::cout << std::string(80, '-') << std::endl;
    
    for(int N : lengths) {
        Vector signal = generate_signal(N, Fs);
        
        SSD ssd(Fs, 0.01, 50, -1, 20); // svd_rank_limit = 20
        
        auto start = std::chrono::high_resolution_clock::now();
        try {
            auto components = ssd.fit(signal);
            auto end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> diff = end - start;
            double audio_duration = N / Fs;
            double factor = diff.count() / audio_duration;
            std::string status = (factor < 1.0) ? "Realtime" : "Too Slow";
            
            std::cout << std::left << std::setw(10) << N 
                      << " | " << std::setw(15) << diff.count() 
                      << " | " << std::setw(15) << audio_duration
                      << " | " << std::setw(15) << factor
                      << " | " << std::setw(15) << status
                      << std::endl;
        } catch (const std::exception& e) {
             std::cout << N << " Error: " << e.what() << std::endl;
        }
        std::cout << std::flush;
    }
    
    return 0;
}

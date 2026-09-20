import sys
import matplotlib
matplotlib.use('Agg')
from thesis_benchmark_suite_v2 import exp12_ablation_study, exp13_boundary_conditions, exp14_noise_divergence

if __name__ == '__main__':
    print("Running exp12...")
    exp12_ablation_study()
    print("Running exp13...")
    exp13_boundary_conditions()
    print("Running exp14...")
    exp14_noise_divergence()
    print("All 3 new experiments finished successfully.")

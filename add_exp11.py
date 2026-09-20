import sys
import re

with open('thesis_benchmark_suite_v2.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Find exp10 block
match = re.search(r'(# ═════════════════════════════════════════════════════════════════════════\n# EXPERIMENT 10: OUTPUT EQUIVALENCE — Opt SSD ≡ Reg SSD\n# ═════════════════════════════════════════════════════════════════════════\ndef exp10_output_equivalence\(\):.*?(?=# ═════════════════════════════════════════════════════════════════════════\n# MAIN))', code, flags=re.DOTALL)

if not match:
    print("Could not find exp10")
    sys.exit(1)

exp10_code = match.group(0)

# Make exp11
exp11_code = exp10_code.replace('exp10_output_equivalence', 'exp11_output_equivalence_arpack')
exp11_code = exp11_code.replace('EXP 10:', 'EXP 11:')
exp11_code = exp11_code.replace('EXPERIMENT 10:', 'EXPERIMENT 11:')
exp11_code = exp11_code.replace("opt = SSD(Fs=fs, window_length=L, max_components=5, threshold=0.01)", "opt = SSD(Fs=fs, window_length=L, max_components=5, threshold=0.01, svd_solver='arpack')")
exp11_code = exp11_code.replace("'Output Equivalence: Optimized SSD ≡ Regular SSD'", "'Output Equivalence: Optimized SSD (ARPACK) ≡ Regular SSD'")
exp11_code = exp11_code.replace("'exp10_output_equivalence.png'", "'exp11_output_equivalence_arpack.png'")

# Inject exp11
parts = code.split('# ═════════════════════════════════════════════════════════════════════════\n# MAIN')
new_code = parts[0] + exp11_code + '# ═════════════════════════════════════════════════════════════════════════\n# MAIN' + parts[1]

# Modify main block
new_code = new_code.replace('exp10_output_equivalence()\n', 'exp10_output_equivalence()\n    exp11_output_equivalence_arpack()\n')
new_code = new_code.replace('ALL 10 EXPERIMENTS COMPLETED', 'ALL 11 EXPERIMENTS COMPLETED')

with open('thesis_benchmark_suite_v2.py', 'w', encoding='utf-8') as f:
    f.write(new_code)
print("Successfully added exp11")

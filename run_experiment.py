"""
Master experiment runner for VQ-VAE trajectory compression evaluation.
Runs 3 experiments: combined dataset * 9-class * 2 modes (original/compressed).
"""

import subprocess
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
import os
import time

CSV_FILES = [
    'jan_ais.csv',
    'apr_ais.csv',
    'jul_ais.csv',
]

EPOCHS      = 50
TIMEOUT_SEC = 3600   # 1 hour per experiment


def run_experiment(no_compression):
    mode        = "original" if no_compression else "compressed"
    output_name = f"combined_9class"

    print(f"\n{'='*60}")
    print(f"Experiment: combined | 9-class | {mode}")
    print(f"{'='*60}")

    available = [f for f in CSV_FILES if os.path.exists(f)]
    if not available:
        print("No CSV files found.")
        return None

    cmd = [
        'python', 'traj_clas.py',
        '--datasets',    *available,
        '--num-classes', '9',
        '--output-name', output_name,
        '--epochs',      str(EPOCHS),
    ]
    if no_compression:
        cmd.append('--no-compression')

    print(f"Datasets: {available}")
    print(f"Command:  {' '.join(cmd)}")

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        print(f"Timed out after {(time.time()-t0)/60:.1f} min")
        return None

    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"FAILED (took {elapsed:.1f}s)")
        print("STDOUT:", result.stdout[-1200:])
        print("STDERR:", result.stderr[-1200:])
        return None

    print(f"Success (took {elapsed:.1f}s)")
    for line in result.stdout.strip().splitlines()[-10:]:
        print(" ", line)

    return f"output/{output_name}_{mode}_results.json"


def main():
    print("="*60)
    print("VQ-VAE TRAJECTORY COMPRESSION — 9-CLASS EVALUATION")
    print("="*60)

    os.makedirs('output', exist_ok=True)

    available = [f for f in CSV_FILES if os.path.exists(f)]
    print(f"Available CSVs : {available}")
    print(f"Epochs         : {EPOCHS}")
    print(f"Task           : 9-class vessel type classification")

    wall_t0       = time.time()
    results_files = []

    for no_comp in (True, False):
        json_file = run_experiment(no_comp)
        results_files.append(json_file)

    results = []
    for path in results_files:
        if path and os.path.exists(path):
            with open(path) as f:
                results.append(json.load(f))

    if len(results) == 2:
        orig = next(r for r in results if not r['compressed'])
        comp = next(r for r in results if r['compressed'])
        o_f1 = orig['f1_score']
        c_f1 = comp['f1_score']
        retention = (c_f1 / o_f1 * 100) if o_f1 > 0 else 0

        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        print(f"Original F1  : {o_f1:.4f}")
        print(f"Compressed F1: {c_f1:.4f}")
        print(f"Retention    : {retention:.2f}%")

        print("\nPer-class F1:")
        label_names = list(orig['f1_per_class'].keys())
        for name in label_names:
            o = orig['f1_per_class'][name]
            c = comp['f1_per_class'][name]
            r = (c / o * 100) if o > 0 else 0
            print(f"  {name:12s}  orig={o:.3f}  comp={c:.3f}  ret={r:.1f}%")

        summary = {
            'original_f1':   o_f1,
            'compressed_f1': c_f1,
            'retention_pct': retention,
            'per_class':     {
                name: {
                    'original':   orig['f1_per_class'][name],
                    'compressed': comp['f1_per_class'][name],
                } for name in label_names
            }
        }
        with open('output/summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved output/summary.json")
        print(f"Total wall time: {(time.time()-wall_t0)/60:.1f} min")
    else:
        print("Could not collect both results.")


if __name__ == "__main__":
    main()
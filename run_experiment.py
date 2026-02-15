"""
Master experiment runner for VQ-VAE trajectory compression evaluation.
Runs up to 18 experiments: 3 datasets × 3 tasks × 2 modes (original/compressed).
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

# ── Configuration ─────────────────────────────────────────────────────────────
DATASETS = {
    'marinecadastre': 'marinecadastre_ais.csv',
    'ushant':         'ushant_ais.csv',
    'piraeus':        'piraeus_ais.csv',
}
TASKS = [3, 6, 9]  # number of classes

EPOCHS        = 20      # keep low for experiment throughput
MAX_WINDOWS   = 10000   # cap windows per dataset to keep loading fast
TIMEOUT_SEC   = 1800    # 30 min hard limit per experiment subprocess


# ── Single experiment ──────────────────────────────────────────────────────────
def run_experiment(dataset_name, csv_path, num_classes, no_compression):
    mode        = "original" if no_compression else "compressed"
    output_name = f"{dataset_name}_{num_classes}class"

    print(f"\n{'='*60}")
    print(f"Experiment: {dataset_name} | {num_classes}-class | {mode}")
    print(f"{'='*60}")

    cmd = [
        'python', 'traj_clas.py',
        '--dataset',     csv_path,
        '--num-classes', str(num_classes),
        '--output-name', output_name,
        '--epochs',      str(EPOCHS),
        '--max-windows', str(MAX_WINDOWS),
    ]
    if no_compression:
        cmd.append('--no-compression')

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        print(f"✗ Timed out after {elapsed/60:.1f} min")
        return None

    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"✗ Failed (took {elapsed:.1f}s)")
        # Print last 800 chars of each stream so the error is visible
        if result.stdout:
            print("STDOUT:", result.stdout[-800:])
        if result.stderr:
            print("STDERR:", result.stderr[-800:])
        return None

    print(f"✓ Success (took {elapsed:.1f}s)")
    # Echo the last few lines of stdout (loss + F1)
    for line in result.stdout.strip().splitlines()[-5:]:
        print(" ", line)
    return f"output/{output_name}_{mode}_results.json"


# ── Result collection ──────────────────────────────────────────────────────────
def collect_results(results_files):
    results = []
    for path in results_files:
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    results.append(json.load(f))
            except Exception as e:
                print(f"Warning: could not read {path}: {e}")
    return results


# ── Comparison table ───────────────────────────────────────────────────────────
def create_comparison_table(results):
    rows = []
    for dataset_name in DATASETS:
        for num_classes in TASKS:
            orig = [r for r in results
                    if r['dataset'] == dataset_name
                    and r['num_classes'] == num_classes
                    and not r['compressed']]
            comp = [r for r in results
                    if r['dataset'] == dataset_name
                    and r['num_classes'] == num_classes
                    and r['compressed']]
            if orig and comp:
                o_f1 = orig[0]['f1_score']
                c_f1 = comp[0]['f1_score']
                rows.append({
                    'Dataset':       dataset_name,
                    'Task':          f'{num_classes}-class',
                    'Original_F1':   round(o_f1, 4),
                    'Compressed_F1': round(c_f1, 4),
                    'Retention_%':   round((c_f1 / o_f1 * 100) if o_f1 > 0 else 0, 2),
                })
    return pd.DataFrame(rows)


# ── Visualisations ─────────────────────────────────────────────────────────────
def create_visualizations(df):
    if df.empty:
        print("No data to visualise")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    df_plot = df.copy()
    df_plot['Experiment'] = df_plot['Dataset'] + '\n' + df_plot['Task']
    x     = range(len(df_plot))
    width = 0.35
    axes[0].bar([i - width/2 for i in x], df_plot['Original_F1'],   width,
                label='Original',   alpha=0.8, color='steelblue')
    axes[0].bar([i + width/2 for i in x], df_plot['Compressed_F1'], width,
                label='Compressed', alpha=0.8, color='coral')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_plot['Experiment'], rotation=45, ha='right', fontsize=8)
    axes[0].set_ylabel('F1 Score')
    axes[0].set_title('F1 Score: Original vs Compressed')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0, 1])

    # Heatmap (only when there are multiple datasets AND tasks)
    if df['Dataset'].nunique() > 1 and df['Task'].nunique() > 1:
        pivot = df.pivot(index='Dataset', columns='Task', values='Retention_%')
        if HAS_SEABORN:
            sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn',
                        vmin=80, vmax=100, ax=axes[1],
                        cbar_kws={'label': 'Retention %'})
        else:
            im = axes[1].imshow(pivot.values, cmap='RdYlGn',
                                vmin=80, vmax=100, aspect='auto')
            axes[1].set_xticks(range(len(pivot.columns)))
            axes[1].set_yticks(range(len(pivot.index)))
            axes[1].set_xticklabels(pivot.columns)
            axes[1].set_yticklabels(pivot.index)
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    axes[1].text(j, i, f'{pivot.values[i, j]:.1f}',
                                 ha='center', va='center')
            plt.colorbar(im, ax=axes[1], label='Retention %')
        axes[1].set_title('F1 Retention % After Compression')
    else:
        axes[1].text(0.5, 0.5, 'Need ≥2 datasets\nand ≥2 tasks\nfor heatmap',
                     ha='center', va='center', fontsize=12)
        axes[1].axis('off')

    plt.tight_layout()
    out = 'output/comparison_plot.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Visualisation saved to {out}")


# ── Summary ────────────────────────────────────────────────────────────────────
def print_summary(df):
    if df.empty:
        return
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Experiments completed : {len(df)}")
    print(f"Mean F1 (original)    : {df['Original_F1'].mean():.4f}")
    print(f"Mean F1 (compressed)  : {df['Compressed_F1'].mean():.4f}")
    print(f"Mean retention        : {df['Retention_%'].mean():.2f}%")
    print(f"Min  retention        : {df['Retention_%'].min():.2f}%")
    print(f"Max  retention        : {df['Retention_%'].max():.2f}%")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("="*60)
    print("VQ-VAE TRAJECTORY COMPRESSION EVALUATION")
    print("="*60)

    os.makedirs('output', exist_ok=True)

    available = {k: v for k, v in DATASETS.items() if os.path.exists(v)}
    if not available:
        print("\n✗ No datasets found! Run: python download_all_datasets.py")
        return

    total = len(available) * len(TASKS) * 2
    print(f"Available datasets : {list(available.keys())}")
    print(f"Tasks              : {TASKS}-class")
    print(f"Total experiments  : {total}  ({len(available)} datasets × "
          f"{len(TASKS)} tasks × 2 modes)")
    print(f"Epochs per run     : {EPOCHS}  |  Max windows : {MAX_WINDOWS}")
    print(f"Timeout per run    : {TIMEOUT_SEC//60} min")

    results_files = []
    completed     = 0
    wall_t0       = time.time()

    for dataset_name, csv_path in available.items():
        for num_classes in TASKS:
            for no_comp in (True, False):
                json_file = run_experiment(
                    dataset_name, csv_path, num_classes, no_comp)
                results_files.append(json_file)
                completed += 1
                print(f"Progress: {completed}/{total}")

    total_time = time.time() - wall_t0

    # ── Collect & report ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("COLLECTING RESULTS")
    print("="*60)

    results = collect_results(results_files)
    print(f"Valid result files : {len(results)}")

    df = create_comparison_table(results)

    if not df.empty:
        df.to_csv('output/comparison_table.csv', index=False)
        print("\n✓ Results saved to output/comparison_table.csv")
        print("\n" + "="*60)
        print("RESULTS TABLE")
        print("="*60)
        print(df.to_string(index=False))
        create_visualizations(df)
        print_summary(df)

        cm_count   = len([f for f in os.listdir('output') if f.endswith('_confusion.png')])
        json_count = len([f for f in os.listdir('output') if f.endswith('_results.json')])
        print("\n" + "="*60)
        print("OUTPUT FILES")
        print("="*60)
        print(f"✓ output/comparison_table.csv  ({len(df)} rows)")
        print(f"✓ output/comparison_plot.png")
        print(f"✓ output/*_confusion.png       ({cm_count} files)")
        print(f"✓ output/*_results.json        ({json_count} files)")
        print(f"\n⏱  Total wall time: {total_time/60:.1f} min")
    else:
        print("\n✗ No paired results collected (need both original + compressed to compare)")
        print("  Partial JSON files are still in output/ for inspection")


if __name__ == "__main__":
    main()
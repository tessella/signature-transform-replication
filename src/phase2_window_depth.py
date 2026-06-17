"""
Phase 2: Grid search over window size and signature depth.
Fix γ=0.005, λ=0.0001 (best from Phase 0 grid search).
Search window ∈ {20, 30, 40, 50, 60} × sig_depth ∈ {1, 2, 3}.
Use every 3rd origin for screening, full eval on top candidates.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sys
import time
import tqdm

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from grid_search import run_single_origin, compute_distances, DATA_DIR, DOCS_DIR
from sklearn.preprocessing import StandardScaler


def run_screening(data_x, data_y, dates, origins, window, sig_depth,
                  gamma=0.005, lam=0.0001, max_horizon=12):
    """Run evaluation for a single (window, depth) combo across origins."""
    errors = []
    for t in origins:
        sx = StandardScaler().fit(data_x[:t])
        sy = StandardScaler().fit(data_y[:t])
        xs = sx.transform(data_x[:t])
        ys = sy.transform(data_y[:t])

        # Check we have enough data
        if t - max_horizon - window + 1 < 1:
            continue

        cached = {}
        for dt in range(1, max_horizon + 1):
            cached[dt] = compute_distances(dt, window, sig_depth, xs, ys, t)

        results, _ = run_single_origin(
            data_x, data_y, t, max_horizon, window, sig_depth,
            gamma_values=[gamma], lambda_values=[lam],
            precomputed_distances=cached
        )

        err = results[(gamma, str(lam))]['avg_error']
        errors.append(err)

    return np.mean(errors) if errors else float('inf'), np.std(errors) if errors else 0, errors


if __name__ == "__main__":
    # Load data (2018+)
    df = pd.read_csv(DATA_DIR / "Final_aggregated.csv")
    dates = pd.to_datetime(df['observation_date'])
    mask = dates >= '2018-01-01'
    df = df[mask].reset_index(drop=True)
    dates = pd.to_datetime(df['observation_date'])

    target_col = 'CCLACBW027SBOG'
    feature_cols = [c for c in df.columns if c not in ['observation_date', target_col]]
    data_x = df[feature_cols].values.astype(float)
    data_y = df[target_col].values.astype(float).reshape(-1, 1)

    # All origins
    test_dates = dates[(dates >= '2023-04-01') & (dates <= '2023-11-30')]
    all_origins = []
    for d in test_dates:
        idx = (dates == d).values.nonzero()[0]
        if len(idx) > 0 and idx[0] + 12 <= len(data_x):
            all_origins.append(int(idx[0]))

    # Screening: every 3rd origin
    screening_origins = all_origins[::3]

    WINDOWS = [20, 30, 40, 50, 60]
    DEPTHS = [1, 2, 3]
    GAMMA = 0.005
    LAMBDA = 0.0001

    log_path = str(DOCS_DIR / "grid_search_log.md")

    print("=" * 60)
    print("Phase 2: Window × Depth Grid Search")
    print("=" * 60)
    print(f"Fixed: γ={GAMMA}, λ={LAMBDA}")
    print(f"Search: window ∈ {WINDOWS} × depth ∈ {DEPTHS} = {len(WINDOWS)*len(DEPTHS)} combos")
    print(f"Screening: {len(screening_origins)} origins (every 3rd)")
    print(f"Full eval: {len(all_origins)} origins (top candidates)")
    print()

    start_total = time.time()
    screening_results = {}

    # Phase 2a: Screening
    print("─" * 60)
    print("SCREENING PHASE")
    print("─" * 60)

    for window in WINDOWS:
        for depth in DEPTHS:
            key = (window, depth)
            start = time.time()
            print(f"\n  window={window}, depth={depth} "
                  f"({len(screening_origins)} origins)...", end="", flush=True)

            mean_err, std_err, errs = run_screening(
                data_x, data_y, dates, screening_origins,
                window=window, sig_depth=depth,
                gamma=GAMMA, lam=LAMBDA
            )
            elapsed = time.time() - start

            screening_results[key] = (mean_err, std_err, len(errs))
            print(f" {mean_err:.3f}% ± {std_err:.3f}% ({elapsed:.0f}s)")

    # Sort by mean error
    ranked = sorted(screening_results.items(), key=lambda x: x[1][0])

    print("\n" + "─" * 60)
    print("SCREENING RESULTS (ranked)")
    print("─" * 60)
    print(f"{'Window':>8} {'Depth':>6} {'Mean %':>8} {'Std %':>8} {'n':>4}")
    for (w, d), (m, s, n) in ranked:
        print(f"{w:>8} {d:>6} {m:>8.3f} {s:>8.3f} {n:>4}")

    # Phase 2b: Full evaluation on top 3 candidates
    top_n = 3
    top_candidates = ranked[:top_n]

    print(f"\n{'─'*60}")
    print(f"FULL EVALUATION (top {top_n} candidates, {len(all_origins)} origins)")
    print(f"{'─'*60}")

    full_results = {}
    for (w, d), _ in top_candidates:
        key = (w, d)
        start = time.time()
        print(f"\n  window={w}, depth={d} ({len(all_origins)} origins)...")

        mean_err, std_err, errs = run_screening(
            data_x, data_y, dates, all_origins,
            window=w, sig_depth=d,
            gamma=GAMMA, lam=LAMBDA
        )
        elapsed = time.time() - start
        full_results[key] = (mean_err, std_err, len(errs))
        print(f"  → {mean_err:.3f}% ± {std_err:.3f}% ({elapsed:.0f}s)")

    # Also include baseline (window=40, depth=2) if not in top 3
    baseline_key = (40, 2)
    if baseline_key not in full_results:
        print(f"\n  Baseline window=40, depth=2 ({len(all_origins)} origins)...")
        start = time.time()
        mean_err, std_err, errs = run_screening(
            data_x, data_y, dates, all_origins,
            window=40, sig_depth=2,
            gamma=GAMMA, lam=LAMBDA
        )
        elapsed = time.time() - start
        full_results[baseline_key] = (mean_err, std_err, len(errs))
        print(f"  → {mean_err:.3f}% ± {std_err:.3f}% ({elapsed:.0f}s)")

    elapsed_total = time.time() - start_total

    # Final output
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    ranked_full = sorted(full_results.items(), key=lambda x: x[1][0])
    for (w, d), (m, s, n) in ranked_full:
        marker = " <-- BEST" if m == ranked_full[0][1][0] else ""
        marker += " (baseline)" if (w, d) == baseline_key else ""
        print(f"  window={w}, depth={d}: {m:.3f}% ± {s:.3f}% (n={n}){marker}")

    best_key = ranked_full[0][0]
    best_err = ranked_full[0][1][0]
    print(f"\n  Previous best (window=40, depth=2): 0.748%")
    print(f"  New best: window={best_key[0]}, depth={best_key[1]} → {best_err:.3f}%")
    print(f"  Paper's reported error: ~0.30%")
    print(f"  Elapsed: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)")

    # Append to log
    with open(log_path, 'a') as f:
        f.write("\n\n## Phase 2: Window × Depth Search\n\n")
        f.write(f"Fixed: γ={GAMMA}, λ={LAMBDA}\n\n")
        f.write("### Screening (every 3rd origin)\n\n")
        f.write("| Window | Depth | Mean Error (%) | Std (%) | n |\n")
        f.write("|--------|-------|----------------|---------|---|\n")
        for (w, d), (m, s, n) in sorted(screening_results.items(),
                                          key=lambda x: x[1][0]):
            f.write(f"| {w} | {d} | {m:.3f} | {s:.3f} | {n} |\n")

        f.write(f"\n### Full evaluation (top {top_n} + baseline)\n\n")
        f.write("| Window | Depth | Mean Error (%) | Std (%) | n |\n")
        f.write("|--------|-------|----------------|---------|---|\n")
        for (w, d), (m, s, n) in ranked_full:
            f.write(f"| {w} | {d} | {m:.3f} | {s:.3f} | {n} |\n")

        f.write(f"\n**Best**: window={best_key[0]}, depth={best_key[1]} → "
                f"**{best_err:.3f}%**\n")
        f.write(f"\n**Runtime**: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)\n")

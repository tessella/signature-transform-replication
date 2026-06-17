"""
Grid search for optimal γ (temperature) and λ (LASSO regularization)
for the paper-faithful Algorithm B.2 on consumer loans data (2018+).

Key optimization: kernel distances are independent of γ.
Compute distances once per origin, then sweep γ by re-applying softmax.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import iisignature
import tqdm
import time
import json
import os
from pathlib import Path
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sktime.dists_kernels import SignatureKernel

# Repo-relative directories (../data and ../docs from this file in src/).
_REPO = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", _REPO / "data"))
DOCS_DIR = _REPO / "docs"


def sig_kernel_distance(path_a, path_b, depth):
    a = np.asarray(path_a, dtype=float).reshape(1, path_a.shape[0], -1)
    b = np.asarray(path_b, dtype=float).reshape(1, path_b.shape[0], -1)
    sk = SignatureKernel(level=depth)
    return float(sk(a, a)[0, 0] - 2 * sk(a, b)[0, 0] + sk(b, b)[0, 0])


def compute_distances(delta_t, window, sig_depth, x, y, t):
    """Compute raw kernel distances (independent of γ). Returns array of distances."""
    anchor_x = x[t - delta_t - window: t - delta_t]
    anchor_y = y[t - window: t]
    anchor_z = np.concatenate([anchor_x, anchor_y], axis=1)

    distances = []
    for tau in range(window, t - delta_t + 1):
        hist_x = x[tau - window: tau]
        hist_y = y[tau - window + delta_t: tau + delta_t]
        hist_z = np.concatenate([hist_x, hist_y], axis=1)
        distances.append(sig_kernel_distance(hist_z, anchor_z, sig_depth))
    return np.array(distances)


def distances_to_weights(distances, gamma):
    """Apply softmax with temperature γ to pre-computed distances."""
    if gamma == 0:
        return np.ones(len(distances)) / len(distances)
    scaled = -gamma * distances
    scaled -= np.max(scaled)
    w = np.exp(scaled)
    s = w.sum()
    if s == 0:
        return np.ones(len(distances)) / len(distances)
    return w / s


def build_features(tau, x, y, window, sig_depth):
    """Consumer loans: [x_τ, Sig^N(ŷ_{τ-l:τ})] with time augmentation."""
    y_path = y[tau - window: tau].copy()
    t_col = np.linspace(0, 1, window).reshape(-1, 1)
    y_path = np.concatenate([t_col, y_path], axis=1)
    sig_y = iisignature.sig(y_path, sig_depth)
    return np.concatenate([x[tau - 1], sig_y])


def run_single_origin(data_x, data_y, t, max_horizon, window, sig_depth,
                       gamma_values, lambda_values, precomputed_distances=None):
    """
    Run Algorithm B.2 for a single origin t, sweeping over γ and λ.

    If precomputed_distances is provided (dict: delta_t -> distances array),
    skip the expensive kernel computation.

    lambda_values: list of floats or 'auto' for LassoCV.
    """
    sx = StandardScaler().fit(data_x[:t])
    sy = StandardScaler().fit(data_y[:t])
    xs = sx.transform(data_x[:t])
    ys = sy.transform(data_y[:t])

    results = {}  # (gamma, lambda_key) -> avg_error

    # Pre-compute kernel distances for all horizons (if not cached)
    if precomputed_distances is None:
        precomputed_distances = {}
        for dt in range(1, max_horizon + 1):
            precomputed_distances[dt] = compute_distances(
                dt, window, sig_depth, xs, ys, t
            )

    # Pre-compute feature matrices and targets (shared across γ/λ)
    feature_data = {}
    for dt in range(1, max_horizon + 1):
        feats, tgts = [], []
        for tau in range(window, t - dt + 1):
            feats.append(build_features(tau, xs, ys, window, sig_depth))
            tgts.append(ys[tau + dt - 1, 0])
        feature_data[dt] = (np.array(feats), np.array(tgts))

    # Pre-compute current features for prediction
    current_features = {}
    for dt in range(1, max_horizon + 1):
        current_features[dt] = build_features(t, xs, ys, window, sig_depth)

    # Sweep γ and λ
    for gamma in gamma_values:
        for lam in lambda_values:
            lam_key = f"{lam}" if isinstance(lam, (int, float)) else lam

            preds = np.zeros(max_horizon)
            for dt in range(1, max_horizon + 1):
                distances = precomputed_distances[dt]
                w = distances_to_weights(distances, gamma)

                X, y_vec = feature_data[dt]
                sw = np.sqrt(w).reshape(-1, 1)
                Xw = X * sw
                yw = y_vec * sw.ravel()

                # LASSO step
                if lam == "auto":
                    tscv = TimeSeriesSplit(n_splits=5)
                    model = LassoCV(cv=tscv, fit_intercept=False, max_iter=50000,
                                    n_jobs=-1, alphas=np.logspace(-6, 1, 100))
                    model.fit(Xw, yw)
                    theta_lasso = model.coef_
                else:
                    model = Lasso(alpha=lam, fit_intercept=False, max_iter=50000)
                    model.fit(Xw, yw)
                    theta_lasso = model.coef_

                support = np.abs(theta_lasso) > 1e-10
                n_sel = int(support.sum())

                # OLS refit
                if n_sel > 0:
                    theta_ols, _, _, _ = np.linalg.lstsq(
                        Xw[:, support], yw, rcond=None)
                    theta = np.zeros(X.shape[1])
                    theta[support] = theta_ols
                else:
                    theta = theta_lasso

                preds[dt - 1] = current_features[dt] @ theta

            # Inverse transform and compute error
            preds_orig = sy.inverse_transform(preds.reshape(-1, 1)).ravel()
            actuals = data_y[t: t + max_horizon, 0]
            rel_errors = np.abs(preds_orig - actuals) / np.abs(actuals) * 100
            avg_err = rel_errors.mean()

            results[(gamma, lam_key)] = {
                'avg_error': avg_err,
                'predictions': preds_orig.tolist(),
                'actuals': actuals.tolist(),
                'per_horizon_errors': rel_errors.tolist(),
            }

    return results, precomputed_distances


def grid_search(data_x, data_y, dates, origins, max_horizon, window, sig_depth,
                gamma_values, lambda_values, log_path):
    """Run grid search over all origins, log progress."""

    all_results = {(g, l): [] for g in gamma_values
                   for l in (lambda_values if not isinstance(lambda_values[0], str)
                             else lambda_values)}

    with open(log_path, 'w') as f:
        f.write("# Grid Search Progress Log\n\n")
        f.write(f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write("## Configuration\n\n")
        f.write(f"- Data: 2018+ ({len(data_x)} observations)\n")
        f.write(f"- Horizon: ΔT = {max_horizon}\n")
        f.write(f"- Window: l = {window}\n")
        f.write(f"- Sig depth: N = {sig_depth}\n")
        f.write(f"- Origins: {len(origins)} (from {dates.iloc[origins[0]-1]} "
                f"to {dates.iloc[origins[-1]-1]})\n")
        f.write(f"- γ values: {gamma_values}\n")
        f.write(f"- λ values: {lambda_values}\n\n")
        f.write("## Progress\n\n")

    start_total = time.time()

    for i, t in enumerate(origins):
        start_origin = time.time()
        origin_date = dates.iloc[t - 1].strftime('%Y-%m-%d')

        print(f"\n{'='*60}")
        print(f"Origin {i+1}/{len(origins)}: t={t}, date={origin_date}")
        print(f"{'='*60}")

        # Compute kernel distances once for this origin
        print("  Computing kernel distances (one-time cost)...")
        sx = StandardScaler().fit(data_x[:t])
        sy = StandardScaler().fit(data_y[:t])
        xs = sx.transform(data_x[:t])
        ys = sy.transform(data_y[:t])

        cached_distances = {}
        for dt in tqdm.tqdm(range(1, max_horizon + 1),
                            desc="  Kernel distances"):
            cached_distances[dt] = compute_distances(
                dt, window, sig_depth, xs, ys, t)

        # Sweep γ and λ using cached distances
        print("  Sweeping γ × λ combinations...")
        results, _ = run_single_origin(
            data_x, data_y, t, max_horizon, window, sig_depth,
            gamma_values, lambda_values,
            precomputed_distances=cached_distances
        )

        elapsed_origin = time.time() - start_origin

        # Accumulate results
        for key, res in results.items():
            gamma, lam_key = key
            if key not in all_results:
                all_results[key] = []
            all_results[key].append(res['avg_error'])

        # Log progress
        with open(log_path, 'a') as f:
            f.write(f"### Origin {i+1}/{len(origins)}: {origin_date} "
                    f"({elapsed_origin:.1f}s)\n\n")
            f.write("| γ | λ | Avg Error (%) |\n")
            f.write("|---|---|---|\n")
            for (g, l), res in sorted(results.items(), key=lambda x: (x[0][0], str(x[0][1]))):
                f.write(f"| {g} | {l} | {res['avg_error']:.2f} |\n")
            f.write("\n")

            # Running summary
            f.write("**Running averages:**\n\n")
            f.write("| γ | λ | Mean Error So Far (%) | n |\n")
            f.write("|---|---|---|---|\n")
            for key in sorted(all_results.keys(), key=lambda x: (x[0], str(x[1]))):
                errs = all_results[key]
                if errs:
                    f.write(f"| {key[0]} | {key[1]} | "
                            f"{np.mean(errs):.3f} | {len(errs)} |\n")
            f.write("\n---\n\n")

        # Print summary to console
        print(f"\n  Results for origin {origin_date}:")
        best_key = min(results.keys(), key=lambda k: results[k]['avg_error'])
        worst_key = max(results.keys(), key=lambda k: results[k]['avg_error'])
        print(f"    Best:  γ={best_key[0]}, λ={best_key[1]} → "
              f"{results[best_key]['avg_error']:.2f}%")
        print(f"    Worst: γ={worst_key[0]}, λ={worst_key[1]} → "
              f"{results[worst_key]['avg_error']:.2f}%")

    elapsed_total = time.time() - start_total

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    final_summary = []
    for key in sorted(all_results.keys(), key=lambda x: (x[0], str(x[1]))):
        errs = all_results[key]
        if errs:
            mean_err = np.mean(errs)
            std_err = np.std(errs)
            final_summary.append((key[0], key[1], mean_err, std_err, len(errs)))
            print(f"  γ={key[0]:>8}, λ={str(key[1]):>8}: "
                  f"mean={mean_err:.3f}% ± {std_err:.3f}%")

    best = min(final_summary, key=lambda x: x[2])
    print(f"\n  BEST: γ={best[0]}, λ={best[1]} → {best[2]:.3f}% ± {best[3]:.3f}%")
    print(f"\n  Naive forecast baseline: ~1.02%")
    print(f"  Paper's reported error:  ~0.30%")
    print(f"  Total elapsed: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)")

    # Write final summary to log
    with open(log_path, 'a') as f:
        f.write("## Final Results\n\n")
        f.write(f"**Total runtime**: {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)\n\n")
        f.write("| γ | λ | Mean Error (%) | Std (%) | n |\n")
        f.write("|---|---|---|---|---|\n")
        for row in sorted(final_summary, key=lambda x: x[2]):
            f.write(f"| {row[0]} | {row[1]} | {row[2]:.3f} | "
                    f"{row[3]:.3f} | {row[4]} |\n")
        f.write(f"\n**Best**: γ={best[0]}, λ={best[1]} → "
                f"**{best[2]:.3f}%** ± {best[3]:.3f}%\n\n")
        f.write(f"**Baselines**:\n")
        f.write(f"- Naive forecast (last value): ~1.02%\n")
        f.write(f"- Paper (Table A.3): ~0.30%\n")
        f.write(f"- Uniform weights + LassoCV: ~1.82%\n")

    return all_results, final_summary


if __name__ == "__main__":
    # Load data (2018+ only)
    df = pd.read_csv(DATA_DIR / "Final_aggregated.csv")
    dates = pd.to_datetime(df['observation_date'])
    mask = dates >= '2018-01-01'
    df = df[mask].reset_index(drop=True)
    dates = pd.to_datetime(df['observation_date'])

    target_col = 'CCLACBW027SBOG'
    feature_cols = [c for c in df.columns if c not in ['observation_date', target_col]]
    data_x = df[feature_cols].values
    data_y = df[target_col].values.reshape(-1, 1)

    # Origins: weekly from April to November 2023
    test_dates = dates[(dates >= '2023-04-01') & (dates <= '2023-11-30')]
    origins = []
    for d in test_dates:
        idx = (dates == d).values.nonzero()[0]
        if len(idx) > 0 and idx[0] + 12 <= len(data_x):
            origins.append(int(idx[0]))

    # Grid search parameters
    GAMMA_VALUES = [0, 0.00001, 0.0001, 0.001, 0.005, 0.01, 0.05, 0.1]
    LAMBDA_VALUES = ["auto"]  # LassoCV auto-selects; also try fixed values
    FIXED_LAMBDAS = [0.0001, 0.001, 0.01, 0.1]

    all_lambda = ["auto"] + FIXED_LAMBDAS

    MAX_HORIZON = 12
    WINDOW = 40
    SIG_DEPTH = 2

    log_path = str(DOCS_DIR / "grid_search_log.md")

    print(f"Grid search: {len(GAMMA_VALUES)} γ × {len(all_lambda)} λ "
          f"= {len(GAMMA_VALUES) * len(all_lambda)} combos")
    print(f"Origins: {len(origins)}")
    print(f"Estimated time: ~{len(origins) * 35 / 60:.0f} min "
          f"(kernel distance is the bottleneck, computed once per origin)")

    grid_search(
        data_x, data_y, dates, origins,
        max_horizon=MAX_HORIZON,
        window=WINDOW,
        sig_depth=SIG_DEPTH,
        gamma_values=GAMMA_VALUES,
        lambda_values=all_lambda,
        log_path=log_path,
    )

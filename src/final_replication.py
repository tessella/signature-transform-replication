"""
Final replication of Gu et al. (2025) Table A.3 — Consumer Loans experiment.

Implements Algorithm B.2 faithfully with the consumer loans feature adaptation
[x_τ, Sig^N(y_{τ-l:τ})], evaluating all 40 weekly origins from 4/5/23 to 1/3/24.

Optimisation: kernel distances are computed once per origin, then γ is swept
analytically via softmax re-weighting (distances are γ-independent).
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import iisignature
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sktime.dists_kernels import SignatureKernel
import time as time_mod
import argparse
import os
from pathlib import Path

# Repo-relative directories (../data and ../results from this file in src/).
_REPO = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", _REPO / "data"))
RESULTS_DIR = _REPO / "results"

# ── Paper's Table A.3 ground truth ──────────────────────────────────────────

TABLE_A3 = {
    '2023-04-05': {'arima': 0.31, 'paper': 0.32},
    '2023-04-12': {'arima': 0.67, 'paper': 0.29},
    '2023-04-19': {'arima': 1.25, 'paper': 0.43},
    '2023-04-26': {'arima': 0.72, 'paper': 0.24},
    '2023-05-03': {'arima': 0.31, 'paper': 0.18},
    '2023-05-10': {'arima': 0.63, 'paper': 0.15},
    '2023-05-17': {'arima': 0.87, 'paper': 0.18},
    '2023-05-24': {'arima': 0.44, 'paper': 0.11},
    '2023-05-31': {'arima': 0.37, 'paper': 0.12},
    '2023-06-07': {'arima': 0.30, 'paper': 0.21},
    '2023-06-14': {'arima': 0.66, 'paper': 0.19},
    '2023-06-21': {'arima': 0.59, 'paper': 0.21},
    '2023-06-28': {'arima': 0.63, 'paper': 0.24},
    '2023-07-05': {'arima': 1.10, 'paper': 0.35},
    '2023-07-12': {'arima': 1.16, 'paper': 0.46},
    '2023-07-19': {'arima': 1.15, 'paper': 0.51},
    '2023-07-26': {'arima': 0.56, 'paper': 0.34},
    '2023-08-02': {'arima': 0.60, 'paper': 0.33},
    '2023-08-09': {'arima': 1.15, 'paper': 0.42},
    '2023-08-16': {'arima': 0.70, 'paper': 0.25},
    '2023-08-23': {'arima': 0.67, 'paper': 0.27},
    '2023-08-30': {'arima': 0.32, 'paper': 0.22},
    '2023-09-06': {'arima': 0.41, 'paper': 0.35},
    '2023-09-13': {'arima': 0.69, 'paper': 0.20},
    '2023-09-20': {'arima': 0.46, 'paper': 0.23},
    '2023-09-27': {'arima': 0.29, 'paper': 0.41},
    '2023-10-04': {'arima': 0.30, 'paper': 0.46},
    '2023-10-11': {'arima': 0.94, 'paper': 0.20},
    '2023-10-18': {'arima': 0.54, 'paper': 0.32},
    '2023-10-25': {'arima': 0.52, 'paper': 0.27},
    '2023-11-01': {'arima': 0.31, 'paper': 0.34},
    '2023-11-08': {'arima': 1.51, 'paper': 0.34},
    '2023-11-15': {'arima': 0.26, 'paper': 0.30},
    '2023-11-22': {'arima': 0.49, 'paper': 0.23},
    '2023-11-29': {'arima': 0.34, 'paper': 0.38},
    '2023-12-06': {'arima': 1.16, 'paper': 0.83},
    '2023-12-13': {'arima': 0.87, 'paper': 0.26},
    '2023-12-20': {'arima': 0.96, 'paper': 0.30},
    '2023-12-27': {'arima': 1.19, 'paper': 0.33},
    '2024-01-03': {'arima': 1.23, 'paper': 0.49},
}

PAPER_DATES = list(TABLE_A3.keys())


# ── Signature kernel distance ───────────────────────────────────────────────

def sig_kernel_distance(path_a, path_b, depth):
    a = np.asarray(path_a, dtype=float).reshape(1, path_a.shape[0], -1)
    b = np.asarray(path_b, dtype=float).reshape(1, path_b.shape[0], -1)
    sk = SignatureKernel(level=depth)
    return float(sk(a, a)[0, 0] - 2 * sk(a, b)[0, 0] + sk(b, b)[0, 0])


# ── Algorithm B.1: compute distances (γ-independent) ───────────────────────

def compute_distances(delta_t, window, sig_depth, x, y, t, exclude_self=False):
    anchor_x = x[t - delta_t - window: t - delta_t]
    anchor_y = y[t - window: t]
    anchor_z = np.concatenate([anchor_x, anchor_y], axis=1)

    distances = []
    end_tau = t - delta_t if exclude_self else t - delta_t + 1
    for tau in range(window, end_tau):
        hist_x = x[tau - window: tau]
        hist_y = y[tau - window + delta_t: tau + delta_t]
        hist_z = np.concatenate([hist_x, hist_y], axis=1)
        distances.append(sig_kernel_distance(hist_z, anchor_z, sig_depth))
    return np.array(distances)


def distances_to_weights(distances, gamma):
    if gamma == 0:
        return np.ones(len(distances)) / len(distances)
    scaled = -gamma * distances
    scaled -= np.max(scaled)
    w = np.exp(scaled)
    s = w.sum()
    if s == 0:
        return np.ones(len(distances)) / len(distances)
    return w / s


# ── Feature construction (consumer loans adaptation) ────────────────────────

def build_features(tau, x, y, window, sig_depth):
    y_path = y[tau - window: tau].copy()
    t_col = np.linspace(0, 1, window).reshape(-1, 1)
    y_path = np.concatenate([t_col, y_path], axis=1)
    sig_y = iisignature.sig(y_path, sig_depth)
    return np.concatenate([x[tau - 1], sig_y])


# ── Single-origin forecast with caching ─────────────────────────────────────

def forecast_origin(data_x, data_y, t, max_horizon, window, sig_depth, gamma,
                    lam, exclude_self=False, verbose=False):
    """
    Run Algorithm B.2 for a single forecast origin.
    Computes kernel distances once (expensive), then builds predictions.
    Returns: predictions array, cached distances dict
    """
    sx = StandardScaler().fit(data_x[:t])
    sy = StandardScaler().fit(data_y[:t].reshape(-1, 1))
    xs = sx.transform(data_x[:t])
    ys = sy.transform(data_y[:t].reshape(-1, 1))

    # Compute all kernel distances upfront (the expensive part)
    all_distances = {}
    if gamma > 0:
        for dt in range(1, max_horizon + 1):
            all_distances[dt] = compute_distances(dt, window, sig_depth, xs, ys,
                                                   t, exclude_self)

    preds_scaled = np.zeros(max_horizon)
    n_selected = []

    for dt in range(1, max_horizon + 1):
        if gamma == 0:
            end_tau = t - dt if exclude_self else t - dt + 1
            n_w = end_tau - window
            w = np.ones(n_w) / n_w
        else:
            w = distances_to_weights(all_distances[dt], gamma)

        feats, tgts = [], []
        end_tau = t - dt if exclude_self else t - dt + 1
        for tau in range(window, end_tau):
            feats.append(build_features(tau, xs, ys, window, sig_depth))
            tgts.append(ys[tau + dt - 1, 0])

        X = np.array(feats)
        y_vec = np.array(tgts)

        sw = np.sqrt(w).reshape(-1, 1)
        Xw, yw = X * sw, y_vec * sw.ravel()

        lasso = Lasso(alpha=lam, fit_intercept=False, max_iter=50000)
        lasso.fit(Xw, yw)

        support = np.abs(lasso.coef_) > 1e-10
        n_sel = int(support.sum())
        n_selected.append(n_sel)

        if n_sel > 0:
            theta_ols, _, _, _ = np.linalg.lstsq(Xw[:, support], yw, rcond=None)
            theta = np.zeros(X.shape[1])
            theta[support] = theta_ols
        else:
            theta = lasso.coef_

        feat_now = build_features(t, xs, ys, window, sig_depth)
        preds_scaled[dt - 1] = feat_now @ theta

    preds = sy.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    return preds, n_selected


# ── Validation-based hyperparameter selection (Step 3) ──────────────────────

def validate_hyperparams(data_x, data_y, t_val, max_horizon, window, sig_depth,
                         gamma_values, lambda_values, exclude_self=False):
    """
    Paper's validation: use origin at t_val, predict max_horizon ahead,
    find (γ, λ) minimising average relative error on those actuals.
    """
    best_gamma, best_lam, best_err = 0, 0.0001, np.inf

    sx = StandardScaler().fit(data_x[:t_val])
    sy = StandardScaler().fit(data_y[:t_val].reshape(-1, 1))
    xs = sx.transform(data_x[:t_val])
    ys = sy.transform(data_y[:t_val].reshape(-1, 1))

    # Precompute distances once
    all_distances = {}
    for dt in range(1, max_horizon + 1):
        all_distances[dt] = compute_distances(dt, window, sig_depth, xs, ys,
                                               t_val, exclude_self)

    # Precompute features once
    feature_data = {}
    for dt in range(1, max_horizon + 1):
        feats, tgts = [], []
        end_tau = t_val - dt if exclude_self else t_val - dt + 1
        for tau in range(window, end_tau):
            feats.append(build_features(tau, xs, ys, window, sig_depth))
            tgts.append(ys[tau + dt - 1, 0])
        feature_data[dt] = (np.array(feats), np.array(tgts))

    current_feats = {}
    for dt in range(1, max_horizon + 1):
        current_feats[dt] = build_features(t_val, xs, ys, window, sig_depth)

    actuals = data_y[t_val: t_val + max_horizon]

    for gamma in gamma_values:
        for lam in lambda_values:
            preds_scaled = np.zeros(max_horizon)

            for dt in range(1, max_horizon + 1):
                w = distances_to_weights(all_distances[dt], gamma)
                X, y_vec = feature_data[dt]

                sw = np.sqrt(w).reshape(-1, 1)
                Xw, yw = X * sw, y_vec * sw.ravel()

                lasso = Lasso(alpha=lam, fit_intercept=False, max_iter=50000)
                lasso.fit(Xw, yw)

                support = np.abs(lasso.coef_) > 1e-10
                if support.sum() > 0:
                    theta_ols, _, _, _ = np.linalg.lstsq(Xw[:, support], yw,
                                                          rcond=None)
                    theta = np.zeros(X.shape[1])
                    theta[support] = theta_ols
                else:
                    theta = lasso.coef_

                preds_scaled[dt - 1] = current_feats[dt] @ theta

            preds = sy.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
            rel_errors = np.abs(preds - actuals) / np.abs(actuals) * 100
            avg_err = rel_errors.mean()

            if avg_err < best_err:
                best_err = avg_err
                best_gamma = gamma
                best_lam = lam

    return best_gamma, best_lam, best_err


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final Table A.3 replication")
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.005)
    parser.add_argument("--lam", type=float, default=0.0001)
    parser.add_argument("--exclude-self", action="store_true")
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--validate", action="store_true",
                        help="Run paper's validation to select (γ, λ) first")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--data", type=str,
                        default=str(DATA_DIR / "Final_aggregated_extended.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    df['observation_date'] = pd.to_datetime(df['observation_date'])
    mask = df['observation_date'] >= '2018-01-01'
    df = df[mask].reset_index(drop=True)
    dates = df['observation_date']

    target_col = 'CCLACBW027SBOG'
    feature_cols = [c for c in df.columns if c not in ['observation_date', target_col]]
    data_x = df[feature_cols].values.astype(float)
    data_y = df[target_col].values.astype(float)

    # Map paper dates to indices
    paper_dates_parsed = pd.to_datetime(PAPER_DATES)
    origin_indices = []
    for pd_date in paper_dates_parsed:
        idx = (dates - pd_date).abs().idxmin()
        assert idx + 12 <= len(df) - 1, \
            f"Origin {pd_date.date()} (idx={idx}) lacks 12 weeks of future data"
        origin_indices.append(idx)

    gamma = 0.0 if args.uniform else args.gamma
    lam = args.lam

    # ── Step 3: Paper's validation approach ─────────────────────────────────
    if args.validate:
        print("Running paper's validation approach...")
        t_val = origin_indices[0] - 12  # 12 weeks before first test origin
        print(f"  Validation origin: idx {t_val} = {dates.iloc[t_val].date()}")

        gamma_grid = [0, 1e-5, 1e-4, 1e-3, 5e-3, 0.01, 0.05, 0.1]
        lambda_grid = [1e-5, 1e-4, 1e-3, 0.01, 0.1]

        best_g, best_l, best_e = validate_hyperparams(
            data_x, data_y, t_val, 12, args.window, args.depth,
            gamma_grid, lambda_grid, args.exclude_self)

        print(f"  Best: γ={best_g}, λ={best_l}, val error={best_e:.4f}%")
        gamma = best_g
        lam = best_l

    print("\n" + "=" * 70)
    print("Final Replication: Gu et al. (2025) Table A.3")
    print("=" * 70)
    print(f"Data:        {len(df)} obs, {dates.iloc[0].date()} to {dates.iloc[-1].date()}")
    print(f"Origins:     {len(origin_indices)} ({PAPER_DATES[0]} to {PAPER_DATES[-1]})")
    print(f"Window:      l = {args.window}")
    print(f"Sig depth:   N = {args.depth}")
    print(f"Temperature: γ = {gamma}")
    print(f"Lambda:      λ = {lam}")
    print(f"Self-match:  {'excluded' if args.exclude_self else 'included (paper default)'}")
    print(f"Horizon:     ΔT = 12")

    start = time_mod.time()

    rows = []
    for i, t in enumerate(origin_indices):
        origin_date = dates.iloc[t]
        t0 = time_mod.time()

        if args.verbose:
            print(f"\n  Origin {i+1}/{len(origin_indices)}: {origin_date.date()} (idx={t})")

        preds, n_sel = forecast_origin(data_x, data_y, t, 12, args.window,
                                        args.depth, gamma, lam,
                                        args.exclude_self, args.verbose)
        actuals = data_y[t: t + 12]
        rel_errors = np.abs(preds - actuals) / np.abs(actuals) * 100

        avg_err = rel_errors.mean()
        sum_err = rel_errors.sum()
        date_str = origin_date.strftime('%Y-%m-%d')
        paper_entry = TABLE_A3.get(date_str, {})
        elapsed_origin = time_mod.time() - t0

        rows.append({
            'date': date_str,
            'our_avg_error': avg_err,
            'our_sum_error': sum_err,
            'paper_error': paper_entry.get('paper', np.nan),
            'arima_error': paper_entry.get('arima', np.nan),
        })

        if args.verbose:
            print(f"    Avg={avg_err:.4f}% Sum={sum_err:.4f}% "
                  f"(paper: {paper_entry.get('paper', 'N/A')}%) "
                  f"[{elapsed_origin:.1f}s, sel={n_sel}]")

    results = pd.DataFrame(rows)
    elapsed = time_mod.time() - start

    # ── Print comparison table ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Results: Side-by-Side Comparison with Paper")
    print("=" * 70)
    print(f"{'Date':<12} {'Paper %':>9} {'Ours (avg) %':>13} {'ARIMA %':>9}")
    print("-" * 56)
    for _, row in results.iterrows():
        paper_str = f"{row['paper_error']:.2f}" if not np.isnan(row['paper_error']) else "N/A"
        arima_str = f"{row['arima_error']:.2f}" if not np.isnan(row['arima_error']) else "N/A"
        print(f"{row['date']:<12} {paper_str:>9} {row['our_avg_error']:>13.4f} {arima_str:>9}")

    print("-" * 56)
    paper_mean = results['paper_error'].mean()
    arima_mean = results['arima_error'].mean()
    our_avg_mean = results['our_avg_error'].mean()

    print(f"{'MEAN':<12} {paper_mean:>9.4f} {our_avg_mean:>13.4f} {arima_mean:>9.4f}")

    print(f"\n  Paper mean:     {paper_mean:.4f}%")
    print(f"  Our mean (avg): {our_avg_mean:.4f}%")
    print(f"  ARIMA mean:     {arima_mean:.4f}%")
    print(f"  Ratio ours/paper: {our_avg_mean/paper_mean:.2f}x")

    valid = results.dropna(subset=['paper_error'])
    corr = valid['our_avg_error'].corr(valid['paper_error'])
    wins = (valid['our_avg_error'] <= valid['paper_error']).sum()
    print(f"  Correlation (ours vs paper): {corr:.4f}")
    print(f"  Origins where ours ≤ paper: {wins}/{len(valid)}")

    # Naive baseline
    naive_errors = []
    for t in origin_indices:
        last_val = data_y[t]
        errs = [abs(last_val - data_y[t+dt]) / abs(data_y[t+dt]) * 100
                for dt in range(1, 13)]
        naive_errors.append(np.mean(errs))
    naive_mean = np.mean(naive_errors)
    print(f"  Naive forecast mean: {naive_mean:.4f}%")

    print(f"\n  Elapsed: {elapsed:.1f}s")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = str(RESULTS_DIR / "final_results.csv")
    results.to_csv(out, index=False)
    print(f"  Results saved to: {out}")

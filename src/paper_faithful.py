"""
Paper-faithful implementation of Gu et al. (2025)
"Transportation Marketplace Rate Forecast Using Signature Transform"

Implements Algorithm B.1 (AdaWeight.Sig) and Algorithm B.2 (Adaptive Two-Step
LASSO) as written, with the consumer loans feature adaptation from the
Numerical Experiments section:

    Features = [x_τ, Sig^N(ŷ_{τ-l:τ})]   (not Sig^N(x_{τ-l:τ}))

Deviations from the paper are flagged with "DEVIATION:" comments.
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Objective did not converge.*")

import numpy as np
import pandas as pd
import iisignature
import tqdm
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sktime.dists_kernels import SignatureKernel
import os
from pathlib import Path

# Repo-relative data directory (../data from this file in src/).
DATA_DIR = Path(os.environ.get(
    "DATA_DIR", Path(__file__).resolve().parent.parent / "data"))


# ── Eq. (B.4): Signature kernel distance ─────────────────────────────────────

def sig_kernel_distance(path_a, path_b, depth):
    """d_Sig(a,b) = k(a,a) - 2k(a,b) + k(b,b)"""
    a = np.asarray(path_a, dtype=float).reshape(1, path_a.shape[0], -1)
    b = np.asarray(path_b, dtype=float).reshape(1, path_b.shape[0], -1)
    sk = SignatureKernel(level=depth)
    return float(sk(a, a)[0, 0] - 2 * sk(a, b)[0, 0] + sk(b, b)[0, 0])


# ── Algorithm B.1: AdaWeight.Sig ──────────────────────────────────────────────

def ada_weight_sig(delta_t, window, sig_depth, gamma, x, y, t):
    """
    Compute adaptive weight vector W^(Δt) per Algorithm B.1.

    Defines z_τ = (x_τ, y_{τ+Δt}).
    For each historical window, computes the signature kernel distance between
    z_{τ-l:τ} and the anchor z_{t-Δt-l : t-Δt}, then applies softmax weighting.

    In array indexing (0-based, exclusive end):
        anchor x: x[t-Δt-window : t-Δt]       (window elements)
        anchor y: y[t-window : t]              (= y_{s+Δt} for s in anchor range)
        hist x:   x[τ-window : τ]
        hist y:   y[τ-window+Δt : τ+Δt]       (= y_{s+Δt} for s in hist range)
    """
    anchor_x = x[t - delta_t - window: t - delta_t]
    anchor_y = y[t - window: t]
    anchor_z = np.concatenate([anchor_x, anchor_y], axis=1)

    distances = []
    for tau in tqdm.tqdm(range(window, t - delta_t + 1),
                         desc=f"  AdaWeight Δt={delta_t}"):
        hist_x = x[tau - window: tau]
        hist_y = y[tau - window + delta_t: tau + delta_t]
        hist_z = np.concatenate([hist_x, hist_y], axis=1)
        distances.append(sig_kernel_distance(hist_z, anchor_z, sig_depth))

    distances = np.array(distances)

    # w_τ = exp(-γ · δ_τ) / Σ exp(-γ · δ_τ)
    scaled = -gamma * distances
    scaled -= np.max(scaled)  # numerical stability
    w = np.exp(scaled)
    return w / w.sum()


# ── Feature construction ─────────────────────────────────────────────────────

def build_features(tau, x, y, window, sig_depth, consumer_loans=True,
                   time_augment=True):
    """
    Build feature vector for sample at (0-based) window-end index tau.

    Consumer loans adaptation (from Numerical Experiments section):
        [x_{τ-1}, Sig^N(y_{τ-l:τ})]
        where x_{τ-1} is the raw factor vector at the end of the window,
        and Sig^N is computed on the y-history over the window.

    General Algorithm B.2:
        Sig^N(x_{τ-l:τ})

    Time augmentation: prepend normalised time column before computing
    signature (justified by Theorem A.2).
    """
    if consumer_loans:
        y_path = y[tau - window: tau].copy()
        if time_augment:
            t_col = np.linspace(0, 1, window).reshape(-1, 1)
            y_path = np.concatenate([t_col, y_path], axis=1)
        sig_y = iisignature.sig(y_path, sig_depth)
        return np.concatenate([x[tau - 1], sig_y])
    else:
        x_path = x[tau - window: tau].copy()
        if time_augment:
            t_col = np.linspace(0, 1, window).reshape(-1, 1)
            x_path = np.concatenate([t_col, x_path], axis=1)
        return iisignature.sig(x_path, sig_depth)


# ── Algorithm B.2: Adaptive Two-Step LASSO with Signature Kernel ──────────────

def algorithm_b2(data_x, data_y, max_horizon, window, sig_depth, gamma,
                 consumer_loans=True, time_augment=True, uniform_weights=False):
    """
    Paper-faithful Algorithm B.2 for a single forecast origin at t = len(data).

    For Δt = 1, ..., ΔT:
        1. Regime identification: AdaWeight.Sig → W^(Δt)
        2. Weighted LASSO → θ_LASSO  (Eq. B.2, feature selection)
        3. Weighted OLS on support(θ_LASSO) → θ̄  (Eq. B.3, debiased refit)
        4. ŷ_{t+Δt} = features_t · θ̄

    DEVIATION: StandardScaler is applied to x and y before processing.
    The paper does not describe normalisation, but it is standard practice
    for LASSO and necessary given the vastly different feature scales.

    DEVIATION: λ is selected via LassoCV (TimeSeriesSplit) rather than a
    fixed train-validation split as the paper describes.

    Args:
        data_x: (T, d0) external features
        data_y: (T,) or (T, 1) target variable
        max_horizon: ΔT, maximum forecast horizon
        window: l, lookback window size
        sig_depth: N, signature truncation depth
        gamma: γ, softmax temperature for kernel weights
        consumer_loans: use [x_τ, Sig^N(y)] features (True) or Sig^N(x) (False)
        time_augment: prepend time coordinate to paths before signature
        uniform_weights: skip kernel computation, use equal weights (for fast testing)

    Returns:
        forecasts: (ΔT,) array of predictions ŷ_{t+1}, ..., ŷ_{t+ΔT}
        info: dict with per-horizon diagnostics
    """
    data_x = np.asarray(data_x, dtype=float)
    data_y = np.asarray(data_y, dtype=float).reshape(-1, 1)
    if data_x.ndim == 1:
        data_x = data_x.reshape(-1, 1)

    # DEVIATION: global standardisation (paper is silent on this)
    scaler_x = StandardScaler().fit(data_x)
    scaler_y = StandardScaler().fit(data_y)
    xs = scaler_x.transform(data_x)
    ys = scaler_y.transform(data_y)

    t = len(data_x)
    forecasts = np.zeros(max_horizon)
    info = {}

    for dt in range(1, max_horizon + 1):
        print(f"\n{'─'*55}")
        print(f" Horizon Δt = {dt}/{max_horizon}")
        print(f"{'─'*55}")

        # ── Step 1: AdaWeight.Sig (Algorithm B.1) ──
        if uniform_weights:
            n_w = t - dt - window + 1
            w = np.ones(n_w) / n_w
            print(f"  Weights: uniform ({n_w} samples)")
        else:
            w = ada_weight_sig(dt, window, sig_depth, gamma, xs, ys, t)
            top5 = np.argsort(w)[-5:][::-1]
            print(f"  Weights: top-5 indices {top5}, max w={w.max():.4f}")

        # ── Step 2: Build training set ──
        feats, tgts = [], []
        for tau in range(window, t - dt + 1):
            feats.append(build_features(tau, xs, ys, window, sig_depth,
                                        consumer_loans, time_augment))
            tgts.append(ys[tau + dt - 1, 0])

        X = np.array(feats)
        y_vec = np.array(tgts)
        print(f"  Design matrix: {X.shape[0]} samples × {X.shape[1]} features")

        # Apply weights: sqrt(w)·(y - X·θ) has the same argmin as w·(y - X·θ)²
        sw = np.sqrt(w).reshape(-1, 1)
        Xw = X * sw
        yw = y_vec * sw.ravel()

        # ── Step 3: LASSO – Eq. (B.2) ──
        # DEVIATION: LassoCV with TimeSeriesSplit instead of fixed λ
        tscv = TimeSeriesSplit(n_splits=5)
        lasso = LassoCV(cv=tscv, fit_intercept=False, max_iter=50000,
                        n_jobs=-1, alphas=np.logspace(-6, 1, 100))
        lasso.fit(Xw, yw)

        support = np.abs(lasso.coef_) > 1e-10
        n_sel = int(support.sum())
        print(f"  LASSO: selected {n_sel}/{X.shape[1]} features "
              f"(λ={lasso.alpha_:.6f})")

        # ── Step 4: OLS refit on support – Eq. (B.3) ──
        if n_sel > 0:
            theta_ols, residuals, rank, sv = np.linalg.lstsq(
                Xw[:, support], yw, rcond=None
            )
            theta = np.zeros(X.shape[1])
            theta[support] = theta_ols

            if rank < n_sel:
                print(f"  WARNING: OLS rank-deficient (rank={rank} < {n_sel})")
                cond = sv[0] / sv[-1] if len(sv) > 0 and sv[-1] > 0 else np.inf
                print(f"           condition number ≈ {cond:.2e}")
        else:
            print("  WARNING: No features selected; prediction will be ≈ 0")
            theta = lasso.coef_

        # ── Step 5: Predict ŷ_{t+Δt} = features_t · θ̄ ──
        feat_now = build_features(t, xs, ys, window, sig_depth,
                                  consumer_loans, time_augment)
        pred_scaled = feat_now @ theta
        pred = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
        forecasts[dt - 1] = pred

        print(f"  Prediction: {pred:.2f}")

        info[dt] = {
            'n_features': X.shape[1],
            'n_selected': n_sel,
            'lambda': lasso.alpha_,
            'prediction': pred,
            'condition_number': (sv[0] / sv[-1]) if n_sel > 0 and len(sv) > 0 and sv[-1] > 0 else None,
        }

    return forecasts, info


# ── Rolling evaluation (replicates Table A.3 methodology) ────────────────────

def rolling_evaluation(data_x, data_y, dates, test_origins, max_horizon,
                       window, sig_depth, gamma, consumer_loans=True,
                       time_augment=True, uniform_weights=False):
    """
    For each origin index t in test_origins:
        - Fit on data[:t], predict t+1 ... t+max_horizon
        - Compute average relative error over the horizon

    This replicates Table A.3's methodology:
        Error_t = (1/ΔT) Σ |ŷ_{t+Δt} - y_{t+Δt}| / |y_{t+Δt}|

    Args:
        test_origins: list of 0-based indices marking forecast origins.
                      Must satisfy t + max_horizon <= len(data) for each t.

    Returns:
        DataFrame with columns: date, avg_error_pct, per-horizon predictions
    """
    data_x = np.asarray(data_x, dtype=float)
    data_y = np.asarray(data_y, dtype=float).reshape(-1, 1)
    if data_x.ndim == 1:
        data_x = data_x.reshape(-1, 1)

    rows = []

    for i, t in enumerate(test_origins):
        assert t + max_horizon <= len(data_x), \
            f"Origin t={t} + horizon={max_horizon} exceeds data length {len(data_x)}"

        print(f"\n{'='*60}")
        print(f" Origin {i+1}/{len(test_origins)}: index={t}, "
              f"date={dates.iloc[t-1] if t > 0 else 'N/A'}")
        print(f"{'='*60}")

        # Fit scalers on training data only (no lookahead)
        sx = StandardScaler().fit(data_x[:t])
        sy = StandardScaler().fit(data_y[:t])
        xs = sx.transform(data_x[:t])
        ys = sy.transform(data_y[:t])

        preds_scaled = np.zeros(max_horizon)

        for dt in range(1, max_horizon + 1):
            # Weights
            if uniform_weights:
                n_w = t - dt - window + 1
                w = np.ones(n_w) / n_w
            else:
                w = ada_weight_sig(dt, window, sig_depth, gamma, xs, ys, t)

            # Training data
            feats, tgts = [], []
            for tau in range(window, t - dt + 1):
                feats.append(build_features(tau, xs, ys, window, sig_depth,
                                            consumer_loans, time_augment))
                tgts.append(ys[tau + dt - 1, 0])

            X = np.array(feats)
            y_vec = np.array(tgts)

            sw = np.sqrt(w).reshape(-1, 1)
            Xw, yw = X * sw, y_vec * sw.ravel()

            # LASSO + OLS refit
            tscv = TimeSeriesSplit(n_splits=5)
            lasso = LassoCV(cv=tscv, fit_intercept=False, max_iter=50000,
                            n_jobs=-1, alphas=np.logspace(-6, 1, 100))
            lasso.fit(Xw, yw)

            support = np.abs(lasso.coef_) > 1e-10
            n_sel = int(support.sum())

            if n_sel > 0:
                theta_ols, _, _, _ = np.linalg.lstsq(Xw[:, support], yw,
                                                      rcond=None)
                theta = np.zeros(X.shape[1])
                theta[support] = theta_ols
            else:
                theta = lasso.coef_

            feat_now = build_features(t, xs, ys, window, sig_depth,
                                      consumer_loans, time_augment)
            preds_scaled[dt - 1] = feat_now @ theta

        # Inverse transform and evaluate
        preds = sy.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
        actuals = data_y[t: t + max_horizon, 0]

        rel_errors = np.abs(preds - actuals) / np.abs(actuals) * 100
        avg_err = rel_errors.mean()

        print(f"  Avg error: {avg_err:.2f}%")
        for h in range(max_horizon):
            print(f"    Δt={h+1:2d}: pred={preds[h]:.2f}, "
                  f"actual={actuals[h]:.2f}, error={rel_errors[h]:.2f}%")

        rows.append({
            'date': dates.iloc[t - 1] if t > 0 else None,
            'avg_error_pct': avg_err,
            **{f'pred_{h+1}': preds[h] for h in range(max_horizon)},
            **{f'actual_{h+1}': actuals[h] for h in range(max_horizon)},
            **{f'error_{h+1}': rel_errors[h] for h in range(max_horizon)},
        })

    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import time as time_mod

    parser = argparse.ArgumentParser(
        description="Paper-faithful Gu et al. (2025) Algorithm B.2"
    )
    parser.add_argument("--horizon", type=int, default=12,
                        help="Max forecast horizon ΔT (default: 12)")
    parser.add_argument("--window", type=int, default=40,
                        help="Lookback window l (default: 40)")
    parser.add_argument("--depth", type=int, default=2,
                        help="Signature depth N (default: 2)")
    parser.add_argument("--gamma", type=float, default=0.01,
                        help="Temperature γ (default: 0.01)")
    parser.add_argument("--uniform-weights", action="store_true",
                        help="Skip kernel, use equal weights (fast mode)")
    parser.add_argument("--general", action="store_true",
                        help="Use Sig^N(x) features instead of [x_τ, Sig^N(y)]")
    parser.add_argument("--no-time-aug", action="store_true",
                        help="Disable time augmentation on paths")
    parser.add_argument("--rolling", action="store_true",
                        help="Run rolling evaluation (slow with kernel)")
    parser.add_argument("--n-origins", type=int, default=10,
                        help="Number of rolling origins (default: 10)")
    parser.add_argument("--data", type=str,
                        default=str(DATA_DIR / "Final_aggregated.csv"),
                        help="Path to CSV data file")
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.data)
    dates = pd.to_datetime(df['observation_date'])
    target_col = 'CCLACBW027SBOG'
    feature_cols = [c for c in df.columns
                    if c not in ['observation_date', target_col]]

    data_x = df[feature_cols].values
    data_y = df[target_col].values

    consumer_loans = not args.general
    time_aug = not args.no_time_aug

    print("=" * 60)
    print("Paper-faithful Algorithm B.2  (Gu et al., 2025)")
    print("=" * 60)
    print(f"Data:       {len(data_x)} obs × {data_x.shape[1]} features")
    print(f"Target:     {target_col}")
    print(f"Horizon:    ΔT = {args.horizon}")
    print(f"Window:     l  = {args.window}")
    print(f"Sig depth:  N  = {args.depth}")
    print(f"Temperature:γ  = {args.gamma}")
    print(f"Features:   {'[x_τ, Sig^N(y)]' if consumer_loans else 'Sig^N(x)'}")
    print(f"Time aug:   {time_aug}")
    print(f"Weights:    {'uniform (fast)' if args.uniform_weights else 'kernel-based'}")

    start = time_mod.time()

    if args.rolling:
        # Rolling evaluation: last n_origins weeks as origins,
        # each forecasting max_horizon steps ahead
        last_valid = len(data_x) - args.horizon
        origins = list(range(last_valid - args.n_origins + 1, last_valid + 1))

        results = rolling_evaluation(
            data_x, data_y, dates,
            test_origins=origins,
            max_horizon=args.horizon,
            window=args.window,
            sig_depth=args.depth,
            gamma=args.gamma,
            consumer_loans=consumer_loans,
            time_augment=time_aug,
            uniform_weights=args.uniform_weights,
        )

        print("\n" + "=" * 60)
        print("Rolling Evaluation Summary")
        print("=" * 60)
        print(results[['date', 'avg_error_pct']].to_string(index=False))
        print(f"\nOverall mean error: {results['avg_error_pct'].mean():.2f}%")

    else:
        # Single forecast from end of data
        forecasts, info = algorithm_b2(
            data_x, data_y,
            max_horizon=args.horizon,
            window=args.window,
            sig_depth=args.depth,
            gamma=args.gamma,
            consumer_loans=consumer_loans,
            time_augment=time_aug,
            uniform_weights=args.uniform_weights,
        )

        print("\n" + "=" * 60)
        print("Forecasts")
        print("=" * 60)
        last_actual = data_y[-1]
        print(f"Last known value: {last_actual:.2f} "
              f"({dates.iloc[-1].strftime('%Y-%m-%d')})")
        for i, f in enumerate(forecasts):
            d = info[i + 1]
            print(f"  Δt={i+1:2d}: ŷ = {f:8.2f}  "
                  f"(selected {d['n_selected']}/{d['n_features']} features, "
                  f"λ={d['lambda']:.6f})")

    elapsed = time_mod.time() - start
    print(f"\nElapsed: {elapsed:.1f}s")

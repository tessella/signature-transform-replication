"""
Phase 1: Test frequency alignment.
Rebuild dataset using Wednesday LAST values instead of weekly MEAN for daily series.
Compare both variants with our best model (γ=0.005, λ=0.0001).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '.')

from grid_search import run_single_origin, compute_distances
from sklearn.preprocessing import StandardScaler
import tqdm
import time
from pathlib import Path


# Repo-relative data directory (../data from this file in src/).
# Override with the DATA_DIR environment variable if needed.
import os
DATA_DIR = os.environ.get(
    "DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")
)


def build_dataset(agg_method='mean'):
    """
    Rebuild the consumer loans dataset with a specific aggregation method
    for daily series.

    agg_method: 'mean' (current), 'last', 'first', 'median'
    """
    # Daily series from yfinance (AMZN, SP500)
    amzn = pd.read_csv(f'{DATA_DIR}/AMZN_daily.csv', header=0, skiprows=[1, 2])
    amzn = amzn.rename(columns={'Adj Close': 'AMZN Adj Close', 'Price': 'Date'})
    amzn['Date'] = pd.to_datetime(amzn['Date'])
    amzn = amzn.set_index('Date')[['AMZN Adj Close']].apply(pd.to_numeric, errors='coerce')

    sp500 = pd.read_csv(f'{DATA_DIR}/SP500_daily.csv', header=0, skiprows=[1, 2])
    sp500 = sp500.rename(columns={'Adj Close': 'SP500 Adj Close', 'Price': 'Date'})
    sp500['Date'] = pd.to_datetime(sp500['Date'])
    sp500 = sp500.set_index('Date')[['SP500 Adj Close']].apply(pd.to_numeric, errors='coerce')

    # Daily FRED series
    brent = pd.read_csv(f'{DATA_DIR}/DCOILBRENTEU.csv', header=0)
    brent['observation_date'] = pd.to_datetime(brent['observation_date'])
    brent = brent.set_index('observation_date')
    brent['DCOILBRENTEU'] = pd.to_numeric(brent['DCOILBRENTEU'], errors='coerce')

    wti = pd.read_csv(f'{DATA_DIR}/DCOILWTICO.csv', header=0)
    wti['observation_date'] = pd.to_datetime(wti['observation_date'])
    wti = wti.set_index('observation_date')
    wti['DCOILWTICO'] = pd.to_numeric(wti['DCOILWTICO'], errors='coerce')

    cboe = pd.read_csv(f'{DATA_DIR}/OVXCLS.csv', header=0)
    cboe['observation_date'] = pd.to_datetime(cboe['observation_date'])
    cboe = cboe.set_index('observation_date')
    cboe['OVXCLS'] = pd.to_numeric(cboe['OVXCLS'], errors='coerce')

    # Weekly series (no aggregation needed)
    gas = pd.read_csv(f'{DATA_DIR}/US_reg_all_gas.csv', header=0)
    gas['observation_date'] = pd.to_datetime(gas['observation_date'])
    gas = gas.set_index('observation_date')
    gas['GASREGW'] = pd.to_numeric(gas['GASREGW'], errors='coerce')
    gas_weekly = gas[['GASREGW']].resample('W-WED').ffill()

    loans = pd.read_csv(f'{DATA_DIR}/loans_leases_banks.csv', header=0)
    loans['observation_date'] = pd.to_datetime(loans['observation_date'])
    loans = loans.set_index('observation_date')
    loans['TOTLL'] = pd.to_numeric(loans['TOTLL'], errors='coerce')
    loans_weekly = loans[['TOTLL']].resample('W-WED').last()

    bank_cr = pd.read_csv(f'{DATA_DIR}/bank_credit_all.csv', header=0)
    bank_cr['observation_date'] = pd.to_datetime(bank_cr['observation_date'])
    bank_cr = bank_cr.set_index('observation_date')
    bank_cr['TOTBKCR'] = pd.to_numeric(bank_cr['TOTBKCR'], errors='coerce')
    bank_cr_weekly = bank_cr[['TOTBKCR']].resample('W-WED').last()

    securities = pd.read_csv(f'{DATA_DIR}/SBCACBW027SBOG.csv', header=0)
    securities['observation_date'] = pd.to_datetime(securities['observation_date'])
    securities = securities.set_index('observation_date')
    securities['SBCACBW027SBOG'] = pd.to_numeric(securities['SBCACBW027SBOG'], errors='coerce')
    securities_weekly = securities[['SBCACBW027SBOG']].resample('W-WED').last()

    target = pd.read_csv(f'{DATA_DIR}/CCLACBW027SBOG.csv', header=0)
    target['observation_date'] = pd.to_datetime(target['observation_date'])
    target = target.set_index('observation_date')
    target['CCLACBW027SBOG'] = pd.to_numeric(target['CCLACBW027SBOG'], errors='coerce')
    target_weekly = target[['CCLACBW027SBOG']].resample('W-WED').last()

    # Aggregate daily series with specified method
    agg_func = agg_method
    brent_weekly = brent[['DCOILBRENTEU']].resample('W-WED').agg(agg_func)
    wti_weekly = wti[['DCOILWTICO']].resample('W-WED').agg(agg_func)
    cboe_weekly = cboe[['OVXCLS']].resample('W-WED').agg(agg_func)
    amzn_weekly = amzn[['AMZN Adj Close']].resample('W-WED').agg(agg_func)
    sp500_weekly = sp500[['SP500 Adj Close']].resample('W-WED').agg(agg_func)

    # Join all
    final = target_weekly.join([
        amzn_weekly, sp500_weekly, brent_weekly, wti_weekly,
        gas_weekly, loans_weekly, cboe_weekly, bank_cr_weekly, securities_weekly
    ], how='inner')

    final = final.dropna()
    return final


def evaluate_dataset(df, label, gamma=0.005, lam=0.0001, window=40, sig_depth=2,
                     max_horizon=12):
    """Run rolling evaluation on a dataset."""
    dates = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)

    # Reset index for array operations
    df = df.reset_index()
    dates = pd.to_datetime(df.iloc[:, 0])

    # Restrict to 2018+
    mask = dates >= '2018-01-01'
    df2 = df[mask].reset_index(drop=True)
    dates2 = pd.to_datetime(df2.iloc[:, 0])

    target_col = 'CCLACBW027SBOG'
    feature_cols = [c for c in df2.columns if c not in [df2.columns[0], target_col]]
    data_x = df2[feature_cols].values.astype(float)
    data_y = df2[target_col].values.astype(float).reshape(-1, 1)

    # Origins: every 3rd week from April to November 2023
    test_dates = dates2[(dates2 >= '2023-04-01') & (dates2 <= '2023-11-30')]
    origins = []
    for d in test_dates:
        idx = (dates2 == d).values.nonzero()[0]
        if len(idx) > 0 and idx[0] + max_horizon <= len(data_x):
            origins.append(int(idx[0]))

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Data: {len(data_x)} obs, Origins: {len(origins)}")
    print(f"{'='*60}")

    errors = []
    for i, t in enumerate(origins):
        sx = StandardScaler().fit(data_x[:t])
        sy = StandardScaler().fit(data_y[:t])
        xs = sx.transform(data_x[:t])
        ys = sy.transform(data_y[:t])

        # Compute distances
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

        if i % 5 == 0 or i == len(origins) - 1:
            print(f"  Origin {i+1}/{len(origins)} "
                  f"({dates2.iloc[t-1].strftime('%Y-%m-%d')}): {err:.2f}%  "
                  f"[running mean: {np.mean(errors):.3f}%]")

    mean_err = np.mean(errors)
    std_err = np.std(errors)
    print(f"\n  Result: {mean_err:.3f}% ± {std_err:.3f}%")
    return mean_err, std_err, errors


if __name__ == "__main__":
    start = time.time()

    methods = ['mean', 'last', 'median']
    results = {}

    for method in methods:
        print(f"\nBuilding dataset with agg_method='{method}'...")
        df = build_dataset(agg_method=method)
        print(f"  Shape: {df.shape}, date range: {df.index[0]} to {df.index[-1]}")

        mean_err, std_err, errs = evaluate_dataset(
            df, f"Aggregation: {method}", gamma=0.005, lam=0.0001
        )
        results[method] = (mean_err, std_err)

    # Also run with current dataset for comparison
    print(f"\nLoading original Final_aggregated.csv...")
    df_orig = pd.read_csv(f'{DATA_DIR}/Final_aggregated.csv')
    df_orig['observation_date'] = pd.to_datetime(df_orig['observation_date'])
    df_orig = df_orig.set_index('observation_date')
    mean_err, std_err, errs = evaluate_dataset(
        df_orig, "Original (pre-built)", gamma=0.005, lam=0.0001
    )
    results['original'] = (mean_err, std_err)

    elapsed = time.time() - start

    print("\n" + "=" * 60)
    print("FREQUENCY ALIGNMENT RESULTS")
    print("=" * 60)
    for method, (m, s) in sorted(results.items(), key=lambda x: x[1][0]):
        marker = " <-- BEST" if m == min(v[0] for v in results.values()) else ""
        print(f"  {method:12s}: {m:.3f}% ± {s:.3f}%{marker}")
    print(f"\n  Elapsed: {elapsed:.0f}s ({elapsed/60:.1f}m)")

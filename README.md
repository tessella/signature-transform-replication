# Signature-Transform Rate Forecasting — A Replication of Gu et al. (2025)

My attempt at a from-scratch replication of the forecasting method in:

> Gu, Y., Fan, J., Lyu, H., et al. (2025). *Transportation Marketplace Rate Forecast
> Using Signature Transform.* **INFORMS Journal on Applied Analytics** 55(5): 424–436.
> [doi:10.1287/inte.2023.0067](https://doi.org/10.1287/inte.2023.0067)

The paper proposes an **Adaptive Two-Step LASSO** (Algorithm B.2) that weights historical
windows via the signature-kernel distance to the most recent window, then fits a sparse
linear model on signature features. On a consumer-loans benchmark (FRED series
`CCLACBW027SBOG`) the authors report an average **0.31%** 12-week-ahead relative error.

In this repository I attempt to implement the algorithm exactly as written, apply it to the same public
benchmark, and report what is — and is not — reproducible.

## Results

| Model | 12-week-ahead MAPE | Note |
|-------|-------------------------:|--------------|
| Paper (Table A.3, claimed) | **0.31%** | Not reproducible from the public benchmark |
| **My replication** | **0.75%** | Collapses to a 1-nearest-neighbour predictor (see below) |
| ARIMA | 0.69% | Paper's own baseline |
| **Naive carry-forward** | **1.02%** | predict last value |
| Uniform-weight LASSO | 1.82% | Signature features without the kernel weighting |


My findings on the gap between 0.31% and 0.75%:

1. **The published algorithm degenerates to a last-value predictor.** Algorithm B.1's loop
   bounds make the anchor window match itself, leading to a signature-kernel distance of 0, so the
   softmax assigns weight ≈ 1.0 to the most recent training sample for any temperature
   γ > 0. The LASSO then fits a single point with a single feature. The signature transform,
   kernel weighting, and sparse regression are expensive decoration around what is, in
   effect, 1-nearest-neighbour explaining every degeneracy observed during testing (depth-2 ≡
   depth-3, window size irrelevant, γ and λ irrelevant past a threshold).

2. **A look-ahead-bias flaw is corrected via expanding-window normalisation.** Global
   `StandardScaler` over the whole series leaks future information into each rolling
   forecast. I refit the scaler on `data[:t]` at every origin so no future data touches a
   forecast.

It is worth noting that the best reproducible result, **0.75% MAPE**, does beats the 1.02% naive carry-forward
baseline. However, this is mechanistically trivial (predict the last value with a small linear
correction) and not the signature-based regime identification the paper claims. The paper's
**0.31% was _not_ reproducible** despite a faithful implementation, most likely because the
authors ran unspecified feature engineering on the 9 factors documented in Table A.2, or 
there is some sneaky lookahead bias in their implementation 

## Contents

```
src/
  paper_faithful.py       Algorithm B.1 (AdaWeight.Sig) + B.2 (two-step LASSO), as written
  grid_search.py          γ (kernel temperature) × λ (LASSO penalty) sweep, distance-cached
  phase1_frequency.py     Daily→weekly aggregation sensitivity (mean/last/median)
  phase2_window_depth.py  Signature window × depth sweep
  final_replication.py    Full 40-origin Table A.3 evaluation
docs/
  grid_search_log.md      Per-origin logs from every experiment
data/                     Public input series (see data/README.md for provenance)
results/                  Committed outputs backing the tables above
```

Per-origin results from every experiment are recorded in
[`docs/grid_search_log.md`](docs/grid_search_log.md). Here's a quick rundown
of the authors' suggested methodology:

For horizon Δt, form `z_τ = (x_τ, y_{τ+Δt})`. For each historical window
`z_{τ-l:τ}`, compute its signature-kernel distance to the anchor window
`z_{t-Δt-l:t-Δt}`, and turn distances into weights via a softmax with temperature γ
(`AdaWeight.Sig`, Algorithm B.1). Using these weights, solve a weighted LASSO for feature
selection, then refit OLS on the selected support (Algorithm B.2). For the consumer-loans
experiment the feature vector is the paper's adaptation `[x_τ, Sig^N(y_{τ-l:τ})]`.

## Running the repo

Requires Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 40-origin Table A.3 evaluation (~10 min)
python src/final_replication.py

# Algorithm on the full data range
python src/paper_faithful.py --n-origins 5

# Hyperparameter sweeps
python src/grid_search.py
python src/phase2_window_depth.py
```

Scripts resolve `data/` and `results/` relative to the repo, so they run from any working
directory. Override the data location with the `DATA_DIR` environment variable.

## Data

All inputs are public: FRED series plus daily AMZN / S&P 500 closes.
CSVs are committed under `data/`. See
[`data/README.md`](data/README.md) for series codes and provenance. The Gu et al. paper
itself is not redistributed here — see the DOI above.

## License

Code released under the [MIT License](LICENSE). Input data belongs to its respective
public sources (see `data/README.md`).

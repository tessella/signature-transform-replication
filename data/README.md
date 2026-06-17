# Data provenance

All series here are public.

`Final_aggregated.csv` / `Final_aggregated_extended.csv` feed into the model: the
target plus 9 external factors, aligned to a weekly (`W-WED`) grid. The `_extended` panel is
fetched through 2024-04-10 so all 40 Table A.3 origins have 12 weeks of future actuals.

| Column | Source | Code / ticker | Frequency |
|--------|--------|---------------|-----------|
| `CCLACBW027SBOG` (target) | FRED | Consumer loans, all commercial banks | weekly |
| `SBCACBW027SBOG` | FRED | Securities in bank credit | weekly |
| `TOTLL` | FRED | Total loans and leases, all commercial banks | weekly |
| `TOTBKCR` | FRED | Total bank credit, all commercial banks | weekly |
| `GASREGW` | FRED | US regular all-formulations gas price | weekly |
| `OVXCLS` | FRED | CBOE crude-oil volatility index | daily |
| `DCOILBRENTEU` | FRED | Brent crude spot | daily |
| `DCOILWTICO` | FRED | WTI crude spot | daily |
| `AMZN Adj Close` | Yahoo Finance | `AMZN` | daily |
| `SP500 Adj Close` | Yahoo Finance | `^GSPC` | daily |

Daily series are aggregated to weekly with `resample('W-WED')` (mean, except where a
last/median variant is tested in `phase1_frequency.py`).

## Refetching

FRED series: <https://fred.stlouisfed.org/series/CCLACBW027SBOG> (and the codes above). The
FRED API needs a free key; the prepared CSVs here remove that requirement for reproduction.
Market series can be re-pulled with any standard Yahoo Finance downloader.

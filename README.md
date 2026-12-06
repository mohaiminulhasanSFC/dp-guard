# dp-guard

Differential privacy for enterprise analytics and federated learning: release
statistics with a mathematical privacy guarantee, and **keep a ledger so the
agreed privacy budget is never exceeded**.

Two command-line tools and a Python API, depending only on NumPy.

| Tool | What it does |
|---|---|
| `dp-release` | Differentially private count, sum, mean and histogram of a CSV column; clipped Gaussian aggregation of model updates in the API |
| `dp-budget` | Privacy budget ledger that refuses overspending, plus epsilon accounting and noise calibration for repeated Gaussian mechanisms |

## Install

```
pip install git+https://github.com/mohaiminulhasanSFC/dp-guard
```

## Example: a budgeted set of releases

```
dp-budget init ledger.json --epsilon 1.0

dp-release --data demo.csv --column invoice_amount --stat mean \
           --lower 0 --upper 30000 --epsilon 0.5 --ledger ledger.json
dp-release --data demo.csv --column client --stat histogram \
           --epsilon 0.4 --ledger ledger.json
dp-release --data demo.csv --column days_overdue --stat mean \
           --lower 0 --upper 120 --epsilon 0.5 --ledger ledger.json
```

```
DP mean of 'invoice_amount' over 1998 records (epsilon=0.5):
  11276.0538
remaining budget: epsilon=0.5
...
refused: 'mean(days_overdue)' needs epsilon=0.5, delta=0 but only epsilon=0.1, delta=0 remain
```

The third query is refused, exits with status 1 and releases nothing.
`dp-budget status ledger.json` prints the full release history.

## Accounting for private training

```
dp-budget gaussian --noise-multiplier 4 --steps 20 --delta 1e-5
# (5.9899, 1e-05)-DP after 20 step(s) at noise multiplier 4

dp-budget calibrate --epsilon 3 --steps 20 --delta 1e-5
# noise multiplier 7.5923 gives (3, 1e-05)-DP over 20 step(s)
```

## Python API

```python
from dpguard import dp_mean, dp_aggregate, PrivacyLedger, gaussian_epsilon

ledger = PrivacyLedger(epsilon=1.0)
ledger.spend("mean salary", 0.25)            # raises BudgetExceeded when over budget
value = dp_mean(salaries, lower=0, upper=250_000, epsilon=0.25)

# private federated averaging: clip each client's update, add Gaussian noise
noisy_mean, n_clipped = dp_aggregate(client_updates, clip_norm=1.0, noise_multiplier=1.1)
epsilon = gaussian_epsilon(noise_multiplier=1.1, steps=rounds, delta=1e-5)
```

## What the guarantees assume

- Neighbouring datasets differ by replacing one record; the number of records
  is treated as public.
- Sum and mean clamp values to `[lower, upper]`. Choose the bounds from domain
  knowledge, not from the data.
- The ledger uses basic composition (epsilons and deltas add up).
- `gaussian` and `calibrate` use Renyi differential privacy composition for
  the Gaussian mechanism (Mironov, 2017) in closed form, without subsampling
  amplification. For sampled training the result is valid but conservative.
- Noise is generated with ordinary floating-point arithmetic, which has known
  weaknesses against a determined attacker (Mironov, 2012). Use a hardened
  library for high-assurance production releases.

## Research context

Part of the author's research on privacy-preserving machine learning for
enterprise decision systems. `dp_aggregate` is designed to plug into the
federated rounds of [fedenterprise](https://github.com/mohaiminulhasanSFC/fedenterprise).

## Development

```
pip install -e . pytest
pytest
```

MIT License.

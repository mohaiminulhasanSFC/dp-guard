"""dp-release - differentially private statistics and model-update aggregation.

Laplace-mechanism releases (count, sum, mean, histogram) for a column of a CSV
file, and clipped Gaussian aggregation of model updates for private federated
learning. Releases can be charged to a dp-budget ledger so an organisation
never exceeds its agreed privacy budget.

Adjacency: two datasets are neighbours when one record is replaced by another
(the number of records is treated as public).

Caveat: noise is drawn with ordinary floating-point arithmetic, which is known
to leak a little information in adversarial settings (Mironov, 2012). Use a
hardened library for high-assurance production releases.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from typing import Dict, Optional, Sequence

import numpy as np

from .accountant import BudgetExceeded, PrivacyLedger, gaussian_epsilon


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def _check_eps(epsilon):
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")


def clip_l2(vector, clip_norm: float) -> np.ndarray:
    """Scale ``vector`` down so its L2 norm is at most ``clip_norm``."""
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(v))
    return v if norm <= clip_norm else v * (clip_norm / norm)


def dp_count(values: Sequence[float], epsilon: float, at_least: Optional[float] = None,
             rng=None) -> float:
    """Noisy count of records with value >= ``at_least`` (sensitivity 1)."""
    _check_eps(epsilon)
    v = np.asarray(values, dtype=float)
    true = float(len(v) if at_least is None else np.sum(v >= at_least))
    return true + float(_rng(rng).laplace(scale=1.0 / epsilon))


def dp_sum(values, lower: float, upper: float, epsilon: float, rng=None) -> float:
    """Noisy sum of values clamped to [lower, upper] (sensitivity upper - lower)."""
    _check_eps(epsilon)
    if upper <= lower:
        raise ValueError("upper must be greater than lower")
    v = np.clip(np.asarray(values, dtype=float), lower, upper)
    return float(v.sum() + _rng(rng).laplace(scale=(upper - lower) / epsilon))


def dp_mean(values, lower: float, upper: float, epsilon: float, rng=None) -> float:
    """Noisy mean of values clamped to [lower, upper]."""
    _check_eps(epsilon)
    if upper <= lower:
        raise ValueError("upper must be greater than lower")
    v = np.clip(np.asarray(values, dtype=float), lower, upper)
    if len(v) == 0:
        raise ValueError("no values")
    noisy = v.mean() + _rng(rng).laplace(scale=(upper - lower) / (len(v) * epsilon))
    return float(np.clip(noisy, lower, upper))


def dp_histogram(categories: Sequence[str], epsilon: float, rng=None) -> Dict[str, float]:
    """Noisy counts per category. Replacing a record changes two bins, so the
    L1 sensitivity is 2. The category set itself is assumed to be public."""
    _check_eps(epsilon)
    counts = Counter(categories)
    r = _rng(rng)
    return {k: max(0.0, counts[k] + float(r.laplace(scale=2.0 / epsilon))) for k in sorted(counts)}


def dp_aggregate(updates, clip_norm: float, noise_multiplier: float, rng=None):
    """Differentially private mean of client model updates.

    Each update is clipped to L2 norm ``clip_norm``; Gaussian noise with
    standard deviation ``noise_multiplier * clip_norm`` is added to the sum,
    which is then divided by the number of clients (central DP, client-level).
    Returns ``(noisy_mean, number_of_clipped_updates)``.
    """
    if clip_norm <= 0 or noise_multiplier < 0:
        raise ValueError("clip_norm must be > 0 and noise_multiplier >= 0")
    U = [np.asarray(u, dtype=float) for u in updates]
    if not U:
        raise ValueError("no updates")
    n_clipped = sum(float(np.linalg.norm(u)) > clip_norm for u in U)
    total = np.sum([clip_l2(u, clip_norm) for u in U], axis=0)
    noise = _rng(rng).normal(scale=noise_multiplier * clip_norm, size=total.shape)
    return (total + noise) / len(U), int(n_clipped)


def _read_column(path, column):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"column '{column}' not found in {path}")
        return [row[column] for row in reader]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dp-release", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="CSV file")
    p.add_argument("--column", required=True)
    p.add_argument("--stat", required=True, choices=["count", "sum", "mean", "histogram"])
    p.add_argument("--epsilon", type=float, required=True)
    p.add_argument("--lower", type=float, help="lower clamp (sum, mean)")
    p.add_argument("--upper", type=float, help="upper clamp (sum, mean)")
    p.add_argument("--at-least", type=float, help="count only values >= this")
    p.add_argument("--ledger", help="dp-budget ledger to charge")
    p.add_argument("--label", help="ledger label (default: stat and column)")
    p.add_argument("--seed", type=int, help="fix the noise (testing only)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    try:
        raw = _read_column(args.data, args.column)
        if args.stat in ("sum", "mean") and (args.lower is None or args.upper is None):
            raise ValueError(f"--lower and --upper are required for {args.stat}")
        values = raw if args.stat == "histogram" else [float(x) for x in raw]

        ledger = None
        if args.ledger:  # charge first: no release if the budget is exhausted
            ledger = PrivacyLedger.load(args.ledger)
            ledger.spend(args.label or f"{args.stat}({args.column})", args.epsilon)

        rng = np.random.default_rng(args.seed) if args.seed is not None else None
        if args.stat == "count":
            result = dp_count(values, args.epsilon, args.at_least, rng)
        elif args.stat == "sum":
            result = dp_sum(values, args.lower, args.upper, args.epsilon, rng)
        elif args.stat == "mean":
            result = dp_mean(values, args.lower, args.upper, args.epsilon, rng)
        else:
            result = dp_histogram(values, args.epsilon, rng)
        if ledger:
            ledger.save(args.ledger)
    except BudgetExceeded as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out = {"stat": args.stat, "column": args.column, "epsilon": args.epsilon,
           "records": len(values), "value": result}
    if ledger:
        out["remaining_epsilon"] = ledger.remaining_epsilon
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"DP {args.stat} of '{args.column}' over {len(values)} records "
              f"(epsilon={args.epsilon:g}):")
        if isinstance(result, dict):
            for k, v in result.items():
                print(f"  {k}: {v:.1f}")
        else:
            print(f"  {result:.4f}")
        if ledger:
            print(f"remaining budget: epsilon={ledger.remaining_epsilon:g}")
    return 0


__all__ = ["clip_l2", "dp_count", "dp_sum", "dp_mean", "dp_histogram", "dp_aggregate",
           "gaussian_epsilon"]

if __name__ == "__main__":
    raise SystemExit(main())

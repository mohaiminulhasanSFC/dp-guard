"""dp-budget - privacy budget ledger and Gaussian-mechanism accountant.

Two jobs:

* a persistent ledger (JSON file) that records every differentially private
  release against a fixed (epsilon, delta) budget and refuses to overspend;
* closed-form accounting for repeated Gaussian mechanisms via Renyi
  differential privacy (Mironov, 2017).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional


class BudgetExceeded(Exception):
    """Raised when a release would exceed the remaining privacy budget."""


def gaussian_epsilon(noise_multiplier: float, steps: int, delta: float) -> float:
    """Epsilon after ``steps`` Gaussian mechanisms, each with noise std equal to
    ``noise_multiplier`` times the L2 sensitivity.

    One Gaussian mechanism satisfies (alpha, alpha / (2 sigma^2))-RDP. RDP adds
    up under composition and converts to (epsilon, delta)-DP by
    ``epsilon = rdp(alpha) + log(1/delta) / (alpha - 1)``. Minimising over
    alpha gives the closed form used here. No amplification by subsampling is
    assumed, so for sampled training (DP-SGD) this is a valid but loose bound.
    """
    if noise_multiplier <= 0 or steps < 1 or not 0 < delta < 1:
        raise ValueError("need noise_multiplier > 0, steps >= 1 and 0 < delta < 1")
    log_inv_delta = math.log(1.0 / delta)
    return steps / (2 * noise_multiplier ** 2) + math.sqrt(2 * steps * log_inv_delta) / noise_multiplier


def noise_for_epsilon(target_epsilon: float, steps: int, delta: float) -> float:
    """Smallest noise multiplier for which ``gaussian_epsilon`` <= target."""
    if target_epsilon <= 0 or steps < 1 or not 0 < delta < 1:
        raise ValueError("need target_epsilon > 0, steps >= 1 and 0 < delta < 1")
    b = math.sqrt(2 * steps * math.log(1.0 / delta))
    inv_sigma = (-b + math.sqrt(b * b + 2 * steps * target_epsilon)) / steps
    return 1.0 / inv_sigma


class PrivacyLedger:
    """Append-only record of privacy spending under basic composition
    (epsilons and deltas add up)."""

    def __init__(self, epsilon: float, delta: float = 0.0, entries: Optional[List[Dict]] = None):
        if epsilon <= 0 or delta < 0:
            raise ValueError("budget epsilon must be > 0 and delta >= 0")
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        self.entries: List[Dict] = list(entries or [])

    @property
    def spent_epsilon(self) -> float:
        return sum(e["epsilon"] for e in self.entries)

    @property
    def spent_delta(self) -> float:
        return sum(e["delta"] for e in self.entries)

    @property
    def remaining_epsilon(self) -> float:
        return max(0.0, self.epsilon - self.spent_epsilon)

    def can_spend(self, epsilon: float, delta: float = 0.0) -> bool:
        tol = 1e-12
        return (self.spent_epsilon + epsilon <= self.epsilon + tol
                and self.spent_delta + delta <= self.delta + tol)

    def spend(self, label: str, epsilon: float, delta: float = 0.0) -> Dict:
        if epsilon <= 0 or delta < 0:
            raise ValueError("epsilon must be > 0 and delta >= 0")
        if not self.can_spend(epsilon, delta):
            raise BudgetExceeded(
                f"'{label}' needs epsilon={epsilon:g}, delta={delta:g} but only "
                f"epsilon={self.remaining_epsilon:g}, "
                f"delta={max(0.0, self.delta - self.spent_delta):g} remain"
            )
        entry = {
            "label": label,
            "epsilon": float(epsilon),
            "delta": float(delta),
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.entries.append(entry)
        return entry

    def to_json(self) -> Dict:
        return {"budget": {"epsilon": self.epsilon, "delta": self.delta},
                "entries": self.entries}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "PrivacyLedger":
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(raw["budget"]["epsilon"], raw["budget"]["delta"], raw.get("entries"))

    def summary(self) -> str:
        lines = [
            f"budget    : epsilon={self.epsilon:g}, delta={self.delta:g}",
            f"spent     : epsilon={self.spent_epsilon:g}, delta={self.spent_delta:g}",
            f"remaining : epsilon={self.remaining_epsilon:g}, "
            f"delta={max(0.0, self.delta - self.spent_delta):g}",
        ]
        if self.entries:
            lines.append("releases  :")
            lines += [f"  {e['time']}  eps={e['epsilon']:<8g} delta={e['delta']:<8g} {e['label']}"
                      for e in self.entries]
        return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dp-budget", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("init", help="create a ledger with a total budget")
    i.add_argument("ledger")
    i.add_argument("--epsilon", type=float, required=True)
    i.add_argument("--delta", type=float, default=0.0)

    s = sub.add_parser("spend", help="record a release against the budget")
    s.add_argument("ledger")
    s.add_argument("--label", required=True)
    s.add_argument("--epsilon", type=float, required=True)
    s.add_argument("--delta", type=float, default=0.0)

    st = sub.add_parser("status", help="show budget, spending and history")
    st.add_argument("ledger")

    g = sub.add_parser("gaussian", help="epsilon for repeated Gaussian mechanisms")
    g.add_argument("--noise-multiplier", type=float, required=True)
    g.add_argument("--steps", type=int, default=1)
    g.add_argument("--delta", type=float, required=True)

    c = sub.add_parser("calibrate", help="noise multiplier needed for a target epsilon")
    c.add_argument("--epsilon", type=float, required=True)
    c.add_argument("--steps", type=int, default=1)
    c.add_argument("--delta", type=float, required=True)

    args = p.parse_args(argv)
    try:
        if args.cmd == "init":
            PrivacyLedger(args.epsilon, args.delta).save(args.ledger)
            print(f"created {args.ledger} with epsilon={args.epsilon:g}, delta={args.delta:g}")
        elif args.cmd == "spend":
            ledger = PrivacyLedger.load(args.ledger)
            ledger.spend(args.label, args.epsilon, args.delta)
            ledger.save(args.ledger)
            print(ledger.summary())
        elif args.cmd == "status":
            print(PrivacyLedger.load(args.ledger).summary())
        elif args.cmd == "gaussian":
            eps = gaussian_epsilon(args.noise_multiplier, args.steps, args.delta)
            print(f"({eps:.4f}, {args.delta:g})-DP after {args.steps} step(s) "
                  f"at noise multiplier {args.noise_multiplier:g}")
        elif args.cmd == "calibrate":
            sigma = noise_for_epsilon(args.epsilon, args.steps, args.delta)
            print(f"noise multiplier {sigma:.4f} gives ({args.epsilon:g}, {args.delta:g})-DP "
                  f"over {args.steps} step(s)")
    except BudgetExceeded as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

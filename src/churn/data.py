"""Synthetic customer-churn dataset and data-quality validation.

The generator encodes realistic relationships (short tenure, month-to-month
contracts, support tickets and price increases raise churn risk) so models have
real signal to learn and feature importances are interpretable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "support_tickets_90d", "logins_30d",
    "seats", "price_increase_pct", "nps_score",
]
CATEGORICAL_FEATURES = ["contract_type", "plan_tier", "region", "payment_method"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"

CATEGORIES = {
    "contract_type": ["month_to_month", "annual", "two_year"],
    "plan_tier": ["basic", "pro", "enterprise"],
    "region": ["na", "emea", "apac", "latam"],
    "payment_method": ["card", "invoice", "bank_transfer"],
}

RANGES = {
    "tenure_months": (0, 120),
    "monthly_charges": (0, 5000),
    "support_tickets_90d": (0, 100),
    "logins_30d": (0, 1000),
    "seats": (1, 10000),
    "price_increase_pct": (0, 100),
    "nps_score": (-100, 100),
}


def generate(n: int = 20_000, seed: int = 42, drift: float = 0.0) -> pd.DataFrame:
    """Create `n` customers. `drift` > 0 shifts the population (fewer logins, more
    tickets, bigger price increases) to simulate production data drifting from training."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(CATEGORIES["contract_type"], n, p=[0.5, 0.35, 0.15])
    tier = rng.choice(CATEGORIES["plan_tier"], n, p=[0.5, 0.35, 0.15])
    region = rng.choice(CATEGORIES["region"], n, p=[0.45, 0.3, 0.15, 0.1])
    payment = rng.choice(CATEGORIES["payment_method"], n, p=[0.6, 0.25, 0.15])

    tier_price = pd.Series(tier).map({"basic": 49, "pro": 199, "enterprise": 899}).to_numpy()
    seats = np.clip(rng.lognormal(1.5 + (tier == "enterprise") * 2, 0.8, n).astype(int), 1, 10000)
    tenure = np.clip(rng.exponential(24, n), 0, 120).round(1)
    monthly = np.clip(tier_price * (1 + 0.02 * seats) * rng.normal(1, 0.1, n), 10, 5000).round(2)
    tickets = rng.poisson(1.5 + 2 * drift, n)
    logins = np.clip(rng.normal(40 - 15 * drift, 18, n), 0, 1000).round()
    price_inc = np.clip(rng.choice([0, 0, 0, 5, 10, 15], n) + 8 * drift, 0, 100)
    nps = np.clip(rng.normal(25 - 3 * tickets, 25, n), -100, 100).round()

    logit = (
        -1.2
        + 1.4 * (contract == "month_to_month")
        - 0.9 * (contract == "two_year")
        - 0.035 * tenure
        + 0.35 * tickets
        - 0.03 * logins
        + 0.06 * price_inc
        - 0.012 * nps
        - 0.4 * (tier == "enterprise")
        + 0.3 * (payment == "card")
    )
    prob = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        "customer_id": [f"C{seed:03d}{i:06d}" for i in range(n)],
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "support_tickets_90d": tickets,
        "logins_30d": logins,
        "seats": seats,
        "price_increase_pct": price_inc,
        "nps_score": nps,
        "contract_type": contract,
        "plan_tier": tier,
        "region": region,
        "payment_method": payment,
        TARGET: churned,
    })


@dataclass
class ValidationReport:
    passed: bool
    errors: list[str]
    row_count: int


def validate(df: pd.DataFrame, require_target: bool = True, max_null_frac: float = 0.01) -> ValidationReport:
    """Schema and range checks run before training and in the batch scoring path."""
    errors: list[str] = []
    required = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        return ValidationReport(False, [f"missing columns: {missing}"], len(df))

    if len(df) == 0:
        errors.append("dataset is empty")
    for col in required:
        frac = df[col].isna().mean()
        if frac > max_null_frac:
            errors.append(f"{col}: {frac:.1%} nulls exceeds {max_null_frac:.0%}")
    for col, (lo, hi) in RANGES.items():
        bad = ((df[col] < lo) | (df[col] > hi)).sum()
        if bad:
            errors.append(f"{col}: {bad} values outside [{lo}, {hi}]")
    for col, allowed in CATEGORIES.items():
        unknown = set(df[col].dropna().unique()) - set(allowed)
        if unknown:
            errors.append(f"{col}: unexpected categories {sorted(unknown)}")
    if require_target:
        if not set(df[TARGET].dropna().unique()) <= {0, 1}:
            errors.append(f"{TARGET} must be binary 0/1")
        rate = df[TARGET].mean()
        if not 0.01 < rate < 0.99:
            errors.append(f"{TARGET} positive rate {rate:.3f} is degenerate")
    return ValidationReport(not errors, errors, len(df))

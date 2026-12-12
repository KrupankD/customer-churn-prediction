"""Reproduce the fictional subscription cohort bundled with this project."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "customers.csv"

def generate(size=4000):
    rng = np.random.default_rng(42)
    tenure = rng.integers(1, 73, size)
    monthly = rng.choice([0, 1], size, p=[0.4, 0.6])
    usage = rng.beta(2.5, 2, size) * 30
    tickets = rng.poisson(1.2, size).clip(0, 10)
    fee = rng.uniform(20, 125, size).round(2)
    days = usage.round().astype(int)
    log_odds = (-1.0 + 1.1 * monthly - 0.023 * tenure - 0.10 * (days - 15)
                + 0.46 * tickets + 0.009 * (fee - 70))
    return pd.DataFrame({
        "tenure_months": tenure, "monthly_fee": fee, "active_days": days,
        "support_tickets": tickets, "contract": np.where(monthly, "Monthly", "Annual"),
        "churn": rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    })

if __name__ == "__main__":
    generate().to_csv(DATA, index=False)

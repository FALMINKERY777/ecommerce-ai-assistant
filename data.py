import numpy as np
import pandas as pd
from datetime import date, timedelta

def make_data(n=750, seed=42):
    """Create reproducible dummy e-commerce order data (at least 500 rows)."""
    rng = np.random.default_rng(seed)
    today = date.today()
    start = today - timedelta(days=59)
    dates = pd.to_datetime([
        start + timedelta(days=int(x))
        for x in rng.integers(0, 60, size=n)
    ])
    categories = ["Electronics", "Clothing", "Home & Kitchen", "Sports", "Books"]
    regions = ["North", "South", "East", "West"]
    category = rng.choice(categories, size=n, p=[.25, .25, .20, .15, .15])
    region = rng.choice(regions, size=n)
    quantities = rng.integers(1, 5, size=n)
    unit_prices = []
    price_ranges = {
        "Electronics": (35, 450),
        "Clothing": (12, 100),
        "Home & Kitchen": (15, 180),
        "Sports": (10, 140),
        "Books": (6, 40),
    }
    for cat in category:
        low, high = price_ranges[cat]
        unit_prices.append(rng.uniform(low, high))
    revenue = np.round(np.array(unit_prices) * quantities, 2)
    df = pd.DataFrame({
        "order_id": [f"ORD-{i+1:04d}" for i in range(n)],
        "order_date": dates,
        "category": category,
        "region": region,
        "quantity": quantities,
        "revenue": revenue,
    })
    return df.sort_values("order_date").reset_index(drop=True)

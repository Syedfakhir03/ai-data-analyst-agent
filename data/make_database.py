"""Builds shop.db: a SYNTHETIC Malaysian online store (customers, products, orders).
The numbers are made up but follow realistic patterns (11.11 / 12.12 sales spikes,
Hari Raya bump, bigger cities buy more) so the agent has something meaningful to find.
Run: python data/make_database.py"""
import sqlite3
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
DB = "data/shop.db"

cities = ["Kuala Lumpur", "Petaling Jaya", "Shah Alam", "Johor Bahru", "Penang", "Ipoh", "Kota Kinabalu", "Kuching"]
city_weights = [0.25, 0.15, 0.12, 0.14, 0.12, 0.08, 0.07, 0.07]
customers = pd.DataFrame({
    "customer_id": range(1, 3001),
    "city": rng.choice(cities, 3000, p=city_weights),
    "signup_date": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 600, 3000), unit="D"),
    "channel": rng.choice(["Organic", "Facebook Ads", "Google Ads", "Referral"], 3000, p=[0.4, 0.25, 0.2, 0.15]),
})

catalog = {
    "Electronics": (["Wireless Earbuds", "Power Bank", "Smart Watch", "Phone Case", "USB-C Cable"], 30, 600),
    "Fashion": (["Baju Kurung", "Hijab", "Sneakers", "T-Shirt", "Handbag"], 20, 250),
    "Home": (["Rice Cooker", "Air Fryer", "Bedsheet Set", "Desk Lamp", "Water Bottle"], 15, 450),
    "Beauty": (["Sunscreen", "Lipstick", "Face Serum", "Shampoo", "Perfume"], 10, 200),
    "Groceries": (["Coffee Beans", "Dates (Kurma)", "Instant Noodles Box", "Cooking Oil", "Biscuit Tin"], 8, 80),
}
rows = []
for cat, (names, lo, hi) in catalog.items():
    for name in names:
        rows.append({"category": cat, "product_name": name, "unit_price": round(float(rng.uniform(lo, hi)), 2)})
products = pd.DataFrame(rows)
products.insert(0, "product_id", range(1, len(products) + 1))

# Daily order volume with weekly pattern and promo spikes.
days = pd.date_range("2024-01-01", "2025-12-31")
base = 25 + 0.02 * np.arange(len(days))          # slow growth
base *= np.where(days.day_of_week >= 5, 1.3, 1.0)   # weekends busier
for promo in ["2024-11-11", "2024-12-12", "2025-11-11", "2025-12-12"]:
    base[days == promo] *= 4
for raya_start in ["2024-03-25", "2025-03-15"]:  # weeks before Hari Raya
    base[(days >= raya_start) & (days < pd.Timestamp(raya_start) + pd.Timedelta(days=16))] *= 1.6
counts = rng.poisson(base)

city_boost = customers["city"].map(dict(zip(cities, [1.4, 1.2, 1.0, 1.1, 1.1, 0.8, 0.7, 0.7]))).to_numpy()
orders, items = [], []
order_id = 0
for day, n in zip(days, counts):
    eligible = customers.index[customers["signup_date"] <= day].to_numpy()
    if len(eligible) == 0:
        continue
    p = city_boost[eligible] / city_boost[eligible].sum()
    for cust in rng.choice(eligible, n, p=p):
        order_id += 1
        orders.append({"order_id": order_id, "customer_id": int(customers.at[cust, "customer_id"]),
                       "order_date": day.date().isoformat(),
                       "status": rng.choice(["Delivered", "Cancelled", "Returned"], p=[0.9, 0.06, 0.04]),
                       "payment_method": rng.choice(["Card", "Online Banking (FPX)", "E-wallet", "Cash on Delivery"], p=[0.3, 0.3, 0.3, 0.1])})
        for pid in rng.choice(products["product_id"], rng.integers(1, 4), replace=False):
            items.append({"order_id": order_id, "product_id": int(pid), "quantity": int(rng.integers(1, 4))})

with sqlite3.connect(DB) as con:
    customers.assign(signup_date=customers["signup_date"].dt.date.astype(str)).to_sql("customers", con, if_exists="replace", index=False)
    products.to_sql("products", con, if_exists="replace", index=False)
    pd.DataFrame(orders).to_sql("orders", con, if_exists="replace", index=False)
    pd.DataFrame(items).to_sql("order_items", con, if_exists="replace", index=False)
print(f"Wrote {DB}: {len(customers)} customers, {len(products)} products, {len(orders)} orders, {len(items)} order items")

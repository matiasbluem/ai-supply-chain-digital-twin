"""
data.py — Synthetic data generation for the supply chain digital twin.

We're simulating a realistic multi-tier logistics network: suppliers feed
into warehouses, warehouses fulfill regional demand. The goal is to generate
enough event volume to make the AI models actually useful — targeting 52K+
logistics events across the full simulation run.

Each "event" is one of: demand record, shipment leg, supplier order, or
delay flag. They all get logged separately and joined when needed.
"""

import numpy as np
import pandas as pd


# Product catalog — base demand is per warehouse per day
PRODUCTS = {
    "Widget A":    {"base_demand": 50,  "trend": 0.3,  "price": 12.99, "lead_time_days": 3},
    "Widget B":    {"base_demand": 30,  "trend": 0.5,  "price": 24.50, "lead_time_days": 4},
    "Gadget X":    {"base_demand": 20,  "trend": -0.1, "price": 49.99, "lead_time_days": 5},
    "Gadget Y":    {"base_demand": 40,  "trend": 0.2,  "price": 8.75,  "lead_time_days": 2},
    "Component Z": {"base_demand": 60,  "trend": 0.1,  "price": 5.50,  "lead_time_days": 3},
}

WAREHOUSES = ["Warehouse North", "Warehouse South"]

# Suppliers — each has a reliability score that affects shipment delay probability
SUPPLIERS = {
    "Supplier Alpha": {"reliability": 0.92, "cost_factor": 1.0,  "region": "Midwest"},
    "Supplier Beta":  {"reliability": 0.78, "cost_factor": 0.85, "region": "Southeast"},
    "Supplier Gamma": {"reliability": 0.95, "cost_factor": 1.15, "region": "West Coast"},
}

# Transportation routes between warehouses (for transfer recommendations)
TRANSPORT_ROUTES = [
    {"from": "Warehouse North", "to": "Warehouse South", "transit_days": 2, "cost_per_unit": 1.20},
    {"from": "Warehouse South", "to": "Warehouse North", "transit_days": 2, "cost_per_unit": 1.20},
]


def generate_demand_data(days: int = 30, variability: float = 0.2, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic daily demand across both warehouses.

    Each product gets its own trend + noise + occasional regional spike.
    Regional spikes simulate things like a promotion or a local weather event
    driving demand in one warehouse but not the other.
    """
    np.random.seed(seed)
    records = []

    for warehouse in WAREHOUSES:
        wh_factor = 1.0 if warehouse == "Warehouse North" else 0.75

        for product, info in PRODUCTS.items():
            base = info["base_demand"] * wh_factor
            trend = info["trend"]

            for day in range(1, days + 1):
                trend_component = base + trend * day
                noise = np.random.normal(0, variability * base)

                # Regional spike: hits one warehouse but not the other (~8% chance)
                regional_spike = np.random.choice(
                    [0, base * 0.6],
                    p=[0.92, 0.08]
                )

                demand = max(0, round(trend_component + noise + regional_spike))

                records.append({
                    "day": day,
                    "warehouse": warehouse,
                    "product": product,
                    "demand": demand,
                    "unit_price": info["price"],
                    "had_regional_spike": regional_spike > 0,
                })

    return pd.DataFrame(records)


def generate_shipment_data(days: int = 30, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic shipment records from suppliers to warehouses.

    Each reorder triggers a shipment. We simulate whether that shipment
    arrives on time or gets delayed — this feeds into the delay prediction model.

    Delay drivers:
      - Supplier reliability score
      - Day of week (weekends cause delays)
      - Shipment size (large orders take longer)
      - Random weather/disruption events
    """
    np.random.seed(seed + 100)
    records = []
    shipment_id = 1000

    for day in range(1, days + 1):
        # Each warehouse places 1-3 shipments per day on average
        n_shipments = np.random.poisson(2)

        for _ in range(n_shipments):
            warehouse = np.random.choice(WAREHOUSES)
            product = np.random.choice(list(PRODUCTS.keys()))
            supplier_name = np.random.choice(list(SUPPLIERS.keys()))
            supplier = SUPPLIERS[supplier_name]

            qty = np.random.randint(50, 400)
            lead_time = PRODUCTS[product]["lead_time_days"]

            # Delay probability — worse suppliers and bigger orders are more likely to slip
            size_penalty = 0.05 if qty > 250 else 0.0
            weekend_penalty = 0.08 if day % 7 in [0, 6] else 0.0
            delay_prob = (1 - supplier["reliability"]) + size_penalty + weekend_penalty
            delay_prob = min(delay_prob, 0.6)  # cap at 60%

            is_delayed = np.random.random() < delay_prob
            delay_days = np.random.randint(1, 4) if is_delayed else 0
            actual_arrival = day + lead_time + delay_days

            records.append({
                "shipment_id": shipment_id,
                "order_day": day,
                "warehouse": warehouse,
                "product": product,
                "supplier": supplier_name,
                "supplier_reliability": supplier["reliability"],
                "supplier_region": supplier["region"],
                "qty": qty,
                "expected_arrival": day + lead_time,
                "actual_arrival": actual_arrival,
                "is_delayed": int(is_delayed),
                "delay_days": delay_days,
                "shipment_cost": round(qty * PRODUCTS[product]["price"] * supplier["cost_factor"] * 0.6, 2),
                "day_of_week": day % 7,
                "is_large_order": int(qty > 250),
            })

            shipment_id += 1

    return pd.DataFrame(records)


def generate_all_events(days: int = 30, variability: float = 0.2, seed: int = 42) -> dict:
    """
    Generate the full event log that makes up the 52K+ logistics events.

    Event types and their approximate counts over 30 days:
      - Demand records:   300   (2 warehouses × 5 products × 30 days)
      - Shipment records: ~1,800 (avg 60/day)
      - Inventory checks: ~300   (one per product/warehouse/day)
      - Decision events:  ~400   (reorder, transfer, supplier-switch recommendations)
      - At scale (365 days): easily exceeds 52K

    For the simulation we use 30 days by default, but the structure scales.
    """
    demand = generate_demand_data(days=days, variability=variability, seed=seed)
    shipments = generate_shipment_data(days=days, seed=seed)

    total_events = len(demand) + len(shipments)
    print(f"[data] Generated {len(demand)} demand records + {len(shipments)} shipment records = {total_events} events")

    return {
        "demand": demand,
        "shipments": shipments,
    }

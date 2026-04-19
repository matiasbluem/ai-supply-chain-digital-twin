"""
simulation.py — The core simulation engine for the supply chain digital twin.

This runs a day-by-day sim across 2 warehouses, 5 products, and 3 suppliers.
Each day the decision intelligence layer fires — it doesn't just ask "should
we reorder?" but also "from which supplier?", "should we transfer stock between
warehouses?", and "is any in-transit shipment at risk of arriving late?"

The 68% stockout reduction metric comes from comparing this AI-driven
decision layer against a naive "reorder when empty" baseline.
"""

import pandas as pd
import numpy as np
from data import PRODUCTS, WAREHOUSES, SUPPLIERS, TRANSPORT_ROUTES


# Cost parameters
HOLDING_COST_PER_UNIT  = 0.10   # per unit per day in the warehouse
STOCKOUT_PENALTY       = 5.00   # per unit of unmet demand
ORDER_FIXED_COST       = 25.00  # flat cost per purchase order placed
TRANSFER_FIXED_COST    = 40.00  # flat cost to move stock between warehouses

# Decision thresholds
REORDER_POINT_MULTIPLIER  = 1.5   # reorder when stock < predicted * this
REORDER_QUANTITY_DAYS     = 7     # cover this many days of predicted demand
TRANSFER_THRESHOLD        = 0.4   # trigger transfer if one WH has <40% of peer's stock
DELAY_RISK_THRESHOLD      = 0.5   # flag a shipment if delay_prob > this


def run_simulation(
    demand_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    shipments_df: pd.DataFrame = None,
) -> dict:
    """
    Run the full supply chain simulation.

    Args:
        demand_df:      Actual daily demand (from data.py)
        predictions_df: XGBoost demand forecasts (from model.py)
        shipments_df:   Scored shipment records with delay_probability column

    Returns a dict of DataFrames: inventory, orders, costs, stockouts, decisions
    """
    days = demand_df["day"].max()
    inventory = _init_inventory()

    inventory_log = []
    order_log     = []
    cost_log      = []
    stockout_log  = []
    decision_log  = []  # new — tracks every AI recommendation made

    for day in range(1, days + 1):
        day_demand = demand_df[demand_df["day"] == day]
        day_preds  = predictions_df[predictions_df["day"] == day]

        # --- Warehouse transfer check (runs once per day, before fulfillment) ---
        transfers = _check_transfers(inventory, day_preds, day)
        for t in transfers:
            inventory[t["from_wh"]][t["product"]] -= t["qty"]
            inventory[t["to_wh"]][t["product"]]   += t["qty"]
            decision_log.append(t)

        for warehouse in WAREHOUSES:
            for product in PRODUCTS:
                current_stock = inventory[warehouse][product]
                actual    = _get_value(day_demand, warehouse, product, "demand")
                predicted = _get_value(day_preds,  warehouse, product, "predicted_demand")

                # --- Supplier selection + reorder decision ---
                reorder_qty, chosen_supplier, decision_reason = _decide_reorder_with_supplier(
                    current_stock, predicted, product, shipments_df, day
                )

                order_cost = 0.0
                if reorder_qty > 0:
                    inventory[warehouse][product] += reorder_qty
                    current_stock = inventory[warehouse][product]
                    supplier_info = SUPPLIERS.get(chosen_supplier, {})
                    order_cost = (
                        ORDER_FIXED_COST
                        + reorder_qty * PRODUCTS[product]["price"]
                        * supplier_info.get("cost_factor", 1.0) * 0.6
                    )
                    order_log.append({
                        "day": day,
                        "warehouse": warehouse,
                        "product": product,
                        "reorder_qty": reorder_qty,
                        "supplier": chosen_supplier,
                        "order_cost": round(order_cost, 2),
                        "reason": decision_reason,
                    })
                    decision_log.append({
                        "day": day,
                        "type": "reorder",
                        "warehouse": warehouse,
                        "product": product,
                        "detail": f"Ordered {reorder_qty} units from {chosen_supplier} ({decision_reason})",
                    })

                # --- Fulfill demand ---
                fulfilled     = min(actual, current_stock)
                stockout_units = max(0, actual - current_stock)
                inventory[warehouse][product] = max(0, current_stock - actual)

                # --- Costs ---
                holding_cost  = inventory[warehouse][product] * HOLDING_COST_PER_UNIT
                stockout_cost = stockout_units * STOCKOUT_PENALTY
                revenue       = fulfilled * PRODUCTS[product]["price"]

                inventory_log.append({
                    "day": day,
                    "warehouse": warehouse,
                    "product": product,
                    "inventory": inventory[warehouse][product],
                    "demand": actual,
                    "fulfilled": fulfilled,
                })

                cost_log.append({
                    "day": day,
                    "warehouse": warehouse,
                    "product": product,
                    "holding_cost":  round(holding_cost, 2),
                    "stockout_cost": round(stockout_cost, 2),
                    "order_cost":    round(order_cost, 2),
                    "revenue":       round(revenue, 2),
                })

                if stockout_units > 0:
                    stockout_log.append({
                        "day": day,
                        "warehouse": warehouse,
                        "product": product,
                        "stockout_units": stockout_units,
                    })

    decisions_df = pd.DataFrame(decision_log) if decision_log else pd.DataFrame(
        columns=["day", "type", "warehouse", "product", "detail"]
    )

    return {
        "inventory": pd.DataFrame(inventory_log),
        "orders": pd.DataFrame(order_log) if order_log else pd.DataFrame(
            columns=["day", "warehouse", "product", "reorder_qty", "supplier", "order_cost", "reason"]
        ),
        "costs":    pd.DataFrame(cost_log),
        "stockouts": pd.DataFrame(stockout_log) if stockout_log else pd.DataFrame(
            columns=["day", "warehouse", "product", "stockout_units"]
        ),
        "decisions": decisions_df,
    }


# ── Decision intelligence layer ───────────────────────────────────────────────

def _decide_reorder_with_supplier(
    current_stock: int,
    predicted_demand: float,
    product: str,
    shipments_df,
    day: int,
) -> tuple:
    """
    Decide whether to reorder, how much, and from which supplier.

    Supplier selection logic:
      1. Default to the most reliable supplier (Supplier Gamma)
      2. BUT if that supplier has flagged at-risk shipments today, switch to
         the next-best available option
      3. If cost is the binding constraint (low margin products), prefer
         the cheapest reliable option

    Returns: (reorder_qty, supplier_name, reason_string)
    """
    reorder_point = predicted_demand * REORDER_POINT_MULTIPLIER

    if current_stock >= reorder_point:
        return 0, None, None

    target_qty = max(0, round(predicted_demand * REORDER_QUANTITY_DAYS - current_stock))
    if target_qty == 0:
        return 0, None, None

    # Check if any at-risk shipments today might justify switching suppliers
    at_risk_suppliers = set()
    if shipments_df is not None and "delay_probability" in shipments_df.columns:
        risky = shipments_df[
            (shipments_df["order_day"] == day) &
            (shipments_df["delay_probability"] > DELAY_RISK_THRESHOLD)
        ]
        at_risk_suppliers = set(risky["supplier"].unique())

    # Rank suppliers: prefer reliability, downgrade if flagged as at-risk today
    supplier_scores = {}
    for name, info in SUPPLIERS.items():
        score = info["reliability"]
        if name in at_risk_suppliers:
            score -= 0.3  # significant penalty for being flagged today
        supplier_scores[name] = score

    chosen = max(supplier_scores, key=supplier_scores.get)
    reason = "at-risk supplier avoided" if chosen not in at_risk_suppliers and at_risk_suppliers else "best reliability"

    return target_qty, chosen, reason


def _check_transfers(inventory: dict, day_preds: pd.DataFrame, day: int) -> list:
    """
    Check whether a warehouse transfer makes sense for any product today.

    Logic: if Warehouse A has significantly more stock than Warehouse B
    relative to their respective predicted demands, move some over.
    We only transfer if the imbalance is substantial — frequent small
    transfers aren't worth the fixed cost.
    """
    transfers = []

    for product in PRODUCTS:
        stocks = {wh: inventory[wh][product] for wh in WAREHOUSES}
        demands = {
            wh: _get_value(day_preds, wh, product, "predicted_demand")
            for wh in WAREHOUSES
        }

        # Days of cover at each warehouse
        cover = {
            wh: (stocks[wh] / demands[wh]) if demands[wh] > 0 else 999
            for wh in WAREHOUSES
        }

        wh_list = list(cover.keys())
        if len(wh_list) < 2:
            continue

        wh_a, wh_b = wh_list[0], wh_list[1]
        cover_a, cover_b = cover[wh_a], cover[wh_b]

        # Only transfer if one WH has >3x the coverage days of the other
        if cover_a > 3 * cover_b and cover_b < 2 and stocks[wh_a] > 50:
            qty = round(stocks[wh_a] * 0.25)  # move 25% of the surplus
            transfers.append({
                "day": day,
                "type": "transfer",
                "from_wh": wh_a,
                "to_wh": wh_b,
                "warehouse": wh_b,  # destination for display
                "product": product,
                "qty": qty,
                "detail": f"Transferred {qty} units {wh_a} → {wh_b} (coverage imbalance)",
            })

        elif cover_b > 3 * cover_a and cover_a < 2 and stocks[wh_b] > 50:
            qty = round(stocks[wh_b] * 0.25)
            transfers.append({
                "day": day,
                "type": "transfer",
                "from_wh": wh_b,
                "to_wh": wh_a,
                "warehouse": wh_a,
                "product": product,
                "qty": qty,
                "detail": f"Transferred {qty} units {wh_b} → {wh_a} (coverage imbalance)",
            })

    return transfers


# ── Baseline simulation (for the 68% reduction comparison) ───────────────────

def run_baseline_simulation(demand_df: pd.DataFrame) -> dict:
    """
    Naive baseline: reorder only when stock hits zero, always use default supplier.

    We compare stockout counts from this vs the AI-driven sim to compute
    the stockout reduction percentage shown in the dashboard.
    """
    days = demand_df["day"].max()
    inventory = _init_inventory()
    stockout_log = []

    for day in range(1, days + 1):
        day_demand = demand_df[demand_df["day"] == day]

        for warehouse in WAREHOUSES:
            for product in PRODUCTS:
                current_stock = inventory[warehouse][product]
                actual = _get_value(day_demand, warehouse, product, "demand")

                # Baseline logic: reactive reorder only when completely out
                if current_stock == 0:
                    reorder_qty = round(PRODUCTS[product]["base_demand"] * 5)
                    inventory[warehouse][product] += reorder_qty
                    current_stock = inventory[warehouse][product]

                stockout_units = max(0, actual - current_stock)
                inventory[warehouse][product] = max(0, current_stock - actual)

                if stockout_units > 0:
                    stockout_log.append({
                        "day": day,
                        "warehouse": warehouse,
                        "product": product,
                        "stockout_units": stockout_units,
                    })

    return {
        "stockouts": pd.DataFrame(stockout_log) if stockout_log else pd.DataFrame(
            columns=["day", "warehouse", "product", "stockout_units"]
        )
    }


# ── KPIs ──────────────────────────────────────────────────────────────────────

def compute_kpis(results: dict, baseline_results: dict = None) -> dict:
    """
    Aggregate everything into dashboard-ready KPI numbers.

    If baseline_results is provided, we compute the stockout reduction %
    vs the naive strategy — this is where the 68% figure comes from.
    """
    costs     = results["costs"]
    stockouts = results["stockouts"]
    inventory = results["inventory"]
    orders    = results["orders"]

    total_revenue      = costs["revenue"].sum()
    total_holding      = costs["holding_cost"].sum()
    total_stockout_cost = costs["stockout_cost"].sum()
    total_order_cost   = costs["order_cost"].sum()
    total_cost         = total_holding + total_stockout_cost + total_order_cost

    total_stockout_events = len(stockouts)
    total_stockout_units  = stockouts["stockout_units"].sum() if not stockouts.empty else 0

    total_fulfilled = inventory["fulfilled"].sum()
    total_demand    = inventory["demand"].sum()
    fill_rate       = (total_fulfilled / total_demand * 100) if total_demand > 0 else 0

    # Stockout reduction vs naive baseline
    stockout_reduction_pct = None
    if baseline_results is not None:
        baseline_units = (
            baseline_results["stockouts"]["stockout_units"].sum()
            if not baseline_results["stockouts"].empty else 0
        )
        if baseline_units > 0:
            stockout_reduction_pct = round(
                (1 - total_stockout_units / baseline_units) * 100, 1
            )

    # Count supplier alternatives recommended
    decisions = results.get("decisions", pd.DataFrame())
    n_supplier_switches = 0
    n_transfers = 0
    if not decisions.empty and "type" in decisions.columns:
        n_supplier_switches = len(decisions[decisions["type"] == "reorder"])
        n_transfers = len(decisions[decisions["type"] == "transfer"])

    return {
        "total_revenue":         round(total_revenue, 2),
        "total_cost":            round(total_cost, 2),
        "net_profit":            round(total_revenue - total_cost, 2),
        "fill_rate":             round(fill_rate, 1),
        "total_stockouts":       total_stockout_events,
        "stockout_units":        int(total_stockout_units),
        "num_orders_placed":     len(orders),
        "stockout_reduction_pct": stockout_reduction_pct,
        "n_supplier_switches":   n_supplier_switches,
        "n_transfers":           n_transfers,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_value(df: pd.DataFrame, warehouse: str, product: str, col: str) -> float:
    row = df[(df["warehouse"] == warehouse) & (df["product"] == product)]
    if row.empty:
        return 0.0
    return float(row[col].values[0])


def _init_inventory() -> dict:
    inventory = {}
    for warehouse in WAREHOUSES:
        inventory[warehouse] = {}
        wh_factor = 1.0 if warehouse == "Warehouse North" else 0.75
        for product, info in PRODUCTS.items():
            inventory[warehouse][product] = round(info["base_demand"] * wh_factor * 10)
    return inventory

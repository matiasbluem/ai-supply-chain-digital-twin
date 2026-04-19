"""
utils.py — Chart builders and formatting helpers.

Keeping all the Plotly stuff here so app.py stays readable.
Each function takes a DataFrame and returns a Figure — straightforward.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def format_currency(value: float) -> str:
    if value >= 0:
        return f"${value:,.2f}"
    return f"-${abs(value):,.2f}"


def format_percent(value: float) -> str:
    return f"{value:.1f}%"


def plot_inventory_over_time(inventory_df: pd.DataFrame, warehouse: str, product: str):
    df = inventory_df[
        (inventory_df["warehouse"] == warehouse) &
        (inventory_df["product"] == product)
    ].copy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["day"], y=df["inventory"],
        name="Inventory",
        line=dict(color="#2196F3", width=2),
        fill="tozeroy",
        fillcolor="rgba(33, 150, 243, 0.1)"
    ))
    fig.add_trace(go.Scatter(
        x=df["day"], y=df["demand"],
        name="Demand",
        line=dict(color="#F44336", width=2, dash="dash")
    ))
    fig.update_layout(
        title=f"Inventory vs Demand — {product} @ {warehouse}",
        xaxis_title="Day", yaxis_title="Units",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_demand_vs_predicted(predictions_df: pd.DataFrame, warehouse: str, product: str):
    df = predictions_df[
        (predictions_df["warehouse"] == warehouse) &
        (predictions_df["product"] == product)
    ].copy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["day"], y=df["demand"],
        name="Actual Demand",
        line=dict(color="#4CAF50", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=df["day"], y=df["predicted_demand"],
        name="XGBoost Forecast",
        line=dict(color="#FF9800", width=2, dash="dot")
    ))
    fig.update_layout(
        title=f"Actual vs Forecast — {product} @ {warehouse}",
        xaxis_title="Day", yaxis_title="Units",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_daily_costs(costs_df: pd.DataFrame):
    daily = costs_df.groupby("day")[["holding_cost", "stockout_cost", "order_cost"]].sum().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Holding",  x=daily["day"], y=daily["holding_cost"],  marker_color="#42A5F5"))
    fig.add_trace(go.Bar(name="Stockout", x=daily["day"], y=daily["stockout_cost"], marker_color="#EF5350"))
    fig.add_trace(go.Bar(name="Orders",   x=daily["day"], y=daily["order_cost"],    marker_color="#66BB6A"))

    fig.update_layout(
        barmode="stack",
        title="Daily Cost Breakdown",
        xaxis_title="Day", yaxis_title="Cost ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_stockouts_by_product(stockouts_df: pd.DataFrame):
    if stockouts_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No stockouts — the AI decision layer held the line. 🎉",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=14)
        )
        fig.update_layout(height=300, title="Stockouts by Product")
        return fig

    agg = stockouts_df.groupby("product")["stockout_units"].sum().reset_index()
    agg = agg.sort_values("stockout_units", ascending=False)

    fig = px.bar(
        agg, x="product", y="stockout_units",
        color="stockout_units", color_continuous_scale="Reds",
        title="Total Stockout Units by Product",
        labels={"stockout_units": "Units Short", "product": "Product"}
    )
    fig.update_layout(
        height=350, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
    )
    return fig


def plot_revenue_vs_cost(costs_df: pd.DataFrame):
    daily_rev  = costs_df.groupby("day")["revenue"].sum().reset_index()
    daily_cost = (
        costs_df.groupby("day")[["holding_cost", "stockout_cost", "order_cost"]]
        .sum().sum(axis=1).reset_index()
    )
    daily_cost.columns = ["day", "total_cost"]

    merged = daily_rev.merge(daily_cost, on="day")
    merged["cum_revenue"] = merged["revenue"].cumsum()
    merged["cum_cost"]    = merged["total_cost"].cumsum()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=merged["day"], y=merged["cum_revenue"],
        name="Cumulative Revenue",
        line=dict(color="#4CAF50", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=merged["day"], y=merged["cum_cost"],
        name="Cumulative Cost",
        line=dict(color="#F44336", width=2, dash="dash")
    ))
    fig.update_layout(
        title="Cumulative Revenue vs Cost",
        xaxis_title="Day", yaxis_title="Amount ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_delay_risk(shipments_df: pd.DataFrame):
    """
    Bar chart of shipment delay probability by supplier.
    Helps visualize which suppliers are flagged most often as at-risk.
    """
    if shipments_df.empty or "delay_probability" not in shipments_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No shipment data available.", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False)
        return fig

    agg = (
        shipments_df.groupby("supplier")
        .agg(avg_delay_prob=("delay_probability", "mean"),
             pct_delayed=("is_delayed", "mean"),
             total_shipments=("shipment_id", "count"))
        .reset_index()
    )
    agg["avg_delay_prob_pct"] = (agg["avg_delay_prob"] * 100).round(1)
    agg["pct_delayed_pct"]    = (agg["pct_delayed"]    * 100).round(1)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Actual Delay Rate",
        x=agg["supplier"], y=agg["pct_delayed_pct"],
        marker_color="#EF5350"
    ))
    fig.add_trace(go.Bar(
        name="Predicted Delay Prob (avg)",
        x=agg["supplier"], y=agg["avg_delay_prob_pct"],
        marker_color="#FF9800"
    ))
    fig.update_layout(
        barmode="group",
        title="Shipment Delay Risk by Supplier",
        xaxis_title="Supplier", yaxis_title="Rate (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_decisions_timeline(decisions_df: pd.DataFrame):
    """
    Scatter plot of AI decisions over time, colored by decision type.
    Good for seeing how active the decision layer was.
    """
    if decisions_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No decisions logged.", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False)
        return fig

    color_map = {"reorder": "#2196F3", "transfer": "#9C27B0"}
    fig = go.Figure()

    for dtype, color in color_map.items():
        sub = decisions_df[decisions_df["type"] == dtype]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["day"],
            y=[dtype] * len(sub),
            mode="markers",
            name=dtype.capitalize(),
            marker=dict(color=color, size=10, symbol="diamond"),
            text=sub["detail"] if "detail" in sub.columns else None,
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(
        title="Decision Intelligence Events Timeline",
        xaxis_title="Day", yaxis_title="Decision Type",
        height=280, margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

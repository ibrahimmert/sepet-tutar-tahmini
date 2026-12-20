"""Create a leakage-aware invoice-level modeling table from UCI Online Retail."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def prepare_uci_data(source: str | Path, output: str | Path) -> dict[str, int]:
    """Aggregate valid sale lines to invoices and add strictly historical customer features."""
    raw = pd.read_excel(source, engine="openpyxl")
    raw["InvoiceNo"] = raw["InvoiceNo"].astype(str)
    valid = raw.loc[
        ~raw["InvoiceNo"].str.startswith("C")
        & raw["Quantity"].gt(0)
        & raw["UnitPrice"].gt(0)
        & raw["CustomerID"].notna()
    ].copy()
    valid["line_total"] = valid["Quantity"] * valid["UnitPrice"]
    invoices = (
        valid.groupby("InvoiceNo", as_index=False)
        .agg(
            invoice_date=("InvoiceDate", "min"),
            country=("Country", "first"),
            customer_id=("CustomerID", "first"),
            basket_amount=("line_total", "sum"),
            invoice_max_item_quantity=("Quantity", "max"),
        )
        .sort_values(["invoice_date", "InvoiceNo"], kind="stable")
        .reset_index(drop=True)
    )
    # Strictly past-only history: invoices at the same timestamp never see one
    # another's target. This prevents an accidental within-timestamp leak.
    feature_rows: list[dict[str, object]] = []
    for customer_id, customer_invoices in invoices.groupby("customer_id", sort=False):
        past_amounts: list[float] = []
        past_max_quantity = 0.0
        last_purchase: pd.Timestamp | None = None
        first_purchase: pd.Timestamp | None = None
        for timestamp, same_time_orders in customer_invoices.groupby("invoice_date", sort=False):
            prior_count = len(past_amounts)
            prior_mean = float(np.mean(past_amounts)) if past_amounts else np.nan
            prior_std = float(np.std(past_amounts, ddof=1)) if prior_count > 1 else np.nan
            rolling_mean = float(np.mean(past_amounts[-3:])) if past_amounts else np.nan
            days_since = (timestamp - last_purchase).total_seconds() / 86_400 if last_purchase is not None else 0.0
            days_observed = (timestamp - first_purchase).total_seconds() / 86_400 if first_purchase is not None else 0.0
            order_frequency = prior_count / max(days_observed, 1.0)
            # Business heuristic: large past item volumes or large past baskets
            # identify wholesale-like customers. New customers default to B2C.
            segment = "B2B" if prior_count and (past_max_quantity > 100 or prior_mean > 1000) else "B2C"
            for invoice_no in same_time_orders["InvoiceNo"]:
                feature_rows.append({
                    "InvoiceNo": invoice_no,
                    "customer_prior_order_count": prior_count,
                    "customer_prior_mean_basket": prior_mean,
                    "rolling_mean_last_3_orders": rolling_mean,
                    "historical_basket_std": prior_std,
                    "days_since_last_purchase": days_since,
                    "is_first_order": int(prior_count == 0),
                    "customer_prior_max_item_quantity": past_max_quantity,
                    "customer_prior_order_frequency": order_frequency,
                    "customer_segment": segment,
                })
            past_amounts.extend(same_time_orders["basket_amount"].astype(float).tolist())
            past_max_quantity = max(past_max_quantity, float(same_time_orders["invoice_max_item_quantity"].max()))
            last_purchase = timestamp
            first_purchase = first_purchase or timestamp
    history = pd.DataFrame(feature_rows)
    invoices = invoices.merge(history, on="InvoiceNo", how="left", validate="one_to_one")
    result = invoices.drop(columns=["InvoiceNo", "invoice_max_item_quantity"])
    destination = Path(output); destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return {"raw_rows": len(raw), "valid_sale_lines": len(valid), "invoice_rows": len(result)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/Online Retail.xlsx")
    parser.add_argument("--output", default="data/processed/uci_online_retail_invoices.csv")
    arguments = parser.parse_args()
    print(json.dumps(prepare_uci_data(arguments.source, arguments.output), indent=2))

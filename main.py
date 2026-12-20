"""CLI entry point. Target must be specified after inspecting the real CSV schema."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.basket_predictor import (load_data, suspected_leakage_columns, train_models, validate_data, _save_eda)
from src.uci_dual_model import train_dual_models

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/uci_online_retail_invoices.csv", help="CSV path")
    parser.add_argument("--target", default="basket_amount", help="Numeric basket-amount target column")
    parser.add_argument("--exclude", nargs="*", default=["customer_id"], help="Manually reviewed leakage/ID columns")
    parser.add_argument("--time-column", default="invoice_date", help="Chronologically sort this valid datetime column before the 80/20 split")
    parser.add_argument("--no-log-target", dest="log_target", action="store_false", help="Disable log1p/expm1 target transformation")
    parser.add_argument("--single-model", dest="dual_models", action="store_false", help="Run the generic single-model pipeline instead of UCI B2B/B2C routing")
    parser.set_defaults(log_target=True, dual_models=True)
    args = parser.parse_args()
    if args.dual_models and args.data == "data/processed/uci_online_retail_invoices.csv":
        print(json.dumps(train_dual_models(args.data).__dict__, ensure_ascii=False, indent=2))
        return
    df = load_data(args.data)
    validation = validate_data(df, args.target)
    suspected = suspected_leakage_columns(df.columns.tolist(), args.target)
    if suspected:
        print("Leakage için gözden geçirilecek kolonlar:", suspected)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    _save_eda(df, args.target, Path("reports/figures"))
    result = train_models(df, args.target, args.exclude + suspected, Path("reports"), Path("models"), args.time_column, args.log_target)
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()

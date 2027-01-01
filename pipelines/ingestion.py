from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / "draft" / "GT"
if not GT_DIR.exists():
    GT_DIR = ROOT / "GT"
BRONZE_DIR = ROOT / "data" / "bronze"

EXPECTED_COLUMNS = {
    "customers.csv": {"Customer_ID", "Customer_Name", "Gender", "Age", "Age_Group", "Date_of_Birth", "Email", "Phone", "City", "State", "Pincode", "Registration_Date", "Customer_Tier", "Total_Orders", "Total_Spent"},
    "products.csv": {"Product_ID", "Product_Name", "Category", "Brand", "Original_Price", "Discount_Percent", "Discount_Amount", "Selling_Price", "Stock_Quantity", "Weight_kg", "Avg_Rating", "Total_Reviews"},
    "sales.csv": {"Order_ID", "Customer_ID", "Product_ID", "Order_Date", "Order_Time", "Delivery_Date", "Quantity", "Unit_Price", "Order_Value", "Shipping_Cost", "Coupon_Code", "Coupon_Discount", "Total_Amount", "Payment_Mode", "Order_Status", "Rating", "Review_Text", "City", "State", "Customer_Age", "Customer_Age_Group"},
    "mapping.csv": {"Province", "Provincial Capital", "Districts"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def validate_source_schema(filename: str) -> tuple[pd.DataFrame, list[str]]:
    source = GT_DIR / filename
    if not source.exists():
        raise FileNotFoundError(f"Missing source file: {source}")

    separator = "|" if filename == "mapping.csv" else ","
    frame = pd.read_csv(source, sep=separator)
    missing = sorted(EXPECTED_COLUMNS[filename].difference(frame.columns))
    return frame, missing


def copy_to_bronze() -> dict:
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"sources": {}, "row_counts": {}, "checksums": {}}

    for filename in EXPECTED_COLUMNS:
        frame, missing = validate_source_schema(filename)
        if missing:
            raise ValueError(f"{filename} is missing required columns: {missing}")

        destination_name = "rp_bronze_geography_mapping.csv" if filename == "mapping.csv" else f"rp_bronze_{filename}"
        destination = BRONZE_DIR / destination_name
        shutil.copy2(GT_DIR / filename, destination)

        manifest["sources"][filename] = str(destination.relative_to(ROOT))
        manifest["row_counts"][filename] = int(len(frame))
        manifest["checksums"][filename] = sha256(destination)

    manifest_path = BRONZE_DIR / "rp_bronze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    print_banner("STAGE 1 - INGESTION")
    started = time.perf_counter()
    manifest = copy_to_bronze()

    for filename, row_count in manifest["row_counts"].items():
        print(f"INGESTED {filename}: {row_count:,} rows")
    print(f"MANIFEST: data/bronze/rp_bronze_manifest.json")
    print(f"STAGE 1 COMPLETE - elapsed {time.perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()

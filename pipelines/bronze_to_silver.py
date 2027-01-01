from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BRONZE_DIR = ROOT / "data" / "bronze"
SILVER_DIR = ROOT / "data" / "silver"


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def clean_text(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        frame[column] = frame[column].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return frame


def title_text(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        frame[column] = frame[column].fillna("").astype(str).str.strip().str.title()
    return frame


def normalize_payment(value: str) -> str:
    normalized = clean_text(pd.DataFrame({"Value": [value]}), ["Value"])["Value"].iloc[0]
    key = normalized.casefold()
    if key == "upi":
        return "GPay"
    if key == "cod":
        return "COD"
    if key == "credit card":
        return "Credit Card"
    if key == "debit card":
        return "Debit Card"
    return normalized.title()


def build_geography_mapping() -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, str]]]:
    mapping = pd.read_csv(BRONZE_DIR / "rp_bronze_geography_mapping.csv", sep="|")
    rows = []
    districts_by_province = {}
    for _, row in mapping.iterrows():
        province = str(row["Province"]).strip()
        capital = str(row["Provincial Capital"]).strip()
        for district in str(row["Districts"]).split(","):
            district = district.strip()
            rows.append({"Province": province, "Provincial_Capital": capital, "District": district})
            districts_by_province.setdefault(province, []).append(district)

    reference = pd.DataFrame(rows)

    customers = pd.read_csv(BRONZE_DIR / "rp_bronze_customers.csv")
    sales = pd.read_csv(BRONZE_DIR / "rp_bronze_sales.csv")
    source_pairs = set(zip(clean_text(customers, ["City", "State"])["City"], clean_text(customers, ["City", "State"])["State"]))
    source_pairs |= set(zip(clean_text(sales, ["City", "State"])["City"], clean_text(sales, ["City", "State"])["State"]))

    provinces = sorted(districts_by_province)
    assignments = {}
    for city, state in sorted(source_pairs):
        seed = f"{city.lower()}|{state.lower()}".encode("utf-8")
        index = int(hashlib.sha256(seed).hexdigest(), 16)
        province = provinces[index % len(provinces)]
        districts = sorted(districts_by_province[province])
        district = districts[(index // len(provinces)) % len(districts)]
        assignments[(city.strip().casefold(), state.strip().casefold())] = {"City": district, "District": district, "Province": province}

    return reference, assignments


def apply_geography(frame: pd.DataFrame, assignments: dict[tuple[str, str], dict[str, str]]) -> pd.DataFrame:
    frame = clean_text(frame, ["City", "State"])
    geography = frame.apply(lambda row: assignments[(row["City"].strip().casefold(), row["State"].strip().casefold())], axis=1)
    geography_frame = pd.DataFrame(list(geography), index=frame.index)
    frame["City"] = geography_frame["City"]
    frame["District"] = geography_frame["District"]
    frame["Province"] = geography_frame["Province"]
    frame = frame.drop(columns=["State"])
    return frame


def build_customer_silver() -> tuple[pd.DataFrame, pd.DataFrame]:
    customers = pd.read_csv(BRONZE_DIR / "rp_bronze_customers.csv")
    customers = clean_text(customers, ["Customer_ID", "Gender", "Age_Group", "Registration_Date", "Customer_Tier"])
    customers = title_text(customers, ["Gender", "Customer_Tier"])
    _, assignments = build_geography_mapping()
    normalized = apply_geography(customers, assignments)
    normalized["Date_of_Birth"] = pd.NaT
    normalized["Pincode"] = ""
    normalized = normalized.drop(columns=["Customer_Name", "Email", "Phone", "Date_of_Birth", "Pincode"])
    normalized["Registration_Date"] = pd.to_datetime(normalized["Registration_Date"], errors="coerce").dt.strftime("%Y-%m-%d")

    duplicates = normalized.duplicated(subset=["Customer_ID"], keep=False)
    rejected = normalized.loc[duplicates].copy()
    rejected["Rejected_Reason"] = "duplicate_customer_id"
    accepted = normalized.loc[~duplicates].copy()
    return accepted, rejected


def build_product_silver() -> pd.DataFrame:
    products = pd.read_csv(BRONZE_DIR / "rp_bronze_products.csv")
    products = clean_text(products, ["Product_Name", "Category", "Brand"])
    products = title_text(products, ["Category", "Brand"])
    return products


def build_sales_silver(customers: pd.DataFrame, products: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sales = pd.read_csv(BRONZE_DIR / "rp_bronze_sales.csv")
    sales = clean_text(sales, ["Order_ID", "Customer_ID", "Product_ID", "Order_Date", "Order_Time", "Delivery_Date", "Coupon_Code", "Payment_Mode", "Order_Status", "City", "State", "Customer_Age_Group"])
    sales = title_text(sales, ["Order_Status", "Customer_Age_Group"])
    sales["Payment_Mode"] = sales["Payment_Mode"].map(normalize_payment)
    _, assignments = build_geography_mapping()
    sales = apply_geography(sales, assignments)

    sales["Order_Date"] = pd.to_datetime(sales["Order_Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    sales["Delivery_Date"] = pd.to_datetime(sales["Delivery_Date"], errors="coerce").dt.strftime("%Y-%m-%d")

    numeric_columns = ["Quantity", "Unit_Price", "Order_Value", "Shipping_Cost", "Coupon_Discount", "Total_Amount", "Customer_Age", "Rating"]
    for column in numeric_columns:
        sales[column] = pd.to_numeric(sales[column], errors="coerce")

    valid_customer_ids = set(customers["Customer_ID"])
    valid_product_ids = set(products["Product_ID"])
    numeric_negative = sales[numeric_columns].lt(0).any(axis=1)
    missing_fk = ~sales["Customer_ID"].isin(valid_customer_ids) | ~sales["Product_ID"].isin(valid_product_ids)
    invalid_dates = sales["Order_Date"].isna()

    rejected = sales.loc[numeric_negative | missing_fk | invalid_dates].copy()
    rejected["Rejected_Reason"] = rejected.apply(
        lambda row: "negative_numeric_value" if numeric_negative.loc[row.name] else ("missing_foreign_key" if missing_fk.loc[row.name] else "invalid_order_date"),
        axis=1,
    )

    accepted = sales.loc[~(numeric_negative | missing_fk | invalid_dates)].copy()
    return accepted, rejected


def assert_no_pii(frame: pd.DataFrame) -> None:
    forbidden = {"Customer_Name", "Email", "Phone", "Date_of_Birth", "Pincode"}
    found = sorted(forbidden.intersection(frame.columns))
    if found:
        raise ValueError(f"PII columns found in downstream data: {found}")


def main() -> None:
    print_banner("STAGE 2 - BRONZE TO SILVER")
    started = time.perf_counter()
    SILVER_DIR.mkdir(parents=True, exist_ok=True)

    customers, rejected_customers = build_customer_silver()
    products = build_product_silver()
    sales, rejected_sales = build_sales_silver(customers, products)

    reference, _ = build_geography_mapping()
    for frame in (customers, products, sales, rejected_sales, reference):
        assert_no_pii(frame)

    customers.to_csv(SILVER_DIR / "rp_silver_customers.csv", index=False)
    products.to_csv(SILVER_DIR / "rp_silver_products.csv", index=False)
    sales.to_csv(SILVER_DIR / "rp_silver_sales.csv", index=False)
    rejected_sales.to_csv(SILVER_DIR / "rp_rejected_sales.csv", index=False)
    rejected_customers.to_csv(SILVER_DIR / "rp_rejected_customers.csv", index=False)
    reference.to_csv(SILVER_DIR / "rp_silver_geography_reference.csv", index=False)

    print(f"CUSTOMERS: {len(customers):,} accepted; {len(rejected_customers):,} rejected")
    print(f"PRODUCTS: {len(products):,} accepted")
    print(f"SALES: {len(sales):,} accepted; {len(rejected_sales):,} rejected")
    print(f"PII CHECK: PASS")
    print(f"STAGE 2 COMPLETE - elapsed {time.perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()

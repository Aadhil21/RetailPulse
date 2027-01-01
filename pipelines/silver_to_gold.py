from __future__ import annotations

import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SILVER_DIR = ROOT / "data" / "silver"
GOLD_DIR = ROOT / "data" / "gold"


def print_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def build_dim_customer(customers: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    earliest_sales = sales.groupby("Customer_ID", as_index=False)["Order_Date"].min()
    earliest_sales["EarliestSaleDate"] = pd.to_datetime(earliest_sales["Order_Date"], errors="coerce")

    dim = customers.copy()
    dim["Registration_Date"] = pd.to_datetime(dim["Registration_Date"], errors="coerce")
    dim = dim.merge(earliest_sales[["Customer_ID", "EarliestSaleDate"]], on="Customer_ID", how="left")
    dim["EffectiveStartDate"] = dim[["Registration_Date", "EarliestSaleDate"]].min(axis=1).fillna(pd.Timestamp("2024-01-01"))
    dim["CustomerKey"] = range(1, len(dim) + 1)
    dim["EffectiveEndDate"] = pd.Timestamp("9999-12-31")
    dim["IsCurrent"] = True
    dim = dim.drop(columns=["EarliestSaleDate"])
    dim["EffectiveStartDate"] = dim["EffectiveStartDate"].dt.strftime("%Y-%m-%d")
    dim["EffectiveEndDate"] = dim["EffectiveEndDate"].dt.strftime("%Y-%m-%d")
    dim["Registration_Date"] = dim["Registration_Date"].dt.strftime("%Y-%m-%d")
    return dim


def build_dim_product(products: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    earliest_sales = sales.groupby("Product_ID", as_index=False)["Order_Date"].min()
    earliest_sales["EarliestSaleDate"] = pd.to_datetime(earliest_sales["Order_Date"], errors="coerce")

    dim = products.merge(earliest_sales[["Product_ID", "EarliestSaleDate"]], on="Product_ID", how="left")
    dim["EffectiveStartDate"] = dim["EarliestSaleDate"].fillna(pd.Timestamp("2024-01-01")).dt.strftime("%Y-%m-%d")
    dim["EffectiveEndDate"] = "9999-12-31"
    dim["IsCurrent"] = True
    dim["ProductKey"] = range(1, len(dim) + 1)
    dim = dim.drop(columns=["EarliestSaleDate"])
    return dim


def build_dim_geography(sales: pd.DataFrame) -> pd.DataFrame:
    geography = sales[["City", "District", "Province"]].drop_duplicates().sort_values(["Province", "District", "City"])
    geography = geography.reset_index(drop=True)
    geography["GeographyKey"] = range(1, len(geography) + 1)
    return geography[["GeographyKey", "City", "District", "Province"]]


def build_dim_date(sales: pd.DataFrame) -> pd.DataFrame:
    order_dates = pd.to_datetime(sales["Order_Date"], errors="coerce")
    delivery_dates = pd.to_datetime(sales["Delivery_Date"], errors="coerce")
    dates = pd.Series(pd.concat([order_dates, delivery_dates]).dropna().unique())
    dates = pd.to_datetime(dates).sort_values().reset_index(drop=True)

    dim = pd.DataFrame({"Date": dates})
    dim["DateKey"] = dim["Date"].dt.strftime("%Y%m%d").astype(int)
    dim["Year"] = dim["Date"].dt.year
    dim["Quarter"] = "Q" + dim["Date"].dt.quarter.astype(str)
    dim["QuarterNumber"] = dim["Date"].dt.quarter
    dim["Month"] = dim["Date"].dt.month_name()
    dim["MonthNumber"] = dim["Date"].dt.month
    dim["MonthShort"] = dim["Date"].dt.month_name().str[:3]
    dim["Week"] = dim["Date"].dt.isocalendar().week.astype(int)
    dim["Day"] = dim["Date"].dt.day
    dim["DayOfWeek"] = dim["Date"].dt.day_name()
    dim["DayOfWeekNumber"] = dim["Date"].dt.weekday + 1
    dim["IsWeekend"] = dim["Date"].dt.weekday >= 5
    dim["Date"] = dim["Date"].dt.strftime("%Y-%m-%d")
    return dim


def build_dim_lookup(sales: pd.DataFrame, column: str, key_name: str) -> tuple[pd.DataFrame, dict[str, int]]:
    values = sorted(sales[column].dropna().astype(str).unique())
    dim = pd.DataFrame({key_name: range(1, len(values) + 1), column: values})
    lookup = dict(zip(dim[column], dim[key_name]))
    return dim, lookup


def build_fact_sales(sales: pd.DataFrame, dim_customer: pd.DataFrame, dim_product: pd.DataFrame,
                     dim_geography: pd.DataFrame, dim_payment: pd.DataFrame, dim_status: pd.DataFrame,
                     dim_date: pd.DataFrame) -> pd.DataFrame:
    fact = sales.copy()

    customer_lookup = dict(zip(dim_customer["Customer_ID"], dim_customer["CustomerKey"]))
    product_lookup = dict(zip(dim_product["Product_ID"], dim_product["ProductKey"]))
    geography_lookup = dict(zip(zip(dim_geography["City"], dim_geography["District"], dim_geography["Province"]), dim_geography["GeographyKey"]))
    payment_lookup = dict(zip(dim_payment["Payment_Mode"], dim_payment["PaymentKey"]))
    status_lookup = dict(zip(dim_status["Order_Status"], dim_status["OrderStatusKey"]))
    date_lookup = dict(zip(dim_date["Date"], dim_date["DateKey"]))

    fact["CustomerKey"] = fact["Customer_ID"].map(customer_lookup)
    fact["ProductKey"] = fact["Product_ID"].map(product_lookup)
    fact["GeographyKey"] = fact.apply(lambda row: geography_lookup[(row["City"], row["District"], row["Province"])], axis=1)
    fact["PaymentKey"] = fact["Payment_Mode"].map(payment_lookup)
    fact["OrderStatusKey"] = fact["Order_Status"].map(status_lookup)
    fact["DateKey"] = fact["Order_Date"].map(date_lookup)

    delivery_dates = pd.to_datetime(fact["Delivery_Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    fact["Delivery_DateKey"] = delivery_dates.map(date_lookup)
    fact = fact.drop(columns=["Order_ID", "Product_ID", "Customer_ID", "Coupon_Code", "Payment_Mode", "Order_Status", "Order_Date", "Order_Time", "Delivery_Date", "Review_Text", "City", "Customer_Age", "Customer_Age_Group", "District", "Province"])
    fact.insert(0, "OrderKey", range(1, len(fact) + 1))

    technical_keys = ["OrderKey", "CustomerKey", "ProductKey", "DateKey", "GeographyKey", "PaymentKey", "OrderStatusKey", "Delivery_DateKey"]
    if fact[technical_keys].isna().any().any():
        raise ValueError("One or more fact foreign keys failed to resolve")
    return fact


def validate_model(fact: pd.DataFrame, dim_customer: pd.DataFrame, dim_product: pd.DataFrame) -> None:
    if not fact["OrderKey"].is_unique:
        raise ValueError("Fact sales grain is not unique by OrderKey")
    if not dim_customer["Customer_ID"].is_unique:
        raise ValueError("DimCustomer is not unique by customer ID")
    if not dim_product["Product_ID"].is_unique:
        raise ValueError("DimProduct is not unique by product key")


def main() -> None:
    print_banner("STAGE 3 - SILVER TO GOLD")
    started = time.perf_counter()
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    customers = pd.read_csv(SILVER_DIR / "rp_silver_customers.csv")
    products = pd.read_csv(SILVER_DIR / "rp_silver_products.csv")
    sales = pd.read_csv(SILVER_DIR / "rp_silver_sales.csv")

    dim_customer = build_dim_customer(customers, sales)
    dim_product = build_dim_product(products, sales)
    dim_geography = build_dim_geography(sales)
    dim_payment, _ = build_dim_lookup(sales, "Payment_Mode", "PaymentKey")
    dim_status, _ = build_dim_lookup(sales, "Order_Status", "OrderStatusKey")
    dim_date = build_dim_date(sales)
    fact = build_fact_sales(sales, dim_customer, dim_product, dim_geography, dim_payment, dim_status, dim_date)
    validate_model(fact, dim_customer, dim_product)

    dim_customer.to_csv(GOLD_DIR / "rp_gold_dim_customer.csv", index=False)
    dim_product.to_csv(GOLD_DIR / "rp_gold_dim_product.csv", index=False)
    dim_geography.to_csv(GOLD_DIR / "rp_gold_dim_geography.csv", index=False)
    dim_payment.to_csv(GOLD_DIR / "rp_gold_dim_payment.csv", index=False)
    dim_status.to_csv(GOLD_DIR / "rp_gold_dim_order_status.csv", index=False)
    dim_date.to_csv(GOLD_DIR / "rp_gold_dim_date.csv", index=False)
    fact.to_csv(GOLD_DIR / "rp_gold_fact_sales.csv", index=False)

    print(f"DIM CUSTOMER: {len(dim_customer):,}")
    print(f"DIM PRODUCT: {len(dim_product):,}")
    print(f"DIM GEOGRAPHY: {len(dim_geography):,}")
    print(f"DIM DATE: {len(dim_date):,}")
    print(f"FACT SALES: {len(fact):,}")
    print(f"QUANTITY: {fact['Quantity'].sum():,.0f}")
    print(f"ORDER VALUE: {fact['Order_Value'].sum():,.2f}")
    print(f"TOTAL AMOUNT: {fact['Total_Amount'].sum():,.2f}")
    print(f"STAGE 3 COMPLETE - elapsed {time.perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()

from __future__ import annotations

import polars as pl


OUTPUT_COLUMNS = [
    "customer_id",
    "item_id",
    "bill_id",
    "location_clean",
    "is_location_missing",
    "price_clean",
    "log_price",
    "is_price_missing",
    "discount_clean",
    "log_discount",
    "is_discounted",
    "discount_rate",
    "quantity_clean",
    "log_quantity",
    "gross_value",
    "net_unit_price",
    "net_value",
    "log_gross_value",
    "log_net_value",
    "event_type_clean",
    "is_purchase",
    "transaction_timestamp",
    "transaction_month",
    "transaction_year",
    "transaction_month_num",
    "transaction_year_month",
]

MISSING_TEXT_VALUES = ["", "nan", "none", "null"]


def scan_transactions(transactions_path: str) -> pl.LazyFrame:
    """Open transactions parquet lazily. No collect."""
    return pl.scan_parquet(transactions_path)


def filter_customer_transactions(
    transactions_lf: pl.LazyFrame,
    customer_id: int | str | None = None,
    customer_ids: list[int | str] | None = None,
) -> pl.LazyFrame:
    """Filter customer early so parquet predicate pushdown can help."""
    if customer_id is not None:
        return transactions_lf.filter(_customer_id_expr(customer_id))

    if customer_ids is not None:
        return transactions_lf.filter(_customer_ids_expr(customer_ids))

    return transactions_lf


def clean_transactions_lazy(transactions_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Clean already-filtered purchase transactions lazily."""
    lf = transactions_lf.with_columns(
        pl.col("customer_id").cast(pl.Int64, strict=False),
        _clean_text("item_id"),
        _clean_text("bill_id"),
        _clean_text("location").alias("location_clean"),
        _clean_text("event_type"),
        pl.col("price").cast(pl.Float64, strict=False).alias("price_clean"),
        pl.col("discount").cast(pl.Float64, strict=False).alias("discount_clean"),
        pl.col("quantity").cast(pl.Int64, strict=False),
        _parse_datetime("updated_date"),
    )

    # Required purchase keys + safe numeric cleaning.
    lf = lf.with_columns(
        pl.col("item_id").cast(pl.Utf8, strict=False),
        pl.col("bill_id").cast(pl.Utf8, strict=False),
        pl.col("quantity").fill_null(1).alias("quantity_clean"),
        pl.when(pl.col("price_clean") < 0).then(None).otherwise(pl.col("price_clean")).alias("price_clean"),
        pl.when(pl.col("discount_clean") < 0)
        .then(0.0)
        .otherwise(pl.col("discount_clean").fill_null(0.0))
        .alias("discount_clean"),
        pl.col("location_clean").fill_null("unknown").alias("location_clean"),
        _event_type_clean().alias("event_type_clean"),
    ).filter(
        pl.col("customer_id").is_not_null()
        & pl.col("item_id").is_not_null()
        & pl.col("bill_id").is_not_null()
        & pl.col("updated_date").is_not_null()
        & (pl.col("quantity_clean") > 0)
    )

    # Transaction table used as purchase history only.
    lf = lf.with_columns(
        (pl.col("event_type_clean") == "purchase").cast(pl.Int8).alias("is_purchase")
    ).filter(pl.col("is_purchase") == 1)

    # Time features from updated_date.
    lf = lf.with_columns(
        pl.col("updated_date").alias("transaction_timestamp"),
        pl.col("updated_date").dt.truncate("1mo").alias("transaction_month"),
        pl.col("updated_date").dt.year().cast(pl.Int32).alias("transaction_year"),
        pl.col("updated_date").dt.month().cast(pl.Int8).alias("transaction_month_num"),
        pl.col("updated_date").dt.strftime("%Y-%m").alias("transaction_year_month"),
    )

    # Discount assumed unit-level. If data stores line-level discount, revisit net_* formulas.
    lf = lf.with_columns(
        pl.col("price_clean").is_null().cast(pl.Int8).alias("is_price_missing"),
        (pl.col("location_clean") == "unknown").cast(pl.Int8).alias("is_location_missing"),
        pl.col("price_clean").log1p().alias("log_price"),
        pl.col("discount_clean").log1p().alias("log_discount"),
        (pl.col("discount_clean") > 0).cast(pl.Int8).alias("is_discounted"),
        pl.when(pl.col("price_clean") > 0)
        .then(pl.col("discount_clean") / pl.col("price_clean"))
        .otherwise(None)
        .alias("discount_rate"),
        pl.col("quantity_clean").log1p().alias("log_quantity"),
        pl.when(pl.col("price_clean").is_not_null())
        .then(pl.col("price_clean") * pl.col("quantity_clean"))
        .otherwise(None)
        .alias("gross_value"),
        pl.when(pl.col("price_clean").is_not_null())
        .then((pl.col("price_clean") - pl.col("discount_clean")).clip(0, None))
        .otherwise(None)
        .alias("net_unit_price"),
    ).with_columns(
        pl.when(pl.col("net_unit_price").is_not_null())
        .then(pl.col("net_unit_price") * pl.col("quantity_clean"))
        .otherwise(None)
        .alias("net_value"),
        pl.col("gross_value").log1p().alias("log_gross_value"),
    ).with_columns(
        pl.col("net_value").log1p().alias("log_net_value"),
    )

    return (
        lf.drop(["updated_date", "event_type", "location", "price", "discount", "quantity"], strict=False)
        .unique(
            subset=["customer_id", "item_id", "bill_id", "quantity_clean", "transaction_timestamp"],
            keep="first",
            maintain_order=True,
        )
        .select(OUTPUT_COLUMNS)
    )


def load_customer_transactions(transactions_path: str, customer_id: int | str) -> pl.LazyFrame:
    """Scan -> filter one customer -> clean. No collect."""
    transactions_lf = scan_transactions(transactions_path)
    customer_lf = filter_customer_transactions(transactions_lf, customer_id=customer_id)
    return clean_transactions_lazy(customer_lf)


def load_customers_transactions(transactions_path: str, customer_ids: list[int | str]) -> pl.LazyFrame:
    """Scan -> filter customers -> clean. No collect."""
    transactions_lf = scan_transactions(transactions_path)
    customers_lf = filter_customer_transactions(transactions_lf, customer_ids=customer_ids)
    return clean_transactions_lazy(customers_lf)


def collect_customer_transactions(transactions_path: str, customer_id: int | str) -> pl.DataFrame:
    """Only eager helper. Safe because one customer is filtered before collect."""
    return load_customer_transactions(transactions_path, customer_id).collect()


def get_customer_transactions_by_month(
    transactions_path: str,
    customer_id: int | str,
    start_month: str | None = None,
    end_month: str | None = None,
) -> pl.LazyFrame:
    """Load one customer's transactions and optional month range lazily."""
    lf = load_customer_transactions(transactions_path, customer_id)
    if start_month is not None:
        lf = lf.filter(pl.col("transaction_year_month") >= start_month)
    if end_month is not None:
        lf = lf.filter(pl.col("transaction_year_month") <= end_month)
    return lf


def aggregate_customer_item_month(transactions_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate item purchase history after customer filter."""
    return (
        transactions_lf.group_by(["customer_id", "item_id", "transaction_month", "transaction_year_month"])
        .agg(
            pl.len().alias("user_item_month_purchase_count"),
            pl.col("quantity_clean").sum().alias("user_item_month_total_quantity"),
            pl.col("gross_value").sum().alias("user_item_month_total_gross_value"),
            pl.col("net_value").sum().alias("user_item_month_total_net_value"),
            pl.col("price_clean").mean().alias("user_item_month_avg_price"),
            pl.col("discount_rate").mean().alias("user_item_month_avg_discount_rate"),
            pl.col("transaction_timestamp").max().alias("user_item_month_last_purchase_time"),
            pl.col("transaction_timestamp").min().alias("user_item_month_first_purchase_time"),
            pl.col("bill_id").n_unique().alias("user_item_month_unique_bills"),
        )
        .sort(["customer_id", "item_id", "transaction_month"])
    )


def aggregate_customer_basket(transactions_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate bill-level basket features after customer filter."""
    return (
        transactions_lf.group_by(["customer_id", "bill_id"])
        .agg(
            pl.col("transaction_timestamp").max().alias("basket_timestamp"),
            pl.col("transaction_month").max().alias("basket_month"),
            pl.col("transaction_year_month").max().alias("basket_year_month"),
            pl.len().alias("basket_size"),
            pl.col("item_id").n_unique().alias("basket_unique_items"),
            pl.col("quantity_clean").sum().alias("basket_total_quantity"),
            pl.col("gross_value").sum().alias("basket_total_gross_value"),
            pl.col("net_value").sum().alias("basket_total_net_value"),
            pl.col("discount_clean").sum().alias("basket_total_discount"),
            pl.col("discount_rate").mean().alias("basket_avg_discount_rate"),
            pl.col("location_clean").first().alias("basket_location"),
        )
        .sort(["customer_id", "basket_timestamp", "bill_id"])
    )


def aggregate_customer_month(transactions_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate customer-month purchase behavior after customer filter."""
    return (
        transactions_lf.group_by(["customer_id", "transaction_month", "transaction_year_month"])
        .agg(
            pl.col("bill_id").n_unique().alias("customer_month_total_bills"),
            pl.len().alias("customer_month_total_items"),
            pl.col("item_id").n_unique().alias("customer_month_unique_items"),
            pl.col("quantity_clean").sum().alias("customer_month_total_quantity"),
            pl.col("gross_value").sum().alias("customer_month_total_gross_value"),
            pl.col("net_value").sum().alias("customer_month_total_net_value"),
            pl.col("discount_rate").mean().alias("customer_month_avg_discount_rate"),
            pl.col("is_discounted").sum().alias("customer_month_discounted_purchase_count"),
            pl.col("location_clean").n_unique().alias("customer_month_unique_locations"),
        )
        .sort(["customer_id", "transaction_month"])
    )


def split_customer_transactions_by_month(
    transactions_path: str,
    customer_id: int | str,
    train_end_month: str,
    valid_month: str,
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split one customer's cleaned transactions. Do not use valid for history features."""
    lf = load_customer_transactions(transactions_path, customer_id)
    train_transactions = lf.filter(pl.col("transaction_year_month") <= train_end_month)
    valid_transactions = lf.filter(pl.col("transaction_year_month") == valid_month)
    return train_transactions, valid_transactions


def build_purchase_labels(transactions_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Build positive purchase labels from valid-window transactions."""
    return (
        transactions_lf.filter(pl.col("is_purchase") == 1)
        .select(["customer_id", "item_id"])
        .unique(maintain_order=True)
        .with_columns(pl.lit(1).cast(pl.Int8).alias("label"))
    )


def aggregate_customer_recent_purchases(
    transactions_lf: pl.LazyFrame,
    n: int = 20,
) -> pl.LazyFrame:
    """Return n most recent purchased items per customer."""
    return (
        transactions_lf.sort(["customer_id", "transaction_timestamp"], descending=[False, True])
        .with_columns(
            pl.col("transaction_timestamp")
            .rank(method="ordinal", descending=True)
            .over("customer_id")
            .cast(pl.Int64)
            .alias("rank_recent_purchase")
        )
        .filter(pl.col("rank_recent_purchase") <= n)
        .select(["customer_id", "item_id", "transaction_timestamp", "rank_recent_purchase"])
    )


def _clean_text(col_name: str) -> pl.Expr:
    value = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars()
    lowered = value.str.to_lowercase()
    return pl.when(lowered.is_in(MISSING_TEXT_VALUES)).then(None).otherwise(value).alias(col_name)


def _parse_datetime(col_name: str) -> pl.Expr:
    value = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars()
    return (
        pl.when(value.str.to_lowercase().is_in(MISSING_TEXT_VALUES))
        .then(None)
        .otherwise(value)
        .str.to_datetime(strict=False)
        .alias(col_name)
    )


def _event_type_clean() -> pl.Expr:
    normalized = (
        pl.col("event_type")
        .str.to_lowercase()
        .str.strip_chars()
        .str.replace_all(r"[\s\-]+", "_")
    )
    compact = normalized.str.replace_all("_", "")
    return (
        pl.when(compact.is_in(["purchase", "purchased", "buy", "order"]))
        .then(pl.lit("purchase"))
        .otherwise(pl.lit("unknown"))
    )


def _customer_id_expr(customer_id: int | str) -> pl.Expr:
    try:
        return pl.col("customer_id") == int(customer_id)
    except (TypeError, ValueError):
        return pl.col("customer_id").cast(pl.Utf8, strict=False) == str(customer_id)


def _customer_ids_expr(customer_ids: list[int | str]) -> pl.Expr:
    try:
        customer_ids_int = [int(value) for value in customer_ids]
        return pl.col("customer_id").is_in(customer_ids_int)
    except (TypeError, ValueError):
        customer_ids_str = [str(value) for value in customer_ids]
        return pl.col("customer_id").cast(pl.Utf8, strict=False).is_in(customer_ids_str)

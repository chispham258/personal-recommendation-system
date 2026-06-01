from __future__ import annotations

import polars as pl


OUTPUT_COLUMNS = [
    "customer_id",
    "item_id",
    "price",
    "log_price",
    "is_price_missing",
    "quantity_clean",
    "log_quantity",
    "event_value",
    "log_event_value",
    "event_type_clean",
    "event_priority",
    "event_weight",
    "event_timestamp",
    "event_month",
    "event_year",
    "event_month_num",
    "event_year_month",
]

MISSING_TEXT_VALUES = ["", "nan", "none", "null"]


def scan_events(events_path: str) -> pl.LazyFrame:
    """Open events parquet lazily. No collect."""
    return pl.scan_parquet(events_path)


def filter_customer_events(
    events_lf: pl.LazyFrame,
    customer_id: int | str | None = None,
    customer_ids: list[int | str] | None = None,
) -> pl.LazyFrame:
    """Filter customer early so predicate pushdown can prune when parquet allows."""
    if customer_id is not None:
        return events_lf.filter(_customer_id_expr(customer_id))

    if customer_ids is not None:
        return events_lf.filter(_customer_ids_expr(customer_ids))

    return events_lf


def clean_events_lazy(events_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Clean already-filtered events lazily. Do not call this on full data unless intended."""
    lf = events_lf.with_columns(
        pl.col("customer_id").cast(pl.Int64, strict=False),
        _clean_text("item_id"),
        _clean_text("event_type"),
        pl.col("price").cast(pl.Float64, strict=False),
        pl.col("quantity").cast(pl.Int64, strict=False),
        _parse_datetime("created_date"),
    )

    # Required ids/type/time, quantity sanity, negative price -> null.
    lf = lf.with_columns(
        pl.col("item_id").cast(pl.Utf8, strict=False),
        pl.col("quantity").fill_null(1).alias("quantity_clean"),
        pl.when(pl.col("price") < 0).then(None).otherwise(pl.col("price")).alias("price"),
        _event_type_clean().alias("event_type_clean"),
    ).filter(
        pl.col("customer_id").is_not_null()
        & pl.col("item_id").is_not_null()
        & pl.col("created_date").is_not_null()
        & pl.col("event_type").is_not_null()
        & (pl.col("quantity_clean") > 0)
    )

    # Behavior strength.
    lf = lf.with_columns(
        pl.when(pl.col("event_type_clean") == "purchase")
        .then(3)
        .when(pl.col("event_type_clean") == "add_to_cart")
        .then(2)
        .when(pl.col("event_type_clean") == "view_item")
        .then(1)
        .otherwise(0)
        .cast(pl.Int8)
        .alias("event_priority"),
        pl.when(pl.col("event_type_clean") == "purchase")
        .then(5.0)
        .when(pl.col("event_type_clean") == "add_to_cart")
        .then(3.0)
        .when(pl.col("event_type_clean") == "view_item")
        .then(1.0)
        .otherwise(0.0)
        .alias("event_weight"),
        pl.col("created_date").alias("event_timestamp"),
    )

    # Month features for train/valid/test split.
    lf = lf.with_columns(
        pl.col("event_timestamp").dt.truncate("1mo").alias("event_month"),
        pl.col("event_timestamp").dt.year().cast(pl.Int32).alias("event_year"),
        pl.col("event_timestamp").dt.month().cast(pl.Int8).alias("event_month_num"),
        pl.col("event_timestamp").dt.strftime("%Y-%m").alias("event_year_month"),
    )

    # Price/quantity facts.
    lf = lf.with_columns(
        pl.col("price").log1p().alias("log_price"),
        pl.col("price").is_null().cast(pl.Int8).alias("is_price_missing"),
        pl.col("quantity_clean").log1p().alias("log_quantity"),
        pl.when(pl.col("price").is_not_null())
        .then(pl.col("price") * pl.col("quantity_clean"))
        .otherwise(None)
        .alias("event_value"),
    ).with_columns(
        pl.col("event_value").log1p().alias("log_event_value"),
    )

    return (
        lf.drop(["event_date", "updated_date", "created_date", "event_type", "quantity"], strict=False)
        .unique(
            subset=["customer_id", "item_id", "event_type_clean", "event_timestamp"],
            keep="first",
            maintain_order=True,
        )
        .select(OUTPUT_COLUMNS)
    )


def load_customer_events(events_path: str, customer_id: int | str) -> pl.LazyFrame:
    """Scan -> filter one customer -> clean. No collect."""
    events_lf = scan_events(events_path)
    customer_lf = filter_customer_events(events_lf, customer_id=customer_id)
    return clean_events_lazy(customer_lf)


def load_customers_events(events_path: str, customer_ids: list[int | str]) -> pl.LazyFrame:
    """Scan -> filter customers -> clean. No collect."""
    events_lf = scan_events(events_path)
    customers_lf = filter_customer_events(events_lf, customer_ids=customer_ids)
    return clean_events_lazy(customers_lf)


def collect_customer_events(events_path: str, customer_id: int | str) -> pl.DataFrame:
    """Only eager helper. Safe because one customer is filtered before collect."""
    return load_customer_events(events_path, customer_id).collect()


def get_customer_events_by_month(
    events_path: str,
    customer_id: int | str,
    start_month: str | None = None,
    end_month: str | None = None,
) -> pl.LazyFrame:
    """Load one customer and optional month range lazily."""
    lf = load_customer_events(events_path, customer_id)
    if start_month is not None:
        lf = lf.filter(pl.col("event_year_month") >= start_month)
    if end_month is not None:
        lf = lf.filter(pl.col("event_year_month") <= end_month)
    return lf


def aggregate_customer_item_month(events_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate after caller already filtered customer/customer list."""
    return (
        events_lf.group_by(["customer_id", "item_id", "event_month", "event_year_month"])
        .agg(
            (pl.col("event_type_clean") == "view_item").sum().cast(pl.Int64).alias("view_count"),
            (pl.col("event_type_clean") == "add_to_cart").sum().cast(pl.Int64).alias("add_to_cart_count"),
            (pl.col("event_type_clean") == "purchase").sum().cast(pl.Int64).alias("purchase_count"),
            pl.len().alias("total_event_count"),
            pl.col("event_priority").max().alias("max_event_priority"),
            pl.col("event_weight").sum().alias("total_event_weight"),
            pl.col("quantity_clean").sum().alias("total_quantity"),
            pl.col("event_value").sum().alias("total_event_value"),
            pl.col("event_timestamp").max().alias("last_event_timestamp"),
        )
        .sort(["customer_id", "item_id", "event_month"])
    )


def split_customer_events_by_month(
    events_path: str,
    customer_id: int | str,
    train_end_month: str,
    valid_month: str,
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split one customer's cleaned events. Do not use valid for history features."""
    lf = load_customer_events(events_path, customer_id)
    train_events = lf.filter(pl.col("event_year_month") <= train_end_month)
    valid_events = lf.filter(pl.col("event_year_month") == valid_month)
    return train_events, valid_events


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
        pl.when(compact.is_in(["view", "viewitem"]))
        .then(pl.lit("view_item"))
        .when(compact.is_in(["addtocart", "atc", "cart"]))
        .then(pl.lit("add_to_cart"))
        .when(compact.is_in(["purchase", "purchased", "buy", "order"]))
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

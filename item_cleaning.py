import polars as pl


TEXT_COLUMNS = [
    "category_l1",
    "category_l2",
    "category_l3",
    "category",
    "brand",
    "description",
    "size",
]

CATEGORY_COLUMNS = ["category_l1", "category_l2", "category_l3", "category"]

OUTPUT_COLUMNS = [
    "item_id",
    "price",
    "log_price",
    "is_price_missing",
    "price_bucket_global",
    "price_bucket_in_leaf_category",
    "relative_price_to_leaf_category_median",
    "category_l1_clean",
    "category_l2_clean",
    "category_l3_clean",
    "category_clean",
    "leaf_category",
    "brand_clean",
    "is_brand_missing",
    "brand_item_count",
    "description_clean",
    "sale_status",
    "size_type",
    "size_clean",
    "size_value",
    "is_size_missing",
    "pack_count",
    "is_combo_or_set",
    "is_explicit_baby_item",
    "is_explicit_maternity_item",
    "metadata_completeness_score",
]

UNKNOWN_VALUES = [
    "",
    "nan",
    "none",
    "null",
    "khong xac dinh",
    "không xác định",
]

SOURCE_COLUMNS = [
    ("raw_size", "size"),
    ("description", "description_clean"),
    ("category", "category_clean"),
    ("category_l3", "category_l3_clean"),
    ("category_l2", "category_l2_clean"),
    ("category_l1", "category_l1_clean"),
]

ALPHA_SIZE_ORDER = {
    "XS": 1,
    "S": 2,
    "M": 3,
    "L": 4,
    "XL": 5,
    "XXL": 6,
    "XXXL": 7,
}

BABY_KEYWORDS = [
    "em bé",
    "bé",
    "baby",
    "newborn",
    "sơ sinh",
    "trẻ em",
    "trẻ nhỏ",
    "tã",
    "bỉm",
    "bình sữa",
    "núm ty",
    "sữa bột",
    "khăn em bé",
    "em be",
    "be",
    "so sinh",
    "tre em",
    "tre nho",
    "ta",
    "bim",
    "binh sua",
    "num ty",
    "sua bot",
    "khan em be",
]

MATERNITY_KEYWORDS = [
    "mẹ bầu",
    "bà bầu",
    "đồ bầu",
    "thai kỳ",
    "sau sinh",
    "cho con bú",
    "áo ngực bầu",
    "me bau",
    "ba bau",
    "do bau",
    "thai ky",
    "cho con bu",
    "ao nguc bau",
]


def _as_lazy(items_df: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    if isinstance(items_df, pl.LazyFrame):
        return items_df
    if isinstance(items_df, pl.DataFrame):
        return items_df.lazy()
    raise TypeError("items_df must be a Polars DataFrame or LazyFrame")


def _clean_text_expr(col_name: str) -> pl.Expr:
    value = pl.col(col_name).cast(pl.Utf8, strict=False).str.strip_chars()
    lowered = value.str.to_lowercase()
    return pl.when(lowered.is_in(UNKNOWN_VALUES)).then(None).otherwise(value).alias(col_name)


def _number_from(col_name: str, pattern: str, group_index: int = 1) -> pl.Expr:
    return (
        pl.col(col_name)
        .str.to_lowercase()
        .str.extract(pattern, group_index)
        .str.replace(",", ".")
        .cast(pl.Float64, strict=False)
    )


def _alpha_from(col_name: str, pattern: str) -> pl.Expr:
    return pl.col(col_name).str.to_lowercase().str.extract(pattern, 1).str.to_uppercase()


def _int_text(expr: pl.Expr) -> pl.Expr:
    return expr.round(0).cast(pl.Int64, strict=False).cast(pl.Utf8)


def _alpha_order_expr() -> pl.Expr:
    expr = pl.when(pl.col("size_alpha") == "XS").then(1)
    for label, value in list(ALPHA_SIZE_ORDER.items())[1:]:
        expr = expr.when(pl.col("size_alpha") == label).then(value)
    return expr.otherwise(None).cast(pl.Int64)


def _contains_any_text(keywords: list[str]) -> pl.Expr:
    pattern = "|".join(f"({kw})" for kw in keywords)
    return pl.col("_feature_text").str.to_lowercase().str.contains(pattern, literal=False)


def _price_bucket(price_expr: pl.Expr, rank_expr: pl.Expr, count_expr: pl.Expr) -> pl.Expr:
    pct = rank_expr / count_expr
    return (
        pl.when(price_expr.is_null())
        .then(pl.lit("unknown"))
        .when(count_expr <= 1)
        .then(pl.lit("single"))
        .when(pct <= 0.33)
        .then(pl.lit("low"))
        .when(pct <= 0.67)
        .then(pl.lit("medium"))
        .otherwise(pl.lit("high"))
    )


def clean_items_df(items_df: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    """Clean item metadata and create conservative item-level facts."""
    lf = _as_lazy(items_df)

    lf = lf.with_columns(
        pl.col("item_id").cast(pl.Utf8, strict=False),
        pl.col("price").cast(pl.Float64, strict=False),
        pl.col("sale_status").cast(pl.Int32, strict=False),
        *[_clean_text_expr(col_name) for col_name in TEXT_COLUMNS],
    ).drop("manufacturer", strict=False)

    lf = lf.with_columns(
        *[
            pl.col(col_name).fill_null("unknown").alias(f"{col_name}_clean")
            for col_name in CATEGORY_COLUMNS
        ],
        pl.col("brand").fill_null("unknown").alias("brand_clean"),
        pl.col("description").fill_null("").alias("description_clean"),
    )

    lf = lf.with_columns(
        *[
            (pl.col(f"{col_name}_clean") != "unknown").cast(pl.Int8).alias(f"_{col_name}_present")
            for col_name in CATEGORY_COLUMNS
        ],
    )

    lf = lf.with_columns(
        pl.when(pl.col("category_clean") != "unknown")
        .then(pl.col("category_clean"))
        .when(pl.col("category_l3_clean") != "unknown")
        .then(pl.col("category_l3_clean"))
        .when(pl.col("category_l2_clean") != "unknown")
        .then(pl.col("category_l2_clean"))
        .when(pl.col("category_l1_clean") != "unknown")
        .then(pl.col("category_l1_clean"))
        .otherwise(pl.lit("unknown"))
        .alias("leaf_category"),
    )

    lf = lf.with_columns(
        (pl.col("brand_clean") == "unknown").cast(pl.Int8).alias("is_brand_missing"),
        pl.len().over("brand_clean").cast(pl.Int64).alias("brand_item_count"),
        pl.col("price").is_null().cast(pl.Int8).alias("is_price_missing"),
        pl.col("price").log1p().alias("log_price"),
    )

    lf = lf.with_columns(
        (pl.col("price").median().over("leaf_category")).alias("_leaf_price_median"),
        pl.col("price").rank("average").alias("_price_rank_global"),
        pl.col("price").count().alias("_price_count_global"),
        pl.col("price").rank("average").over("leaf_category").alias("_price_rank_leaf"),
        pl.col("price").count().over("leaf_category").alias("_price_count_leaf"),
    ).with_columns(
        pl.when((pl.col("_leaf_price_median").is_null()) | (pl.col("_leaf_price_median") == 0))
        .then(None)
        .otherwise(pl.col("price") / pl.col("_leaf_price_median"))
        .alias("relative_price_to_leaf_category_median"),
        _price_bucket(pl.col("price"), pl.col("_price_rank_global"), pl.col("_price_count_global")).alias("price_bucket_global"),
        _price_bucket(pl.col("price"), pl.col("_price_rank_leaf"), pl.col("_price_count_leaf")).alias("price_bucket_in_leaf_category"),
    )

    lf = lf.with_columns(
        pl.concat_str(
            [
                pl.col("category_l1_clean"),
                pl.col("category_l2_clean"),
                pl.col("category_l3_clean"),
                pl.col("category_clean"),
                pl.col("description_clean"),
                pl.col("brand_clean"),
            ],
            separator=" ",
        ).alias("_feature_text")
    )

    alpha_pattern = r"(?:^|[^a-z0-9])(?:size\s*)?(xxxl|xxl|xl|xs|s|m|l)(?:$|[^a-z0-9])"
    age_month_pattern = r"(?:^|[^a-z0-9])(\d+(?:[.,]\d+)?)\s*(?:tháng|thang|months?|m)(?:$|[^a-z])"
    age_year_pattern = r"(?:^|[^a-z0-9])(\d+(?:[.,]\d+)?)\s*(?:tuổi|tuoi|years?|yrs?|y)(?:$|[^a-z])"
    numeric_pattern = r"(?:^|[^a-z0-9])(?:size|sz|cỡ|co)\s*(80|90|100|110)(?:$|[^0-9])"
    volume_ml_pattern = r"(?:^|[^a-z0-9])(\d+(?:[.,]\d+)?)\s*ml(?:$|[^a-z])"
    volume_l_pattern = r"(?:^|[^a-z0-9])(\d+(?:[.,]\d+)?)\s*l(?:$|[^a-z])"
    weight_kg_pattern = r"(?:^|[^a-z0-9])(\d+(?:[.,]\d+)?)\s*kg(?:$|[^a-z])"
    weight_g_pattern = r"(?:^|[^a-z0-9])(\d+(?:[.,]\d+)?)\s*g(?:$|[^a-z])"

    size_exprs = []
    for source_name, col_name in SOURCE_COLUMNS:
        size_exprs.extend(
            [
                _number_from(col_name, age_month_pattern).alias(f"_age_m_{source_name}"),
                _number_from(col_name, age_year_pattern).alias(f"_age_y_{source_name}"),
                _number_from(col_name, numeric_pattern).alias(f"_num_{source_name}"),
                _number_from(col_name, volume_ml_pattern).alias(f"_vol_ml_{source_name}"),
                _number_from(col_name, volume_l_pattern).alias(f"_vol_l_{source_name}"),
                _number_from(col_name, weight_g_pattern).alias(f"_wt_g_{source_name}"),
                _number_from(col_name, weight_kg_pattern).alias(f"_wt_kg_{source_name}"),
                _alpha_from(col_name, alpha_pattern).alias(f"_alpha_{source_name}"),
            ]
        )
    lf = lf.with_columns(*size_exprs)

    lf = lf.with_columns(
        *[
            pl.coalesce([pl.col(f"_age_m_{source_name}"), pl.col(f"_age_y_{source_name}") * 12])
            .round(0)
            .alias(f"_age_{source_name}")
            for source_name, _ in SOURCE_COLUMNS
        ],
        *[
            pl.coalesce([pl.col(f"_vol_ml_{source_name}"), pl.col(f"_vol_l_{source_name}") * 1000])
            .round(0)
            .alias(f"_volume_{source_name}")
            for source_name, _ in SOURCE_COLUMNS
        ],
        *[
            pl.coalesce([pl.col(f"_wt_g_{source_name}"), pl.col(f"_wt_kg_{source_name}") * 1000])
            .round(0)
            .alias(f"_weight_{source_name}")
            for source_name, _ in SOURCE_COLUMNS
        ],
    )

    lf = lf.with_columns(
        pl.coalesce([pl.col(f"_age_{source_name}") for source_name, _ in SOURCE_COLUMNS]).alias("size_age_month"),
        pl.coalesce([pl.col(f"_num_{source_name}") for source_name, _ in SOURCE_COLUMNS]).alias("size_numeric"),
        pl.coalesce([pl.col(f"_volume_{source_name}") for source_name, _ in SOURCE_COLUMNS]).alias("size_volume_ml"),
        pl.coalesce([pl.col(f"_weight_{source_name}") for source_name, _ in SOURCE_COLUMNS]).alias("size_weight_g"),
        pl.coalesce([pl.col(f"_alpha_{source_name}") for source_name, _ in SOURCE_COLUMNS]).alias("size_alpha"),
    )

    lf = lf.with_columns(_alpha_order_expr().alias("size_alpha_order"))

    lf = lf.with_columns(
        pl.when(pl.col("size_age_month").is_not_null())
        .then(pl.lit("age_month"))
        .when(pl.col("size_numeric").is_not_null())
        .then(pl.lit("numeric_size"))
        .when(pl.col("size_volume_ml").is_not_null())
        .then(pl.lit("volume_ml"))
        .when(pl.col("size_weight_g").is_not_null())
        .then(pl.lit("weight_g"))
        .when(pl.col("size_alpha").is_not_null())
        .then(pl.lit("alpha"))
        .otherwise(pl.lit("unknown"))
        .alias("size_type")
    )

    lf = lf.with_columns(
        pl.when(pl.col("size_type") == "age_month")
        .then(_int_text(pl.col("size_age_month")) + pl.lit("M"))
        .when(pl.col("size_type") == "numeric_size")
        .then(pl.lit("SIZE_") + _int_text(pl.col("size_numeric")))
        .when(pl.col("size_type") == "volume_ml")
        .then(_int_text(pl.col("size_volume_ml")) + pl.lit("ML"))
        .when(pl.col("size_type") == "weight_g")
        .then(_int_text(pl.col("size_weight_g")) + pl.lit("G"))
        .when(pl.col("size_type") == "alpha")
        .then(pl.col("size_alpha"))
        .otherwise(pl.lit("unknown"))
        .alias("size_clean"),
        pl.when(pl.col("size_type") == "age_month")
        .then(pl.col("size_age_month"))
        .when(pl.col("size_type") == "numeric_size")
        .then(pl.col("size_numeric"))
        .when(pl.col("size_type") == "volume_ml")
        .then(pl.col("size_volume_ml"))
        .when(pl.col("size_type") == "weight_g")
        .then(pl.col("size_weight_g"))
        .when(pl.col("size_type") == "alpha")
        .then(pl.col("size_alpha_order"))
        .otherwise(None)
        .cast(pl.Int64, strict=False)
        .alias("size_value"),
    )

    lf = lf.with_columns(
        (pl.col("size_clean") == "unknown").cast(pl.Int8).alias("is_size_missing"),
    )

    pack_pattern_1 = r"(?:combo|set|bộ|bo|hộp|hop)\s*(\d+)"
    pack_pattern_2 = r"(?:^|[^0-9])(\d+)\s*(?:cái|cai|chiếc|chiec|miếng|mieng)(?:$|[^a-z])"
    lf = lf.with_columns(
        pl.concat_str(
            [
                pl.col("size").fill_null(""),
                pl.col("description_clean"),
                pl.col("category_clean"),
                pl.col("category_l3_clean"),
                pl.col("category_l2_clean"),
                pl.col("category_l1_clean"),
            ],
            separator=" ",
        )
        .str.to_lowercase()
        .alias("_all_size_text")
    ).with_columns(
        pl.coalesce(
            [
                _number_from("_all_size_text", pack_pattern_1),
                _number_from("_all_size_text", pack_pattern_2),
            ]
        )
        .cast(pl.Int64, strict=False)
        .alias("pack_count"),
        pl.col("_all_size_text")
        .str.contains(r"(combo|set|bộ|bo|hộp|hop)\s*\d+|\d+\s*(cái|cai|chiếc|chiec|miếng|mieng)", literal=False)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("is_combo_or_set"),
    )

    lf = lf.with_columns(
        _contains_any_text(BABY_KEYWORDS).fill_null(False).cast(pl.Int8).alias("is_explicit_baby_item"),
        _contains_any_text(MATERNITY_KEYWORDS).fill_null(False).cast(pl.Int8).alias("is_explicit_maternity_item"),
    )

    completeness_terms = [
        pl.col("price").is_not_null().cast(pl.Float64),
        (pl.col("category_l1_clean") != "unknown").cast(pl.Float64),
        (pl.col("category_l2_clean") != "unknown").cast(pl.Float64),
        (pl.col("category_l3_clean") != "unknown").cast(pl.Float64),
        (pl.col("category_clean") != "unknown").cast(pl.Float64),
        (pl.col("brand_clean") != "unknown").cast(pl.Float64),
        (pl.col("description_clean") != "").cast(pl.Float64),
        (pl.col("size_clean") != "unknown").cast(pl.Float64),
    ]
    score = completeness_terms[0]
    for term in completeness_terms[1:]:
        score = score + term

    temp_cols = [
        "_feature_text",
        "_all_size_text",
        "_leaf_price_median",
        "_price_rank_global",
        "_price_count_global",
        "_price_rank_leaf",
        "_price_count_leaf",
        "_category_l1_present",
        "_category_l2_present",
        "_category_l3_present",
        "_category_present",
        "size",
        "brand",
        "description",
        "category_l1",
        "category_l2",
        "category_l3",
        "category",
        "size_age_month",
        "size_numeric",
        "size_volume_ml",
        "size_weight_g",
        "size_alpha",
        "size_alpha_order",
    ]
    for source_name, _ in SOURCE_COLUMNS:
        temp_cols.extend(
            [
                f"_age_m_{source_name}",
                f"_age_y_{source_name}",
                f"_age_{source_name}",
                f"_num_{source_name}",
                f"_vol_ml_{source_name}",
                f"_vol_l_{source_name}",
                f"_volume_{source_name}",
                f"_wt_g_{source_name}",
                f"_wt_kg_{source_name}",
                f"_weight_{source_name}",
                f"_alpha_{source_name}",
            ]
        )

    return (
        lf.with_columns((score / len(completeness_terms)).round(4).alias("metadata_completeness_score"))
        .drop(temp_cols, strict=False)
        .select(OUTPUT_COLUMNS)
    )


def _distribution(lf: pl.LazyFrame, col_name: str) -> pl.DataFrame:
    return lf.group_by(col_name).agg(pl.len().alias("n_rows")).sort("n_rows", descending=True).collect()


def validate_clean_items_df(items_clean: pl.DataFrame | pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Return compact validation stats for cleaned item facts."""
    lf = _as_lazy(items_clean)

    return {
        "row_counts": lf.select(pl.len().alias("n_rows")).collect(),
        "item_id_stats": lf.select(
            pl.col("item_id").n_unique().alias("n_unique_item_id"),
            (pl.len() - pl.col("item_id").n_unique()).alias("n_duplicate_item_id"),
        ).collect(),
        "missing_rates": lf.select(
            pl.col("price").is_null().mean().alias("price_missing_rate"),
            (pl.col("size_clean") == "unknown").mean().alias("size_clean_unknown_rate"),
        ).collect(),
        "size_type_distribution": _distribution(lf, "size_type"),
        "top_size_unknown_leaf_category": (
            lf.filter(pl.col("size_clean") == "unknown")
            .group_by("leaf_category")
            .agg(pl.len().alias("n_size_unknown"))
            .sort("n_size_unknown", descending=True)
            .limit(20)
            .collect()
        ),
        "is_explicit_baby_item_distribution": _distribution(lf, "is_explicit_baby_item"),
        "is_explicit_maternity_item_distribution": _distribution(lf, "is_explicit_maternity_item"),
        "metadata_completeness_score_distribution": _distribution(lf, "metadata_completeness_score"),
    }

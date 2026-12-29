import os
from collections.abc import Sequence

from src.utils.logger import get_logger
from src.utils.spark_utils import get_spark_session
from src.validation.input_consistency import (
    HIGH_END_GPU_TIERS,
    NON_LAPTOP_CATEGORIES,
    PRICE_SPEC_FLOORS_VND,
)
from pyspark.sql import Column, SparkSession
from pyspark.sql.functions import (
    col,
    lit,
    when,
    coalesce,
    lower,
    trim,
    regexp_extract,
    log1p,
)

logger = get_logger(__name__, log_file="logs/etl_pipeline/gold.log")

def _safe_cast_float(str_col):
    """Ép kiểu chuỗi sang float an toàn, trả về NULL nếu chuỗi rỗng hoặc NULL."""
    return when((str_col.isNotNull()) & (trim(str_col) != ""), str_col.cast("float")).otherwise(lit(None))

def build_gold_clean_filter(available_cols: Sequence[str]) -> Column:
    """Build a single Spark Column predicate enforcing price bounds, laptop scope, and consistency."""
    col_set = (
        set(available_cols)
        if isinstance(available_cols, (list, tuple, set, frozenset))
        else set()
    )

    expr = (
        col("target_price").isNotNull()
        & (col("target_price") >= 500000.0)
        & (col("target_price") <= 200000000.0)
    )

    if "device_category" in col_set:
        expr = expr & (
            col("device_category").isNull()
            | (~col("device_category").isin(sorted(NON_LAPTOP_CATEGORIES)))
        )

    if "is_severe_conflict" in col_set:
        expr = expr & (
            col("is_severe_conflict").isNull() | (col("is_severe_conflict") == 0)
        )

    has_brand = "canonical_brand" in col_set
    has_cpu_family = "cpu_family" in col_set
    has_cpu_vendor = "cpu_vendor" in col_set
    has_gpu_family = "gpu_family" in col_set
    has_gpu_tier = "gpu_tier" in col_set

    if has_brand and (has_cpu_family or has_cpu_vendor or has_gpu_family):
        brand_c = coalesce(col("canonical_brand"), lit("unknown"))
        invalid_clauses = []
        if has_cpu_family:
            invalid_clauses.append((~brand_c.isin(["Apple", "unknown"])) & (col("cpu_family") == "apple-m"))
        if has_gpu_family:
            invalid_clauses.append((~brand_c.isin(["Apple", "unknown"])) & (col("gpu_family") == "apple_integrated"))
            invalid_clauses.append((brand_c == "Apple") & col("gpu_family").isin(["rtx", "gtx"]))
        if has_cpu_vendor:
            invalid_clauses.append((brand_c == "Apple") & (col("cpu_vendor") == "amd"))
        for clause in invalid_clauses:
            expr = expr & (~clause)

    if has_gpu_tier:
        gpu_tier_c = coalesce(col("gpu_tier"), lit("unknown"))
        expr = expr & (
            (~gpu_tier_c.isin(sorted(HIGH_END_GPU_TIERS)))
            | (col("target_price") >= PRICE_SPEC_FLOORS_VND["high_end_dgpu_or_m3_plus"])
        )

    if has_gpu_family or has_cpu_family:
        mid_high_clauses = []
        if has_gpu_family:
            mid_high_clauses.append(coalesce(col("gpu_family"), lit("unknown")) == "rtx")
        if has_cpu_family:
            mid_high_clauses.append(coalesce(col("cpu_family"), lit("unknown")).isin(["apple-m", "core-ultra"]))
        is_mid_high = mid_high_clauses[0]
        for clause in mid_high_clauses[1:]:
            is_mid_high = is_mid_high | clause
        expr = expr & (
            (~is_mid_high)
            | (col("target_price") >= PRICE_SPEC_FLOORS_VND["rtx_or_apple_m_or_ultra"])
        )

    if "ram_gb" in col_set or "ssd_gb" in col_set:
        storage_ram_clauses = []
        if "ram_gb" in col_set:
            storage_ram_clauses.append(coalesce(col("ram_gb"), lit(0.0)) >= 32.0)
        if "ssd_gb" in col_set:
            storage_ram_clauses.append(coalesce(col("ssd_gb"), lit(0.0)) >= 1024.0)
        is_high_spec = storage_ram_clauses[0]
        for clause in storage_ram_clauses[1:]:
            is_high_spec = is_high_spec | clause
        expr = expr & (
            (~is_high_spec)
            | (col("target_price") >= PRICE_SPEC_FLOORS_VND["high_ram_or_1tb_ssd"])
        )

    return expr


def process_gold_layer(spark: SparkSession = None, quarantine_dir: str | None = None):
    is_owner = False
    if spark is None:
        spark = get_spark_session("GoldLayer_FeatureEngineering")
        is_owner = True

    silver_dir = os.getenv("DATALAKE_SILVER_DIR", "./data/processed/silver_layer")
    gold_dir = os.getenv("DATALAKE_GOLD_DIR", "./data/features/gold_layer")
    resolved_quarantine_dir = quarantine_dir if quarantine_dir is not None else os.getenv("DATALAKE_QUARANTINE_DIR")

    logger.info(f"Reading data from Silver layer: {silver_dir}")

    try:
        df_silver = spark.read.parquet(silver_dir)

        
        # 1. Lọc bỏ Outliers giá, máy không phải laptop, mâu thuẫn nghiêm trọng & bất hợp lý cấu hình–giá
        clean_filter = build_gold_clean_filter(df_silver.columns)
        df_filtered = df_silver.filter(clean_filter)

        if resolved_quarantine_dir:
            df_quarantine = df_silver.filter(~clean_filter)
            logger.info(f"Saving quarantined rows Parquet to: {resolved_quarantine_dir}")
            os.makedirs(resolved_quarantine_dir, exist_ok=True)
            df_quarantine.write.format("parquet") \
                .option("compression", "snappy") \
                .mode("overwrite") \
                .save(resolved_quarantine_dir)

        
        # 2. Đồng bộ đặc trưng phần cứng: RAM & Ổ cứng (SSD, HDD, Dual Drive)
        # Tận dụng trực tiếp ram_gb, ssd_gb, hdd_gb, has_dual_drive từ Silver Layer
        df_hw = df_filtered
        if "ram_gb" not in df_hw.columns and "raw_ram" in df_hw.columns:
            ram_str = regexp_extract(lower(col("raw_ram")), r"(\d+)\s*gb", 1)
            df_hw = df_hw.withColumn("ram_gb", _safe_cast_float(ram_str))

        if "ssd_gb" not in df_hw.columns:
            if "storage_gb" in df_hw.columns:
                df_hw = df_hw.withColumn("ssd_gb", col("storage_gb").cast("float"))
            elif "raw_hard_drive" in df_hw.columns:
                storage_tb_str = regexp_extract(lower(col("raw_hard_drive")), r"(\d+(?:\.\d+)?)\s*tb", 1)
                storage_tb = _safe_cast_float(storage_tb_str) * 1024.0
                storage_gb_str = regexp_extract(lower(col("raw_hard_drive")), r"(\d+)\s*gb", 1)
                storage_gb = _safe_cast_float(storage_gb_str)
                df_hw = df_hw.withColumn(
                    "ssd_gb",
                    when((storage_tb.isNotNull()) & (storage_tb > 0), storage_tb).otherwise(storage_gb)
                )
            else:
                df_hw = df_hw.withColumn("ssd_gb", lit(0.0))

        if "hdd_gb" not in df_hw.columns:
            df_hw = df_hw.withColumn("hdd_gb", lit(0.0))

        if "has_dual_drive" not in df_hw.columns:
            df_hw = df_hw.withColumn(
                "has_dual_drive",
                when((col("ssd_gb") > 0) & (col("hdd_gb") > 0), 1).otherwise(0)
            )

        if "region_group" not in df_hw.columns and "region_name" in df_hw.columns:
            reg_lower = lower(coalesce(col("region_name"), lit("")))
            df_hw = df_hw.withColumn(
                "region_group",
                when(reg_lower.contains("hồ chí minh") | reg_lower.contains("tp hcm") | reg_lower.contains("sài gòn"), lit("hcm"))
                .when(reg_lower.contains("hà nội"), lit("hanoi"))
                .when(reg_lower.contains("đà nẵng"), lit("da_nang"))
                .when(reg_lower.contains("hải phòng") | reg_lower.contains("cần thơ") | reg_lower.contains("bình dương") | reg_lower.contains("đồng nai"), lit("tier_2"))
                .otherwise(lit("other"))
            )

        
        # 3. Lọc bỏ các cột Data Lineage (_src) và Xử lý Missing Values
        cols_to_drop = [c for c in df_hw.columns if c.endswith("_src")]
        df_preprocessed = df_hw.drop(*cols_to_drop).fillna({
            "has_warranty": 0,
            "has_bundle": 0,
            "is_like_new": 0,
            "is_repaired": 0,
            "is_gpu_inferred": 0,
            "seller_sold_count": 0,
        })

        
        # 4. Phân nhóm Đặc trưng (Features Selection theo Refactored Silver & EDA)
        '''A. Nhóm đặc trưng cốt lõi (Must-have features) & Bổ trợ giá trị (Value-add features):
            - Numeric: ram_gb, ssd_gb, hdd_gb, cpu_gen, screen_size_inch, seller_sold_count
            - Categorical: canonical_brand, canonical_series, device_category, cpu_vendor, cpu_family,
                           gpu_type, gpu_tier, gpu_family, canonical_resolution, touch_sensitive, origin_type, region_group
            - Binary: has_warranty, has_bundle, is_like_new, is_repaired, is_gpu_inferred
        
         B. Đã loại bỏ các biến thiếu cực đoan (>95% missing), tương quan r ≈ 0, near-zero variance, hoặc không có ý nghĩa thống kê ANOVA:
            - Thiếu cực đoan: year_purchase (99.8%), year_production (98.4%), battery_cycles/hours/pct (>99%),
                              condition_pct (97.8%), origin_country (95.2%), is_new_seal (98.8%), battery_condition
            - Tương quan r ≈ 0: seller_rating (0.028), is_seller_rating_missing
            - Near-zero variance: has_dual_drive (chỉ có 3/9.497 dòng = 0.03% positive)
            - Không có ý nghĩa thống kê (One-Way ANOVA): is_upgraded (F = 0.13, p = 0.7197 > 0.05)
            - Đã chuẩn hóa: brand_name -> canonical_brand; product_line -> canonical_series;
                           resolution -> canonical_resolution; bổ sung gpu_tier; ward_name -> region_group'''

        categorical_cols = [
            "canonical_brand",
            "canonical_series",
            "device_category",
            "cpu_vendor",
            "cpu_family",
            "gpu_type",
            "gpu_tier",
            "gpu_family",
            "canonical_resolution",
            "touch_sensitive",
            "origin_type",
            "region_group",
        ]
        df_clean = df_preprocessed.fillna({c: "unknown" for c in categorical_cols})

        binary_cols = [
            "has_warranty",
            "has_bundle",
            "is_like_new",
            "is_repaired",
            "is_gpu_inferred",
        ]
        for c in binary_cols:
            if c in df_clean.columns:
                df_clean = df_clean.withColumn(c, col(c).cast("float"))

        numeric_cols = [
            "ram_gb",
            "ssd_gb",
            "hdd_gb",
            "cpu_gen",
            "screen_size_inch",
            "seller_sold_count",
        ]
        for c in numeric_cols:
            if c in df_clean.columns:
                df_clean = df_clean.withColumn(f"{c}_imputed", col(c).cast("float"))

        
        # 5. Keep numeric nulls intact so src.ml.dataset imputes on X_train only (no leakage)
        df_gold = df_clean.withColumn("log_price", log1p(col("target_price")))

        tabular_numeric_cols = [f"{c}_imputed" for c in numeric_cols]
        df_gold_output = df_gold.select(
            "post_id",
            "target_price",
            "log_price",
            *binary_cols,
            *tabular_numeric_cols,
            *categorical_cols,
        )

        logger.info(f"Saving Gold features Parquet to: {gold_dir}")
        os.makedirs(gold_dir, exist_ok=True)
        df_gold_output.write.format("parquet") \
            .option("compression", "snappy") \
            .mode("overwrite") \
            .save(gold_dir)

        logger.info("Successfully finished Gold layer Feature Engineering pipeline.")
        return df_gold_output

    except Exception as e:
        logger.error(f"Error in Gold layer Feature Engineering: {e}")
        raise
    finally:
        if is_owner:
            logger.info("Stopping SparkSession...")
            spark.stop()


if __name__ == "__main__":
    process_gold_layer()

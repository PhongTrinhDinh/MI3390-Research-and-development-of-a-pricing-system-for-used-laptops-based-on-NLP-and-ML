from unittest.mock import MagicMock, patch
import pytest

from src.data_pipeline.gold_layer import process_gold_layer


@pytest.fixture
def mock_spark_environment():
    """Thiết lập mock cho SparkContext để tránh assertion JVM khi gọi các hàm Spark SQL và ML."""
    from pyspark import SparkContext
    sc = MagicMock()
    sc._jvm.PythonUtils.getBroadcastThreshold.return_value = 1048576
    SparkContext._active_spark_context = sc
    SparkContext._jvm = sc._jvm
    return sc


def test_process_gold_layer_success(mock_spark_environment, tmp_path, monkeypatch):
    """Kiểm tra toàn bộ luồng pipeline Gold Layer: lọc outlier giá, giữ null cột số (không Imputer), lưu Parquet, đóng Spark."""
    monkeypatch.setenv("DATALAKE_GOLD_DIR", str(tmp_path / "gold_layer"))

    mock_spark = MagicMock(name="SparkSession")
    mock_df_silver = MagicMock(name="DataFrameSilver")
    mock_df_transformed = MagicMock(name="DataFrameTransformed")
    mock_writer = MagicMock(name="DataFrameWriter")

    # Spark read chain
    mock_spark.read.parquet.return_value = mock_df_silver

    # DataFrame transformation chain
    mock_df_silver.filter.return_value = mock_df_transformed
    mock_df_transformed.withColumn.return_value = mock_df_transformed
    mock_df_transformed.drop.return_value = mock_df_transformed
    mock_df_transformed.fillna.return_value = mock_df_transformed
    mock_df_transformed.columns = [
        "post_id",
        "target_price",
        "brand_name_src",
        "product_line_src",
        "ram_gb",
        "ssd_gb",
        "hdd_gb",
        "cpu_gen",
        "screen_size_inch",
        "seller_sold_count",
    ]

    # Output writer chain
    mock_df_transformed.select.return_value = mock_df_transformed
    mock_df_transformed.write.format.return_value = mock_writer
    mock_writer.option.return_value = mock_writer
    mock_writer.mode.return_value = mock_writer

    with patch("src.data_pipeline.gold_layer.get_spark_session", return_value=mock_spark) as mock_get_spark:
        df_out = process_gold_layer()

        # 1. Kiểm tra khởi tạo SparkSession
        mock_get_spark.assert_called_once_with("GoldLayer_FeatureEngineering")

        # 2. Kiểm tra đọc từ Silver
        mock_spark.read.parquet.assert_called_once()

        # 3. Kiểm tra lọc outlier trên target_price
        mock_df_silver.filter.assert_called_once()

        # 4. Kiểm tra loại bỏ cột _src
        mock_df_transformed.drop.assert_called_once_with("brand_name_src", "product_line_src")

        # 5. Kiểm tra giữ nguyên cột số dạng *_imputed (không fit Imputer trên toàn bộ dataset)
        created_cols = [call.args[0] for call in mock_df_transformed.withColumn.call_args_list]
        for c in (
            "ram_gb_imputed",
            "ssd_gb_imputed",
            "hdd_gb_imputed",
            "cpu_gen_imputed",
            "screen_size_inch_imputed",
            "seller_sold_count_imputed",
        ):
            assert c in created_cols

        # 6. Kiểm tra select đúng tên cột Tabular Clean features (không còn cột features vector)
        expected_cols = [
            "post_id",
            "target_price",
            "log_price",
            # binary_cols
            "has_warranty",
            "has_bundle",
            "is_like_new",
            "is_repaired",
            "is_gpu_inferred",
            # tabular_numeric_cols
            "ram_gb_imputed",
            "ssd_gb_imputed",
            "hdd_gb_imputed",
            "cpu_gen_imputed",
            "screen_size_inch_imputed",
            "seller_sold_count_imputed",
            # categorical_cols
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
        mock_df_transformed.select.assert_called_once_with(*expected_cols)
        assert df_out == mock_df_transformed

        # 7. Kiểm tra lưu dữ liệu Gold Parquet với snappy compression
        mock_df_transformed.write.format.assert_called_once_with("parquet")
        mock_writer.option.assert_called_once_with("compression", "snappy")
        mock_writer.mode.assert_called_once_with("overwrite")
        mock_writer.save.assert_called_once()

        # 8. Đảm bảo dọn dẹp đóng SparkSession
        mock_spark.stop.assert_called_once()


def test_process_gold_layer_error_handling(mock_spark_environment):
    """Kiểm tra khi xảy ra lỗi trong pipeline, log lỗi được ghi lại và spark.stop() luôn được gọi."""
    mock_spark = MagicMock(name="SparkSession")
    mock_spark.read.parquet.side_effect = RuntimeError("Silver Parquet file corrupted or missing")

    with (
        patch("src.data_pipeline.gold_layer.get_spark_session", return_value=mock_spark),
        patch("src.data_pipeline.gold_layer.logger.error") as mock_logger_error,
    ):
        with pytest.raises(RuntimeError, match="Silver Parquet file corrupted or missing"):
            process_gold_layer()

        mock_logger_error.assert_called_once()
        assert "Error in Gold layer Feature Engineering" in mock_logger_error.call_args[0][0]

        # Kiểm tra khối finally luôn gọi spark.stop()
        mock_spark.stop.assert_called_once()


def test_process_gold_layer_preserves_existing_dir_on_write_failure(mock_spark_environment, tmp_path, monkeypatch):
    """Kiểm tra thư mục Gold cũ không bị xóa trước khi ghi nếu Spark write thất bại."""
    gold_dir = tmp_path / "gold_layer"
    gold_dir.mkdir()
    sentinel = gold_dir / "part-existing.parquet"
    sentinel.write_bytes(b"existing-good-data")
    monkeypatch.setenv("DATALAKE_GOLD_DIR", str(gold_dir))

    mock_spark = MagicMock(name="SparkSession")
    mock_df_silver = MagicMock(name="DataFrameSilver")
    mock_df_transformed = MagicMock(name="DataFrameTransformed")
    mock_writer = MagicMock(name="DataFrameWriter")

    mock_spark.read.parquet.return_value = mock_df_silver
    mock_df_silver.filter.return_value = mock_df_transformed
    mock_df_transformed.withColumn.return_value = mock_df_transformed
    mock_df_transformed.drop.return_value = mock_df_transformed
    mock_df_transformed.fillna.return_value = mock_df_transformed
    mock_df_transformed.columns = ["post_id", "target_price"]
    mock_df_transformed.select.return_value = mock_df_transformed
    mock_df_transformed.write.format.return_value = mock_writer
    mock_writer.option.return_value = mock_writer
    mock_writer.mode.return_value = mock_writer
    mock_writer.save.side_effect = RuntimeError("disk full")

    with patch("src.data_pipeline.gold_layer.get_spark_session", return_value=mock_spark):
        with pytest.raises(RuntimeError, match="disk full"):
            process_gold_layer()

    assert sentinel.exists()
    assert sentinel.read_bytes() == b"existing-good-data"
    mock_spark.stop.assert_called_once()


def test_hardware_extraction_and_gift_flags_regex():
    """Kiểm tra các biểu thức regex trích xuất RAM, Ổ cứng và cờ quà tặng hoạt động chính xác."""
    import re

    # 1. Trích xuất RAM (GB)
    ram_re = re.compile(r"(\d+)\s*gb", re.I)
    assert ram_re.search("16 GB").group(1) == "16"
    assert ram_re.search("8gb ddr4").group(1) == "8"
    assert ram_re.search("32 gb").group(1) == "32"

    # 2. Trích xuất Dung lượng ổ cứng (GB / TB)
    tb_re = re.compile(r"(\d+(?:\.\d+)?)\s*tb", re.I)
    gb_re = re.compile(r"(\d+)\s*gb", re.I)

    m_tb = tb_re.search("1 TB SSD")
    assert m_tb is not None
    assert float(m_tb.group(1)) * 1024.0 == 1024.0

    m_gb = gb_re.search("512 GB NVMe")
    assert m_gb is not None
    assert float(m_gb.group(1)) == 512.0

    # 3. Phân loại loại ổ cứng
    def classify_storage(drive_type_str):
        s = (drive_type_str or "").lower()
        if "ssd" in s:
            return "ssd"
        if "hdd" in s:
            return "hdd"
        return "unknown"

    assert classify_storage("SSD NVMe PCIe") == "ssd"
    assert classify_storage("HDD 5400rpm") == "hdd"
    assert classify_storage("") == "unknown"

    # 4. Trích xuất cờ quà tặng (Bundles)
    gift_mouse_re = re.compile(r"chuột|mouse", re.I)
    gift_bag_re = re.compile(r"balo|ba\s*lô|túi|cặp", re.I)
    gift_charger_re = re.compile(r"sạc|cáp|adapter", re.I)

    text1 = "tặng chuột không dây và túi chống sốc"
    assert bool(gift_mouse_re.search(text1)) is True
    assert bool(gift_bag_re.search(text1)) is True
    assert bool(gift_charger_re.search(text1)) is False

    text2 = "kèm sạc zin cáp theo máy"
    assert bool(gift_charger_re.search(text2)) is True
    assert bool(gift_mouse_re.search(text2)) is False


def test_build_gold_clean_filter_includes_contextual_rules_when_columns_present(mock_spark_environment):
    from pyspark.sql.functions import col as spark_col, lit as spark_lit
    from src.data_pipeline.gold_layer import build_gold_clean_filter

    with (
        patch("src.data_pipeline.gold_layer.col", wraps=spark_col) as mock_col,
        patch("src.data_pipeline.gold_layer.lit", wraps=spark_lit),
    ):
        expr_minimal = build_gold_clean_filter(["post_id", "target_price"])
        assert expr_minimal is not None
        minimal_cols = [c.args[0] for c in mock_col.call_args_list]
        assert "target_price" in minimal_cols
        assert "is_severe_conflict" not in minimal_cols

        mock_col.reset_mock()
        expr_full = build_gold_clean_filter([
            "post_id",
            "target_price",
            "device_category",
            "canonical_brand",
            "cpu_vendor",
            "cpu_family",
            "gpu_family",
            "gpu_tier",
            "ram_gb",
            "ssd_gb",
            "is_severe_conflict",
        ])
        assert expr_full is not None
        full_cols = {c.args[0] for c in mock_col.call_args_list}
        for required in ("target_price", "is_severe_conflict", "device_category", "canonical_brand", "cpu_family", "gpu_family", "gpu_tier", "ram_gb", "ssd_gb"):
            assert required in full_cols


def test_process_gold_layer_writes_quarantine_only_when_configured(mock_spark_environment, tmp_path, monkeypatch):
    gold_dir = tmp_path / "gold"
    quarantine_dir = tmp_path / "quarantine"
    monkeypatch.setenv("DATALAKE_GOLD_DIR", str(gold_dir))
    monkeypatch.setenv("DATALAKE_QUARANTINE_DIR", str(quarantine_dir))

    mock_spark = MagicMock(name="SparkSession")
    mock_df_silver = MagicMock(name="DataFrameSilver")
    mock_df_clean = MagicMock(name="DataFrameClean")
    mock_df_quarantine = MagicMock(name="DataFrameQuarantine")
    mock_writer = MagicMock(name="DataFrameWriter")
    mock_q_writer = MagicMock(name="QuarantineWriter")

    mock_spark.read.parquet.return_value = mock_df_silver
    mock_df_silver.columns = [
        "post_id",
        "target_price",
        "device_category",
        "canonical_brand",
        "cpu_vendor",
        "cpu_family",
        "gpu_family",
        "gpu_tier",
        "ram_gb",
        "ssd_gb",
        "is_severe_conflict",
        "contradiction_flags",
    ]
    mock_df_silver.filter.side_effect = [mock_df_clean, mock_df_quarantine]

    mock_df_clean.withColumn.return_value = mock_df_clean
    mock_df_clean.drop.return_value = mock_df_clean
    mock_df_clean.fillna.return_value = mock_df_clean
    mock_df_clean.columns = list(mock_df_silver.columns)
    mock_df_clean.select.return_value = mock_df_clean
    mock_df_clean.write.format.return_value = mock_writer
    mock_writer.option.return_value = mock_writer
    mock_writer.mode.return_value = mock_writer

    mock_df_quarantine.write.format.return_value = mock_q_writer
    mock_q_writer.option.return_value = mock_q_writer
    mock_q_writer.mode.return_value = mock_q_writer

    with patch("src.data_pipeline.gold_layer.get_spark_session", return_value=mock_spark):
        process_gold_layer()

    assert mock_df_silver.filter.call_count == 2
    mock_writer.save.assert_called_once_with(str(gold_dir))
    mock_q_writer.save.assert_called_once_with(str(quarantine_dir))
    mock_spark.stop.assert_called_once()


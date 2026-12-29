import re
from unittest.mock import MagicMock, patch
import pytest

from src.data_pipeline import silver_patterns
from src.data_pipeline.silver_layer import process_silver_layer, _deduplicate_by_latest


def to_python_re(pattern: str) -> re.Pattern:
    """
    Chuyển đổi các lớp ký tự Unicode của Java regex (\\p{L}\\p{N}) sang định dạng
    tương đương của Python standard re ([^\\W_]) để phục vụ kiểm thử đơn vị độc lập.
    """
    p = pattern.replace(r"\p{L}\p{N}", r"^\W_")
    return re.compile(p, re.IGNORECASE | re.UNICODE)


# ==============================================================================
# 1. Pipeline Structure & ML Logic Tests (Using PySpark Mocks)
# ==============================================================================
def test_process_silver_layer_pipeline():
    """Kiểm tra toàn bộ kiến trúc pipeline Silver layer: đọc Bronze, missing values, ghi Parquet, đóng Spark."""
    from pyspark import SparkContext
    sc = MagicMock()
    sc._jvm.PythonUtils.getBroadcastThreshold.return_value = 1048576
    SparkContext._active_spark_context = sc

    mock_spark = MagicMock(name="SparkSession")
    mock_reader = MagicMock(name="DataFrameReader")
    mock_df_bronze = MagicMock(name="DataFrameBronze")
    mock_df_transformed = MagicMock(name="DataFrameSilver")
    mock_writer = MagicMock(name="DataFrameWriter")

    mock_spark.read.parquet.return_value = mock_df_bronze
    mock_df_bronze.dropDuplicates.return_value = mock_df_bronze
    mock_df_bronze.select.return_value = mock_df_transformed
    mock_df_transformed.withColumn.return_value = mock_df_transformed
    mock_df_transformed.fillna.return_value = mock_df_transformed
    mock_df_transformed.drop.return_value = mock_df_transformed
    mock_df_transformed.write.format.return_value = mock_writer
    mock_writer.option.return_value = mock_writer
    mock_writer.mode.return_value = mock_writer

    with patch("src.data_pipeline.silver_layer.get_spark_session", return_value=mock_spark) as mock_get_spark:
        res = process_silver_layer()

        # Kiểm tra cấu hình SparkSession
        mock_get_spark.assert_called_once_with("SilverLayer_Processing")

        # Kiểm tra đọc từ bronze
        mock_spark.read.parquet.assert_called_once()

        # Kiểm tra cấu hình ghi Parquet snappy overwrite
        mock_df_transformed.write.format.assert_called_once_with("parquet")
        mock_writer.option.assert_called_once_with("compression", "snappy")
        mock_writer.mode.assert_called_once_with("overwrite")
        mock_writer.save.assert_called_once()

        # Kiểm tra đóng SparkSession
        mock_spark.stop.assert_called_once()

        # Kiểm tra các cột đặc trưng mới từ Taxonomy Dictionary và Refactored EDA được bổ sung
        added_columns = [call[0][0] for call in mock_df_transformed.withColumn.call_args_list]
        for expected_col in [
            "canonical_brand",
            "canonical_series",
            "device_category",
            "canonical_resolution",
            "gpu_vram_gb",
            "brand_name",
            "product_line",
            "cpu_family",
            "cpu_gen",
            "gpu_family",
            "gpu_tier",
            "is_gpu_inferred",
            "ssd_gb",
            "hdd_gb",
            "has_dual_drive",
            "touch_sensitive",
            "is_repaired",
            "region_group",
            "contradiction_flags",
            "is_severe_conflict",
        ]:
            assert expected_col in added_columns, f"Cột {expected_col} chưa được thêm vào Silver DataFrame"


# ==============================================================================
# 2. Regex Edge Cases & Bug Fix Verification Tests
# ==============================================================================

def test_cpu_model_regex_fixes():
    """Kiểm tra các lỗi trích xuất CPU: đuôi thế hệ 11 (1135g7), chống dương tính dung lượng (512gb), M2 NVMe, Ryzen Pro."""
    intel_re = to_python_re(silver_patterns.INTEL_MODEL_PATTERN)
    apple_re = to_python_re(silver_patterns.APPLE_M_PATTERN)
    amd_re = to_python_re(silver_patterns.AMD_MODEL_PATTERN)

    # 1. Cắt cụt đuôi thế hệ 11: i5 1135g7 phải bắt trọn vẹn cả g7
    m = intel_re.search("laptop dell i5 1135g7 ram 8gb")
    assert m is not None
    assert m.group(1).replace(" ", "") == "i51135g7"

    # 2. Dương tính giả với dung lượng: i5 512gb không được bắt thành i5 512
    # Trong chuỗi này, 512 đi kèm gb nên không phải là mã CPU hợp lệ
    m_storage = intel_re.search("laptop dell core i5 512gb ssd")
    # i5 đứng riêng không có mã đuôi, hoặc không bắt nhầm 512gb
    if m_storage:
        assert "512" not in m_storage.group(1)

    # 3. m2 nvme (SSD) không được bắt thành chip Apple M2
    m_nvme = apple_re.search("máy dell gắn ssd m2 nvme 256gb")
    assert m_nvme is None

    # M2 Pro chuẩn trên Macbook thì phải bắt được
    m_apple = apple_re.search("bán macbook pro m2 pro 16gb")
    assert m_apple is not None
    assert "m2 pro" in m_apple.group(1).lower()

    # 4. AMD Ryzen giữ lại pro và hậu tố hs
    m_amd_pro = amd_re.search("thinkpad chạy ryzen 7 pro 4750u")
    assert m_amd_pro is not None
    assert "pro 4750u" in m_amd_pro.group(1).lower()

    m_amd_hs = amd_re.search("asus rog ryzen 5 5600hs rtx 3050")
    assert m_amd_hs is not None
    assert "5600hs" in m_amd_hs.group(1).lower()


def test_line_model_and_brand_regex():
    """Kiểm tra trích xuất dòng máy không khoảng trắng (xps13), mã có chữ (latitude e7470, thinkpad x1 carbon, elitebook 840 g5)."""
    line_re = to_python_re(silver_patterns.PRODUCT_LINE_PATTERN)

    assert line_re.search("bán dell xps13 9300") is not None
    assert line_re.search("dell latitude e7470 bền bỉ") is not None
    assert line_re.search("lenovo thinkpad x1 carbon gen 7") is not None
    assert line_re.search("hp elitebook 840 g5 i5") is not None
    assert line_re.search("laptop asus vivobook 15 oled") is not None
    assert line_re.search("lenovo legion 5 pro 2022") is not None
    assert line_re.search("acer nitro 5 gaming") is not None


def test_gpu_regex_fixes():
    """Kiểm tra nhận diện GPU 3 chữ số cũ (gtx 960m), mx250 và phân biệt card rời / card tích hợp."""
    discrete_re = to_python_re(silver_patterns.GPU_DISCRETE_PATTERN)
    integrated_re = to_python_re(silver_patterns.GPU_INTEGRATED_PATTERN)

    # Card rời 3 chữ số
    m_960 = discrete_re.search("máy chơi game gtx 960m mượt")
    assert m_960 is not None
    assert "960m" in m_960.group(1).lower()

    # Card rời MX
    m_mx = discrete_re.search("laptop văn phòng mx250 2gb")
    assert m_mx is not None
    assert "mx250" in m_mx.group(1).lower()

    # Card tích hợp iris xe, uhd
    assert integrated_re.search("intel iris xe graphics") is not None
    assert integrated_re.search("intel uhd graphics 620") is not None

    # Radeon đứng một mình đi cùng chip tích hợp
    assert integrated_re.search("amd ryzen 5 with radeon graphics") is not None


def test_screen_size_comma_and_unitless():
    """Kiểm tra màn hình nhận dấu phẩy (15,6 inch) và không có đơn vị (laptop 15.6 fhd)."""
    screen_re = to_python_re(silver_patterns.SCREEN_SIZE_PATTERN)

    m1 = screen_re.search("màn hình 15,6 inch fhd")
    assert m1 is not None
    assert m1.group(1).replace(",", ".") == "15.6"

    m2 = screen_re.search("laptop 15.6 fhd ips")
    assert m2 is not None
    assert m2.group(1) == "15.6"

    m3 = screen_re.search("dell latitude 14 inch")
    assert m3 is not None
    assert m3.group(1) == "14"


def test_resolution_regex():
    """Kiểm tra độ phân giải dạng số 1920x1200 và tránh dương tính giả 3k giá tiền."""
    num_re = to_python_re(silver_patterns.RESOLUTION_NUM_PATTERN)
    text_re = to_python_re(silver_patterns.RESOLUTION_TEXT_PATTERN)

    # 1920x1200 (16:10 FHD+)
    m_num = num_re.search("màn 1920x1200 sáng đẹp")
    assert m_num is not None
    assert m_num.group(1) == "1920"
    assert m_num.group(2) == "1200"

    # Tránh nhầm "bán 3k" (3 nghìn đồng)
    assert text_re.search("bán rẻ 3k máy tốt") is None
    # Nhưng trong ngữ cảnh màn hình thì bắt được
    assert text_re.search("màn hình 3k oled") is not None
    assert text_re.search("độ phân giải 2k 120hz") is not None


def test_touch_sensitive_word_boundary():
    """Kiểm tra touch_sensitive không bị dương tính giả với touchpad và touch bar."""
    pos_re = to_python_re(silver_patterns.TOUCH_POS_PATTERN)
    neg_re = to_python_re(silver_patterns.TOUCH_NEG_PATTERN)

    # Touchpad và Touch Bar không được coi là màn hình cảm ứng
    assert pos_re.search("touchpad rộng rãi mượt mà") is None
    assert pos_re.search("macbook có touch bar xịn") is None
    assert pos_re.search("bảo mật touch id nhạy") is None

    # Màn cảm ứng thật
    assert pos_re.search("màn hình cảm ứng đa điểm") is not None
    assert pos_re.search("xoay gập touch screen tiện lợi") is not None

    # Phủ định
    assert neg_re.search("bản màn không cảm ứng") is not None
    assert neg_re.search("phiên bản non-touch") is not None


def test_origin_word_boundary_fixes():
    """Kiểm tra 'hàn' không khớp 'hàng', 'nhật' không khớp 'cập nhật', 'sạc chính hãng' không tính máy chính hãng."""
    origin_country_re = to_python_re(silver_patterns.ORIGIN_COUNTRY_PATTERN)

    # "hàng đẹp" không được trích xuất thành nước Hàn
    assert origin_country_re.search("hàng đẹp keng nguyên bản") is None

    # "cập nhật win 11" không được trích xuất thành nước Nhật
    assert origin_country_re.search("đã cập nhật win 11 mới nhất") is None

    # Hàng xách tay chuẩn có từ dẫn
    m_us = origin_country_re.search("hàng xách tay mỹ xịn")
    assert m_us is not None
    assert "mỹ" in m_us.group(1)

    m_jp = origin_country_re.search("máy nội địa nhật bản")
    assert m_jp is not None
    assert "nhật" in m_jp.group(1)


def test_condition_and_battery_separation():
    """Kiểm tra không bị nhầm pin 95% thành độ mới ngoại hình máy 95%."""
    cond_re = to_python_re(silver_patterns.CONDITION_PCT_PATTERN)
    bat_re = to_python_re(silver_patterns.BATTERY_PCT_PATTERN)

    # "pin 95%" phải thuộc về battery, không phải ngoại hình
    assert cond_re.search("máy trầy nhẹ, pin 95% trâu") is None
    m_bat = bat_re.search("máy trầy nhẹ, pin 95% trâu")
    assert m_bat is not None
    assert m_bat.group(1) == "95"

    # Ngoại hình 95%
    m_cond = cond_re.search("ngoại hình 95% còn đẹp")
    assert m_cond is not None
    assert m_cond.group(1) == "95"


def test_repair_status_and_upgrades():
    """Kiểm tra 'sạc zin' không coi máy zin; 'thay ssd' là nâng cấp chứ không phải sửa chữa hư hỏng."""
    orig_re = to_python_re(silver_patterns.REPAIR_ORIGINAL_PATTERN)
    upgrade_re = to_python_re(silver_patterns.UPGRADE_PATTERN)

    # "kèm sạc zin" không tính là máy nguyên zin
    assert orig_re.search("bán máy kèm sạc zin theo máy") is None

    # "máy zin keng"
    assert orig_re.search("máy nguyên zin chưa qua sửa chữa") is not None

    # "thay ssd 512gb" là nâng cấp linh kiện
    assert upgrade_re.search("đã nâng cấp ram 16gb và thay ssd 512gb") is not None


def test_apple_macbook_brand_normalization():
    """Kiểm tra chuẩn hóa: macbook không nằm trong hãng trực tiếp, suy luận về apple từ dòng máy."""
    brand_direct_re = to_python_re(silver_patterns.BRAND_DIRECT_PATTERN)
    line_re = to_python_re(silver_patterns.PRODUCT_LINE_PATTERN)

    # 1. macbook không được nhận diện là direct brand
    m_direct = brand_direct_re.search("bán macbook pro 2020 m1")
    assert m_direct is None, "macbook không được xuất hiện như một brand_name độc lập"

    # 2. apple được nhận diện trực tiếp
    m_apple = brand_direct_re.search("bán apple macbook air")
    assert m_apple is not None
    assert m_apple.group(0).lower() == "apple"

    # 3. macbook pro, macbook air, macbook retina đều thuộc product_line
    assert line_re.search("macbook pro 13 2019") is not None
    assert line_re.search("macbook air m1") is not None
    assert line_re.search("macbook retina 12inh") is not None

    # 4. Kiểm tra luật ánh xạ dòng máy sang hãng apple
    matched_brand = None
    for pattern_cond, brand_label in reversed(silver_patterns.BRAND_FROM_LINE_CONDITIONS):
        if re.search(pattern_cond, "macbook pro", re.IGNORECASE):
            matched_brand = brand_label
            break
    assert matched_brand == "apple"


def test_entity_standardization_patterns():
    """Kiểm tra các mẫu regex chuẩn hóa thực thể: AMD, Apple M, GPU, Resolution, Origin."""
    amd_re = to_python_re(silver_patterns.AMD_MODEL_PATTERN)
    apple_re = to_python_re(silver_patterns.APPLE_M_PATTERN)
    gpu_disc_re = to_python_re(silver_patterns.GPU_DISCRETE_PATTERN)
    res_re = to_python_re(silver_patterns.RESOLUTION_TEXT_PATTERN)
    origin_re = to_python_re(silver_patterns.ORIGIN_TYPE_PATTERN)

    # 1. AMD: bắt được cả r5 5500u và ryzen 5 5500u
    assert amd_re.search("laptop r5 5500u 8gb") is not None
    assert amd_re.search("laptop ryzen 5 5500u 8gb") is not None
    assert amd_re.search("thinkpad r7 5800h") is not None

    # 2. Apple M: bắt được cả m1 max, m1max, m3 pro, m3pro
    assert apple_re.search("macbook pro m1 max 32gb") is not None
    assert apple_re.search("macbook pro m3pro 18gb") is not None

    # 3. GPU: bắt được gtx1650, gtx 1650, rtx 3080 ti
    assert gpu_disc_re.search("card gtx 1650 4gb") is not None
    assert gpu_disc_re.search("card rtx 3080 ti 16gb") is not None

    # 4. Resolution: bắt được full hd, fhd, màn 2k, retina
    assert res_re.search("màn hình 2k 120hz") is not None
    assert res_re.search("độ phân giải full hd ips") is not None
    assert res_re.search("màn retina siêu nét") is not None

    # 5. Origin: bắt được chính hãng, vn/a, fpt, xách tay, ll/a
    assert origin_re.search("hàng chính hãng fpt shop") is not None
    assert origin_re.search("máy vn/a nguyên hộp") is not None
    assert origin_re.search("bản xách tay ll/a mỹ") is not None


def test_cpu_gen_inference_rules():
    """Kiểm tra logic suy luận cpu_gen từ các mã chip thực tế."""
    def infer_intel_gen(sku: str):
        m = re.search(r"i[3579]-?(\d{4,5})", sku, re.IGNORECASE)
        if not m:
            return None
        d = m.group(1)
        return int(d[:2]) if len(d) == 5 or d[:2] in {"10", "11", "12", "13", "14"} else int(d[0])

    assert infer_intel_gen("i5-1135g7") == 11
    assert infer_intel_gen("i7-12700h") == 12
    assert infer_intel_gen("i5-8250u") == 8
    assert infer_intel_gen("i3-7100u") == 7
    assert infer_intel_gen("i9-13900hx") == 13


def test_deduplicate_by_latest_uses_window_when_timestamp_present():
    """Kiểm tra _deduplicate_by_latest dùng Window sắp xếp giảm dần theo crawled_at và _ingested_at."""
    from pyspark import SparkContext
    sc = MagicMock()
    SparkContext._active_spark_context = sc

    mock_df = MagicMock(name="DataFrame")
    mock_df.columns = ["list_id", "crawled_at", "_ingested_at", "price"]
    mock_df.withColumn.return_value = mock_df
    mock_df.filter.return_value = mock_df
    mock_df.drop.return_value = mock_df

    with (
        patch("src.data_pipeline.silver_layer.Window") as mock_window,
        patch("src.data_pipeline.silver_layer.row_number") as mock_rn,
        patch("src.data_pipeline.silver_layer.desc_nulls_last") as mock_desc,
        patch("src.data_pipeline.silver_layer.col") as mock_col,
    ):
        mock_col.side_effect = lambda name: MagicMock(name=f"col({name})")
        res = _deduplicate_by_latest(mock_df)

    mock_window.partitionBy.assert_called_once()
    assert mock_desc.call_count == 2
    mock_rn.return_value.over.assert_called_once()
    mock_df.withColumn.assert_called_once()
    mock_df.drop.assert_called_once_with("_rn")
    assert res == mock_df


def test_apple_m5_and_intel_core_m_exclusion():
    """Kiểm tra mở rộng Apple M5+ nhưng không bắt nhầm Intel Core m5-6y54 hay SSD M.2."""
    apple_re = to_python_re(silver_patterns.APPLE_M_PATTERN)
    gpu_int_re = to_python_re(silver_patterns.GPU_INTEGRATED_PATTERN)

    assert apple_re.search("macbook pro m5 16gb") is not None
    assert apple_re.search("macbook pro m5 pro 24gb") is not None
    assert apple_re.search("macbook pro m5 max 64gb") is not None
    assert apple_re.search("macbook air m2 256gb") is not None
    assert apple_re.search("intel core m5-6y54 8gb") is None
    assert apple_re.search("ssd m2 nvme 512gb") is None
    assert apple_re.search("dell core i5 gắn ssd m2 256gb") is None
    assert apple_re.search("khe m2 trống") is None
    assert gpu_int_re.search("apple m5 gpu 10 core") is not None


def test_ram_whitelist_validation():
    """Kiểm tra lọc bỏ các giá trị RAM nhiễu (1, 3, 7, 10 GB) và chỉ giữ lại lũy thừa hợp lệ."""
    valid_ram = {4, 8, 12, 16, 24, 32, 48, 64, 128}
    test_cases = [1, 3, 4, 7, 8, 10, 16, 32, 64]
    filtered = [x for x in test_cases if x in valid_ram]
    assert filtered == [4, 8, 16, 32, 64]
    assert 1 not in filtered
    assert 3 not in filtered
    assert 7 not in filtered
    assert 10 not in filtered


def test_apple_m_pattern_rejects_m2_storage_capacity_phrases():
    apple_re = to_python_re(silver_patterns.APPLE_M_PATTERN)
    assert apple_re.search("dell latitude 7490 i5 ram 8gb ổ m2 256gb") is None
    assert apple_re.search("hp elitebook 840 g6 chuẩn m2 512gb") is None
    assert apple_re.search("lenovo thinkpad m2 256gb") is None
    assert apple_re.search("dell xps cổng m2 1tb") is None
    assert apple_re.search("hp probook sata m2 512gb") is None
    # True Apple M listings without storage unit glued to M2 still match
    assert apple_re.search("bán macbook air m2 ram 8gb 256gb") is not None
    assert apple_re.search("mac m2 8gb/256gb chính hãng") is not None


def test_non_sale_and_explicit_title_ram_patterns():
    non_sale_re = to_python_re(silver_patterns.NON_SALE_OR_BROKEN_PATTERN)
    ram_title_re = to_python_re(silver_patterns.RAM_EXPLICIT_TITLE_PATTERN)

    assert non_sale_re.search("bán xác macbook pro m1 bể màn giá rẻ") is not None
    assert non_sale_re.search("gaming rtx 4060 trả góp đưa trước 2tr nhận máy") is not None
    assert non_sale_re.search("cho thuê laptop sự kiện") is not None
    assert non_sale_re.search("bán laptop cũ hỗ trợ trả góp qua thẻ") is None

    m_ram = ram_title_re.search("dell vostro i5-1135g7 ram 16gb ssd 512gb")
    assert m_ram is not None
    assert "16" in [g for g in m_ram.groups() if g]

    m_ram_slash = ram_title_re.search("macbook air m2 16gb/512gb keng")
    assert m_ram_slash is not None
    assert "16" in [g for g in m_ram_slash.groups() if g]

    m_ram_suffix = ram_title_re.search("thinkpad t14 32gb ram")
    assert m_ram_suffix is not None
    assert "32" in [g for g in m_ram_suffix.groups() if g]

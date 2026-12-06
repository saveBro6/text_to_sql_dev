"""Unit tests for deterministic Maximal Profile Composer."""

from __future__ import annotations

from zaic_2026_datamate.profiling.maximal_composer import (
    JoinRef,
    TableContext,
    build_join_index,
    build_table_context,
    compose_maximal_profile,
)


def test_empty_column_composition() -> None:
    """Verify 100% NULL / empty columns emit explicit empty status and optional unparsed counts."""
    col_stats = {
        "null_count": 50,
        "distinct_count": 0,
        "is_unique": False,
        "data_format": "EMPTY",
        "top_10_samples": {},
        "min_val": None,
        "max_val": None,
        "cleaned_from": None,
        "unparsed_count": 0,
    }
    table_ctx = TableContext(
        table_name="Users",
        row_count=50,
        is_view=False,
        is_unified_view=False,
        source_tables=(),
    )
    result = compose_maximal_profile(
        minimal_profile='Cột "ghichu" trong bảng Users là cột trống.',
        table_name="Users",
        col_name="ghichu",
        col_stats=col_stats,
        table_ctx=table_ctx,
    )

    assert "cột rỗng 100%, không sử dụng" in result
    assert "không NULL" not in result
    assert "từ " not in result
    assert "tập giá trị đầy đủ:" not in result

    col_stats_unparsed = {**col_stats, "unparsed_count": 5}
    result_unparsed = compose_maximal_profile(
        minimal_profile='Cột "ghichu" trống.',
        table_name="Users",
        col_name="ghichu",
        col_stats=col_stats_unparsed,
        table_ctx=table_ctx,
    )
    assert "5 giá trị lỗi định dạng đã chuyển NULL" in result_unparsed


def test_constant_column_displays_single_value() -> None:
    """Verify single-value constant column reports its actual constant value."""
    col_stats = {
        "null_count": 0,
        "distinct_count": 1,
        "is_unique": False,
        "data_format": "STRING",
        "top_10_samples": {"Hoàn thành": 100},
        "min_val": "Hoàn thành",
        "max_val": "Hoàn thành",
    }
    table_ctx = TableContext(
        table_name="Orders",
        row_count=100,
        is_view=False,
        is_unified_view=False,
        source_tables=(),
    )
    result = compose_maximal_profile(
        minimal_profile="Trạng thái mặc định.",
        table_name="Orders",
        col_name="trang_thai",
        col_stats=col_stats,
        table_ctx=table_ctx,
    )

    assert "cột hằng số ('Hoàn thành'), không dùng để lọc/nhóm" in result
    assert "từ " not in result

    result_no_sample = compose_maximal_profile(
        minimal_profile="Trạng thái mặc định.",
        table_name="Orders",
        col_name="trang_thai",
        col_stats={**col_stats, "top_10_samples": {}},
        table_ctx=table_ctx,
    )
    assert "cột hằng số (chỉ 1 giá trị duy nhất), không dùng để lọc/nhóm" in result_no_sample


def test_cleaned_formats_provenance_and_ranges() -> None:
    """Verify cleaned Phase 1 data_formats include provenance, range bounds, and unparsed counts."""
    table_ctx = TableContext(
        table_name="Sales",
        row_count=1000,
        is_view=False,
        is_unified_view=False,
        source_tables=(),
    )

    # 1. INTEGER cleaned from CURRENCY
    price_res = compose_maximal_profile(
        minimal_profile="Đơn giá bán.",
        table_name="Sales",
        col_name="gia_ban",
        col_stats={
            "null_count": 0,
            "distinct_count": 50,
            "is_unique": False,
            "data_format": "INTEGER",
            "cleaned_from": "CURRENCY",
            "unparsed_count": 0,
            "min_val": "4000",
            "max_val": "1200000",
            "top_10_samples": {"10000": 200, "20000": 150},
        },
        table_ctx=table_ctx,
    )
    assert "Định dạng INTEGER" in price_res
    assert "đã chuẩn hóa từ" not in price_res
    assert "từ 4000 đến 1200000" in price_res
    assert " | " not in price_res

    # 2. REAL column gets range bounds
    real_res = compose_maximal_profile(
        minimal_profile="Tỷ lệ chiết khấu.",
        table_name="Sales",
        col_name="chiet_khau",
        col_stats={
            "null_count": 0,
            "distinct_count": 20,
            "is_unique": False,
            "data_format": "REAL",
            "min_val": "0.0",
            "max_val": "15.5",
            "top_10_samples": {"0.0": 500, "5.0": 200},
        },
        table_ctx=table_ctx,
    )
    assert "Định dạng REAL" in real_res
    assert "từ 0.0 đến 15.5" in real_res

    # 3. ISO_DATE cleaned from DATE_MIXED with unparsed_count (no provenance text)
    date_res = compose_maximal_profile(
        minimal_profile="Ngày bán hàng.",
        table_name="Sales",
        col_name="ngay_ban",
        col_stats={
            "null_count": 10,
            "distinct_count": 300,
            "is_unique": False,
            "data_format": "ISO_DATE",
            "cleaned_from": "DATE_MIXED",
            "unparsed_count": 2,
            "min_val": "2025-01-01",
            "max_val": "2026-08-24",
            "top_10_samples": {"2026-01-01": 12},
        },
        table_ctx=table_ctx,
    )
    assert "Định dạng ISO_DATE (YYYY-MM-DD)" in date_res
    assert "đã chuẩn hóa từ" not in date_res
    assert "có NULL (1.0%, gồm 2 lỗi định dạng)" in date_res
    assert "10/1,000" not in date_res
    assert "từ 2025-01-01 đến 2026-08-24" in date_res

    # 4. FREE_TEXT and JSON_STRING do not emit range bounds
    free_res = compose_maximal_profile(
        minimal_profile="Mô tả chi tiết.",
        table_name="Sales",
        col_name="mo_ta",
        col_stats={
            "null_count": 0,
            "distinct_count": 100,
            "is_unique": False,
            "data_format": "FREE_TEXT",
            "max_str_len": 420,
            "min_val": "A",
            "max_val": "Z",
            "top_10_samples": {"A": 2},
        },
        table_ctx=table_ctx,
    )
    assert "Định dạng FREE_TEXT (tối đa 420 ký tự)" in free_res
    assert "từ A đến Z" not in free_res

    json_res = compose_maximal_profile(
        minimal_profile="Dữ liệu JSON.",
        table_name="Sales",
        col_name="payload",
        col_stats={
            "null_count": 0,
            "distinct_count": 50,
            "is_unique": False,
            "data_format": "JSON_STRING",
            "is_json": True,
            "min_val": '{"a":1}',
            "max_val": '{"z":9}',
            "top_10_samples": {'{"a":1}': 2},
        },
        table_ctx=table_ctx,
    )
    assert "Định dạng JSON_STRING" in json_res
    assert 'từ {"a":1} đến {"z":9}' not in json_res


def test_primary_key_and_unique_with_nulls_semantics() -> None:
    """Verify PK candidate requires null_count==0 and structural key signals (zero KEY_TOKENS)."""
    # 1. Unique FIXED_CODE with 0 NULL -> PK candidate
    pk_res = compose_maximal_profile(
        minimal_profile="Mã hàng hóa.",
        table_name="Products",
        col_name="col_a",
        col_stats={
            "null_count": 0,
            "distinct_count": 250,
            "is_unique": True,
            "data_format": "FIXED_CODE",
            "is_fixed_length": True,
            "min_str_len": 6,
            "top_10_samples": {"SP0001": 1, "SP0002": 1},
            "min_val": "SP0001",
            "max_val": "SP0250",
        },
        table_ctx=TableContext("Products", 250, False, False, ()),
    )
    assert "Định dạng FIXED_CODE (6 ký tự)" in pk_res
    assert "không NULL," in pk_res
    assert "250 dòng" not in pk_res
    assert "250 giá trị duy nhất (khóa chính)" in pk_res
    assert "từ SP0001 đến SP0250" in pk_res

    # 2. Unique among non-NULLs but has NULLs -> NOT a full PK candidate (real biz_103 case)
    nullable_unique_res = compose_maximal_profile(
        minimal_profile="Mã đơn hàng.",
        table_name="DonHang_ChiTiet",
        col_name="Mã đơn hàng",
        col_stats={
            "null_count": 27401,
            "distinct_count": 18133,
            "is_unique": True,
            "data_format": "FIXED_CODE",
            "is_fixed_length": True,
            "min_str_len": 8,
            "top_10_samples": {"DH000001": 1},
            "min_val": "DH000001",
            "max_val": "DH018133",
        },
        table_ctx=TableContext("DonHang_ChiTiet", 45534, False, False, ()),
    )
    assert "(khóa chính)" not in nullable_unique_res
    assert "18,133 giá trị không NULL đều duy nhất" in nullable_unique_res

    # 3. Unique STRING referenced as PK in a join (direction='pk_to_fk') -> PK candidate
    pk_join = [
        JoinRef(
            target_col="Orders.product_name",
            containment=1.0,
            jaccard=0.95,
            resemblance=1.0,
            overlap_count=50,
            is_target_unique=False,
            is_source_unique=True,
            direction="pk_to_fk",
        )
    ]
    joined_pk_res = compose_maximal_profile(
        minimal_profile="Tên sản phẩm.",
        table_name="Products",
        col_name="name",
        col_stats={
            "null_count": 0,
            "distinct_count": 50,
            "is_unique": True,
            "data_format": "STRING",
            "top_10_samples": {"A": 1},
        },
        table_ctx=TableContext("Products", 50, False, False, ()),
        joins=pk_join,
    )
    assert "50 giá trị duy nhất (khóa chính)" in joined_pk_res
    assert 'Join: "Orders"."product_name" (khóa ngoại).' in joined_pk_res
    assert "bao phủ" not in joined_pk_res
    assert "Jaccard" not in joined_pk_res

    # 4. Unique INTEGER cleaned from CURRENCY without PK join -> NOT PK candidate
    unique_currency_res = compose_maximal_profile(
        minimal_profile="Doanh thu ngày.",
        table_name="Daily",
        col_name="revenue",
        col_stats={
            "null_count": 0,
            "distinct_count": 30,
            "is_unique": True,
            "data_format": "INTEGER",
            "cleaned_from": "CURRENCY",
            "top_10_samples": {"100000": 1},
        },
        table_ctx=TableContext("Daily", 30, False, False, ()),
    )
    assert "(khóa chính)" not in unique_currency_res
    assert "30 giá trị duy nhất" in unique_currency_res


def test_repeated_identifier_structural_guidance() -> None:
    """Verify repeated FIXED_CODE or FK column emits COUNT(DISTINCT) without KEY_TOKENS."""
    # Case A: Repeated FIXED_CODE (arbitrary column name without key token)
    fixed_res = compose_maximal_profile(
        minimal_profile="Số phiếu nhập.",
        table_name="Imports",
        col_name="so_phieu",
        col_stats={
            "null_count": 0,
            "distinct_count": 441,
            "is_unique": False,
            "data_format": "FIXED_CODE",
            "is_fixed_length": True,
            "min_str_len": 8,
            "top_10_samples": {"PN000001": 4, "PN000002": 3},
            "min_val": "PN000001",
            "max_val": "PN000441",
        },
        table_ctx=TableContext("Imports", 1373, False, False, ()),
    )
    assert "441 giá trị khác nhau (mã lặp lại, dùng COUNT(DISTINCT ...))" in fixed_res

    # Case B: Variable-length STRING acting as FK to a unique PK target
    fk_join = [
        JoinRef(
            target_col="Customers.cust_ref",
            containment=1.0,
            jaccard=0.80,
            resemblance=1.0,
            overlap_count=120,
            is_target_unique=True,
            is_source_unique=False,
            direction="fk_to_pk",
        )
    ]
    fk_res = compose_maximal_profile(
        minimal_profile="Tham chiếu khách.",
        table_name="Orders",
        col_name="partner_ref",
        col_stats={
            "null_count": 0,
            "distinct_count": 120,
            "is_unique": False,
            "data_format": "STRING",
            "top_10_samples": {"C1": 10, "C100": 8},
        },
        table_ctx=TableContext("Orders", 1000, False, False, ()),
        joins=fk_join,
    )
    assert "mã lặp lại, dùng COUNT(DISTINCT ...)" in fk_res


def test_full_enumeration_and_frequent_values() -> None:
    """Verify distinct <= 10 omits counts/range/dominant flag and > 10 lists top-10 values."""
    enum_res = compose_maximal_profile(
        minimal_profile="Trạng thái đơn hàng.",
        table_name="Orders",
        col_name="trang_thai",
        col_stats={
            "null_count": 0,
            "distinct_count": 3,
            "is_unique": False,
            "data_format": "STRING",
            "top_10_samples": {"Huy": 40, "Xong": 950, "Dang_giao": 10},
        },
        table_ctx=TableContext("Orders", 1000, False, False, ()),
    )
    assert "tập giá trị đầy đủ: 'Huy', 'Xong', 'Dang_giao'" in enum_res
    assert "(40)" not in enum_res
    assert "(950)" not in enum_res
    assert "giá trị áp đảo" not in enum_res

    # Low-cardinality INTEGER with full enum omits redundant min-max range
    weekday_res = compose_maximal_profile(
        minimal_profile="Thứ trong tuần.",
        table_name="calendar",
        col_name="weekday",
        col_stats={
            "null_count": 0,
            "distinct_count": 7,
            "is_unique": False,
            "data_format": "INTEGER",
            "min_val": "1",
            "max_val": "7",
            "top_10_samples": {str(i): 209 for i in range(1, 8)},
        },
        table_ctx=TableContext("calendar", 1461, False, False, ()),
    )
    assert "tập giá trị đầy đủ: '1', '2', '3', '4', '5', '6', '7'" in weekday_res
    assert "từ 1 đến 7" not in weekday_res
    assert "(209)" not in weekday_res

    freq_res = compose_maximal_profile(
        minimal_profile="Đơn vị tính.",
        table_name="ChiTietDon",
        col_name="dvt",
        col_stats={
            "null_count": 0,
            "distinct_count": 50,
            "is_unique": False,
            "data_format": "STRING",
            "top_10_samples": {
                "1": 26296,
                "2": 9451,
                "1 gói": 8527,
                "1 chai": 5612,
                "3": 3451,
                "4": 1200,
                "5": 1100,
                "6": 900,
                "7": 800,
                "8": 700,
                "9": 600,
                "10": 500,
            },
        },
        table_ctx=TableContext("ChiTietDon", 100000, False, False, ()),
    )
    assert (
        "giá trị phổ biến: '1', '2', '1 gói', '1 chai', '3', '4', '5', '6', '7', '8'"
        in freq_res
    )
    assert "'9'" not in freq_res
    assert "'10'" not in freq_res
    assert "26,296" not in freq_res
    assert "(26296)" not in freq_res


def test_unified_view_notice() -> None:
    """Verify unified VIEW metadata is rendered immediately after minimal profile."""
    result = compose_maximal_profile(
        minimal_profile="Chi tiết bán hàng.",
        table_name="BanHang_TongHop",
        col_name="ten_khach",
        col_stats={
            "null_count": 0,
            "distinct_count": 50,
            "is_unique": False,
            "data_format": "STRING",
            "top_10_samples": {"A": 10},
        },
        table_ctx=TableContext(
            table_name="BanHang_TongHop",
            row_count=1000,
            is_view=True,
            is_unified_view=True,
            source_tables=("BanHang_2025", "BanHang_2026"),
        ),
    )
    assert (
        "Thuộc VIEW hợp nhất 2 bảng (BanHang_2025, BanHang_2026); "
        "ưu tiên truy vấn VIEW này." in result
    )


def test_build_join_index_containment_ranking_and_date_cast() -> None:
    """Verify containment join filtering, tie-break ranking, direction, and ISO_DATETIME cast flag."""
    db_profile = {
        "tables": {
            "BanHang": {
                "row_count": 1000,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {
                    "ThoiGian": {
                        "data_format": "ISO_DATETIME",
                        "null_count": 0,
                        "distinct_count": 800,
                        "is_unique": False,
                    },
                    "Ma_NV": {
                        "data_format": "FIXED_CODE",
                        "null_count": 0,
                        "distinct_count": 10,
                        "is_unique": False,
                    },
                },
            },
            "DonNhap": {
                "row_count": 500,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {
                    "Ngay_nhap": {
                        "data_format": "ISO_DATE",
                        "null_count": 0,
                        "distinct_count": 200,
                        "is_unique": False,
                    },
                },
            },
            "calendar": {
                "row_count": 1461,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {
                    "date": {
                        "data_format": "ISO_DATE",
                        "null_count": 0,
                        "distinct_count": 1461,
                        "is_unique": True,
                    },
                },
            },
            "NhanVien": {
                "row_count": 10,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {
                    "Ma_NV": {
                        "data_format": "FIXED_CODE",
                        "null_count": 0,
                        "distinct_count": 10,
                        "is_unique": True,
                    },
                },
            },
            "LichSuCa": {
                "row_count": 500,
                "is_view": False,
                "is_unified_view": False,
                "source_tables": [],
                "columns": {
                    "Ma_NV": {
                        "data_format": "FIXED_CODE",
                        "null_count": 0,
                        "distinct_count": 10,
                        "is_unique": False,
                    },
                },
            },
        },
        "undocumented_joins": [
            # Spurious business-to-business date join -> must be dropped
            {
                "col1": "BanHang.ThoiGian",
                "col2": "DonNhap.Ngay_nhap",
                "containment": 1.0,
                "jaccard": 0.6,
                "resemblance": 1.0,
                "overlap_count": 200,
                "is_col1_unique": False,
                "is_col2_unique": False,
            },
            # Real ISO_DATETIME -> calendar.date join -> kept with requires_date_cast=True
            {
                "col1": "BanHang.ThoiGian",
                "col2": "calendar.date",
                "containment": 1.0,
                "jaccard": 0.31,
                "resemblance": 1.0,
                "overlap_count": 450,
                "is_col1_unique": False,
                "is_col2_unique": True,
            },
            # Non-unique peer join on Ma_NV (same containment 1.0, higher Jaccard 1.0)
            {
                "col1": "BanHang.Ma_NV",
                "col2": "LichSuCa.Ma_NV",
                "containment": 1.0,
                "jaccard": 1.0,
                "resemblance": 1.0,
                "overlap_count": 10,
                "is_col1_unique": False,
                "is_col2_unique": False,
            },
            # True unique PK join on Ma_NV -> must rank BEFORE non-unique LichSuCa.Ma_NV
            {
                "col1": "BanHang.Ma_NV",
                "col2": "NhanVien.Ma_NV",
                "containment": 1.0,
                "jaccard": 0.90,
                "resemblance": 1.0,
                "overlap_count": 10,
                "is_col1_unique": False,
                "is_col2_unique": True,
            },
        ],
    }

    join_index = build_join_index(db_profile)

    bh_date_joins = join_index["BanHang.ThoiGian"]
    assert len(bh_date_joins) == 1
    assert bh_date_joins[0].target_col == "calendar.date"
    assert bh_date_joins[0].direction == "fk_to_pk"
    assert bh_date_joins[0].requires_date_cast is True

    nv_joins = join_index["BanHang.Ma_NV"]
    assert [j.target_col for j in nv_joins] == ["NhanVien.Ma_NV", "LichSuCa.Ma_NV"]
    assert nv_joins[0].is_target_unique is True
    assert nv_joins[0].direction == "fk_to_pk"
    assert nv_joins[1].direction == "peer"

    ctx_map = build_table_context(db_profile)
    composed_dt = compose_maximal_profile(
        minimal_profile="Thời điểm giao dịch.",
        table_name="BanHang",
        col_name="ThoiGian",
        col_stats=db_profile["tables"]["BanHang"]["columns"]["ThoiGian"],
        table_ctx=ctx_map["BanHang"],
        joins=bh_date_joins,
    )
    assert (
        'Join: "calendar"."date" (khóa chính, so khớp ngày YYYY-MM-DD).'
        in composed_dt
    )
    assert "bao phủ" not in composed_dt
    assert "Jaccard" not in composed_dt
    assert "mã lặp lại" not in composed_dt
    assert "COUNT(DISTINCT" not in composed_dt


def test_determinism() -> None:
    """Verify compose_maximal_profile is deterministic across repeated calls."""
    col_stats = {
        "null_count": 5,
        "distinct_count": 20,
        "is_unique": False,
        "data_format": "INTEGER",
        "cleaned_from": "CURRENCY",
        "min_val": "10000",
        "max_val": "500000",
        "top_10_samples": {"10000": 30, "20000": 25, "50000": 15},
    }
    table_ctx = TableContext("Sales", 100, False, False, ())
    joins = [
        JoinRef(
            target_col="Prices.cost",
            containment=0.92,
            jaccard=0.80,
            resemblance=0.92,
            overlap_count=18,
            is_target_unique=False,
            is_source_unique=False,
            direction="peer",
        )
    ]

    res1 = compose_maximal_profile("Đơn giá.", "Sales", "price", col_stats, table_ctx, joins)
    res2 = compose_maximal_profile("Đơn giá.", "Sales", "price", col_stats, table_ctx, joins)
    assert res1 == res2

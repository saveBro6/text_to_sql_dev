"""Tests for the tabular ingestion module."""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest

from zaic_2026_datamate.constants import DEFAULT_BASE_OUTPUT_DIR
from zaic_2026_datamate.ingestion.cli import main as ingest_cli_main
from zaic_2026_datamate.ingestion.extractors import extract_csv, extract_sqlite
from zaic_2026_datamate.ingestion.header_detector import detect_header_row
from zaic_2026_datamate.ingestion.service import ingest_business, ingest_split
from zaic_2026_datamate.ingestion.sql_utils import quote_ident
from zaic_2026_datamate.ingestion.sqlite_sink import write_tables_to_sqlite
from zaic_2026_datamate.ingestion.view_builder import (
    generate_unified_views,
    token_common_prefix,
)


def test_default_base_output_dir_is_static_path() -> None:
    """Verify DEFAULT_BASE_OUTPUT_DIR is a direct global Path constant."""
    assert DEFAULT_BASE_OUTPUT_DIR == Path("/tmp/zaic_db")


def test_quote_ident_escapes_double_quotes() -> None:
    """Verify SQLite identifier quoting escapes embedded double quotes."""
    assert quote_ident("normal_col") == '"normal_col"'
    assert quote_ident('col "A"') == '"col ""A"""'


def test_token_common_prefix() -> None:
    """Verify delimiter-based token common prefix extraction without pattern regex."""
    assert (
        token_common_prefix(["So_chi_tiet_ban_hang_1", "So_chi_tiet_ban_hang_2"])
        == "So_chi_tiet_ban_hang"
    )
    assert token_common_prefix(["BanHang_2025", "BanHang_2026"]) == "BanHang"
    assert (
        token_common_prefix(["DonHang_ChiTiet_01", "DonHang_ChiTiet_02"])
        == "DonHang_ChiTiet"
    )
    assert token_common_prefix(["SingleTable"]) == "SingleTable"
    assert token_common_prefix([]) == ""


def test_generate_unified_views() -> None:
    """Verify VIEW SQL generation for tables sharing identical columns."""
    df1 = pl.DataFrame({"Mã đơn": [1, 2], "Ngày": ["2025-01-01", "2025-01-02"]})
    df2 = pl.DataFrame({"Mã đơn": [3], "Ngày": ["2025-02-01"]})
    df_other = pl.DataFrame({"Khác": [10]})

    tables = {
        "BanHang_1": df1,
        "BanHang_2": df2,
        "DanhMuc": df_other,
    }

    views = generate_unified_views(tables)
    assert len(views) == 1
    view_name, view_sql = views[0]
    assert view_name == "BanHang"
    assert 'CREATE VIEW IF NOT EXISTS "BanHang" AS' in view_sql
    assert "UNION ALL" in view_sql
    assert '"BanHang_1"' in view_sql
    assert '"BanHang_2"' in view_sql


def test_generate_unified_views_skips_placeholder_only_schemas() -> None:
    """Verify unrelated tables with only col_1/col_2 fallback names are not unioned."""
    df1 = pl.DataFrame({"col_1": [1], "col_2": ["a"]})
    df2 = pl.DataFrame({"col_1": [2], "col_2": ["b"]})

    views = generate_unified_views({"Sheet_1": df1, "Sheet_2": df2})
    assert views == []


def test_extract_csv_utf8_bom_utf8_lossy_and_late_mixed_types(tmp_path: Path) -> None:
    """Verify CSV extraction handles UTF-8 BOM, utf8-lossy fallback, and late mixed values."""
    bom_csv = tmp_path / "bom_mixed.csv"
    lines = ["Mã,Số tiền"] + [f"HD{i},{i * 1000}" for i in range(200)] + ['HD999,"27,333"']
    bom_csv.write_bytes(("\n".join(lines) + "\n").encode("utf-8-sig"))

    tables = extract_csv(bom_csv)
    df = tables["bom_mixed"]
    assert df.columns == ["Mã", "Số tiền"]
    assert df.height == 201

    lossy_csv = tmp_path / "lossy.csv"
    lossy_csv.write_bytes(b"col_a,col_b\n1,caf\xe9\n2,ok\n")
    lossy_tables = extract_csv(lossy_csv)
    lossy_df = lossy_tables["lossy"]
    assert lossy_df.columns == ["col_a", "col_b"]
    assert lossy_df.height == 2


def test_detect_header_row_beats_numeric_data_row() -> None:
    """Verify a sparse text header row beats a denser numeric/date data row below it."""
    sample_df = pl.DataFrame(
        {
            "c0": ["Báo cáo bán hàng", None, "Mã đơn", "HD001", "HD002"],
            "c1": [None, None, "Ngày", "01/04/2025", "02/04/2025"],
            "c2": [None, None, "Số lượng", 10, 20],
            "c3": [None, None, "Đơn giá", 50000, 60000],
            "c4": [None, None, None, 500000, 1200000],
        },
        strict=False,
    )
    mock_sheet = MagicMock()
    mock_sheet.to_polars.return_value = sample_df
    mock_reader = MagicMock()
    mock_reader.load_sheet.return_value = mock_sheet

    assert detect_header_row(mock_reader, "Sheet1") == 2


def test_sqlite_sink_dates_booleans_and_quoted_identifiers(tmp_path: Path) -> None:
    """Verify Date, Datetime, Boolean, and embedded double-quote identifiers write cleanly."""
    df1 = pl.DataFrame(
        {
            'Mã "SP"': ["SP01", "SP02"],
            "Ngày": [dt.date(2025, 4, 1), dt.date(2025, 4, 2)],
            "Thời gian": [
                dt.datetime(2025, 4, 1, 9, 30, 0),
                dt.datetime(2025, 4, 2, 10, 15, 0),
            ],
            "Hoạt động": [True, False],
        }
    )
    df2 = pl.DataFrame(
        {
            'Mã "SP"': ["SP03"],
            "Ngày": [dt.date(2025, 4, 3)],
            "Thời gian": [dt.datetime(2025, 4, 3, 11, 0, 0)],
            "Hoạt động": [True],
        }
    )

    db_path = tmp_path / "quoted_types.db"
    write_tables_to_sqlite({'Sales "2025"': df1, 'Sales "2026"': df2}, db_path, create_views=True)

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT "Mã ""SP""", "Ngày", "Hoạt động" FROM "Sales ""2025""";')
        rows = cur.fetchall()
        assert rows == [("SP01", "2025-04-01", 1), ("SP02", "2025-04-02", 0)]

        cur.execute("SELECT name FROM sqlite_master WHERE type='view';")
        views = [r[0] for r in cur.fetchall()]
        assert "Sales" in views
        cur.execute('SELECT COUNT(*) FROM "Sales";')
        assert cur.fetchone()[0] == 3
    finally:
        conn.close()


def test_extract_sqlite_excludes_source_views(tmp_path: Path) -> None:
    """Verify extract_sqlite only extracts base tables and skips views."""
    src_db = tmp_path / "src.sqlite"
    conn = sqlite3.connect(src_db)
    try:
        conn.execute('CREATE TABLE "orders" (id INTEGER, amount REAL);')
        conn.execute('INSERT INTO "orders" VALUES (1, 100.0), (2, 200.0);')
        conn.execute('CREATE VIEW "orders_view" AS SELECT * FROM "orders";')
        conn.commit()
    finally:
        conn.close()

    extracted = extract_sqlite(src_db)
    assert list(extracted.keys()) == ["orders"]
    assert extracted["orders"].height == 2


def test_ingest_train_business_biz_101(tmp_path: Path) -> None:
    """Verify end-to-end ingestion on a representative train business (biz_101 - CSV)."""
    biz_dir = Path("dataset/train/data/biz_101")
    if not biz_dir.exists():
        pytest.skip("biz_101 does not exist in dataset/train/data")

    out_db = ingest_business(biz_dir, output_dir=tmp_path, create_views=True)
    assert out_db.exists()

    conn = sqlite3.connect(out_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [r[0] for r in cur.fetchall()]
        assert "ban_hang" in tables

        cur.execute('PRAGMA table_info("ban_hang");')
        cols = [r[1] for r in cur.fetchall()]
        assert "Giá bán" in cols
        assert not any("unnamed" in c.lower() for c in cols)
    finally:
        conn.close()


def test_ingest_train_business_biz_130_excel_header_and_views(tmp_path: Path) -> None:
    """Verify Excel header detection (avoiding UNNAMED) and VIEW generation for biz_130."""
    biz_dir = Path("dataset/train/data/biz_130")
    if not biz_dir.exists():
        pytest.skip("biz_130 does not exist in dataset/train/data")

    out_db = ingest_business(biz_dir, output_dir=tmp_path, create_views=True)
    assert out_db.exists()

    conn = sqlite3.connect(out_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [r[0] for r in cur.fetchall()]
        assert "So_chi_tiet_ban_hang_1" in tables
        assert "So_chi_tiet_ban_hang_2" in tables

        for tbl in ["So_chi_tiet_ban_hang_1", "So_chi_tiet_ban_hang_2"]:
            cur.execute(f'PRAGMA table_info("{tbl}");')
            cols = [r[1] for r in cur.fetchall()]
            assert "Mã đơn hàng" in cols
            assert "Ngày" in cols
            assert not any("unnamed" in c.lower() for c in cols)

        cur.execute("SELECT name FROM sqlite_master WHERE type='view';")
        views = [r[0] for r in cur.fetchall()]
        assert "So_chi_tiet_ban_hang" in views

        cur.execute('SELECT COUNT(*) FROM "So_chi_tiet_ban_hang";')
        assert cur.fetchone()[0] > 0
    finally:
        conn.close()


def test_ingest_train_business_biz_123_sqlite(tmp_path: Path) -> None:
    """Verify ingestion of existing SQLite database (biz_123 pos.sqlite)."""
    biz_dir = Path("dataset/train/data/biz_123")
    if not biz_dir.exists():
        pytest.skip("biz_123 does not exist in dataset/train/data")

    out_db = ingest_business(biz_dir, output_dir=tmp_path, create_views=True)
    assert out_db.exists()

    conn = sqlite3.connect(out_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [r[0] for r in cur.fetchall()]
        assert "don_hang" in tables
        assert "chi_tiet_don" in tables
        assert "san_pham" in tables

        cur.execute('SELECT COUNT(*) FROM "don_hang";')
        assert cur.fetchone()[0] > 0
    finally:
        conn.close()


def test_calendar_auto_discovery(tmp_path: Path) -> None:
    """Verify auto-discovery of calendar.csv without explicit calendar_path."""
    biz_dir = Path("dataset/train/data/biz_101")
    if not biz_dir.exists():
        pytest.skip("biz_101 does not exist in dataset/train/data")

    out_db = ingest_business(biz_dir, output_dir=tmp_path, create_views=True)
    assert out_db.exists()

    conn = sqlite3.connect(out_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [r[0] for r in cur.fetchall()]
        assert "calendar" in tables

        cur.execute('SELECT COUNT(*) FROM "calendar";')
        assert cur.fetchone()[0] > 0
    finally:
        conn.close()


def _create_synthetic_split(tmp_path: Path) -> Path:
    """Create a minimal synthetic dataset split with two businesses."""
    base_dir = tmp_path / "dataset"
    for biz_name in ("shop_001", "shop_002"):
        biz_dir = base_dir / "train" / "data" / biz_name
        biz_dir.mkdir(parents=True)
        (biz_dir / "orders.csv").write_text(
            "id,amount\n1,100\n2,200\n",
            encoding="utf-8",
        )
    return base_dir


def test_ingest_split_filters_by_biz_id(tmp_path: Path) -> None:
    """Verify ingest_split supports exact and numeric-suffix biz_id filtering."""
    base_dir = _create_synthetic_split(tmp_path)
    out_dir = tmp_path / "out_exact"

    res_exact = ingest_split(
        "train", base_dir=base_dir, output_dir=out_dir, biz_id="shop_001"
    )
    assert list(res_exact.keys()) == ["shop_001"]
    assert (out_dir / "shop_001.db").is_file()
    assert not (out_dir / "shop_002.db").exists()

    out_num = tmp_path / "out_num"
    res_num = ingest_split("train", base_dir=base_dir, output_dir=out_num, biz_id="2")
    assert list(res_num.keys()) == ["shop_002"]
    assert (out_num / "shop_002.db").is_file()

    with pytest.raises(FileNotFoundError, match="999"):
        ingest_split("train", base_dir=base_dir, output_dir=out_num, biz_id="999")


def test_ingest_cli_biz_id_options_and_minimal_flags(tmp_path: Path) -> None:
    """Verify zaic-ingest CLI supports --split, --biz-id/--biz_id, --output-dir and rejects removed flags."""
    base_dir = _create_synthetic_split(tmp_path)
    split_path = base_dir / "train"
    out_dir = tmp_path / "cli_out"

    # --split direct path + --biz-id numeric suffix
    ingest_cli_main(
        [
            "--split",
            str(split_path),
            "--output-dir",
            str(out_dir),
            "--biz-id",
            "1",
        ]
    )
    assert (out_dir / "shop_001.db").is_file()
    assert not (out_dir / "shop_002.db").exists()

    # --split + --biz_id alias
    out_dir_2 = tmp_path / "cli_out_2"
    ingest_cli_main(
        [
            "--split",
            str(split_path),
            "--output-dir",
            str(out_dir_2),
            "--biz_id",
            "shop_002",
        ]
    )
    assert (out_dir_2 / "shop_002.db").is_file()
    assert not (out_dir_2 / "shop_001.db").exists()

    # Removed redundant flags must be rejected by argparse
    for removed_flag in ("--business", "--base-dir", "--no-views"):
        with pytest.raises(SystemExit) as exc:
            ingest_cli_main([removed_flag])
        assert exc.value.code == 2

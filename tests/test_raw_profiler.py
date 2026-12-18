"""Unit and integration tests for in-place DB cleaning and raw database profiling."""

from __future__ import annotations

import shutil
import sqlite3
import unicodedata
from pathlib import Path

import polars as pl
import pytest

from zaic_2026_datamate.ingestion.sqlite_sink import write_tables_to_sqlite
from zaic_2026_datamate.profiling import (
    DatabaseCleaner,
    RawDatabaseProfiler,
    classify_order_status_category,
    clean_database,
    profile_calendar_csv,
    resolve_canonical_status_labels,
)


def _make_db(tmp_path: Path, name: str, tables: dict[str, pl.DataFrame], create_views: bool = True) -> Path:
    """Create a test SQLite database using the project's sqlite_sink."""
    db_path = tmp_path / f"{name}.db"
    return write_tables_to_sqlite(tables, db_path, create_views=create_views)


def test_clean_dates_multi_format_and_mixed(tmp_path: Path) -> None:
    """Verify cleaning of 12+ Vietnamese/English/Excel date formats, MDY auto-detect, and invalid dates."""
    df = pl.DataFrame(
        {
            "ngay_mix": [
                "25/09/2025",
                "2025-9-1",
                "15-03-2025",
                "5 thg 4 2025",
                "ngày 20 tháng 5 năm 2025",
                "Thứ Hai, 12/06/2025",
                "18-Jul-2025",
                "August 9, 2025",
                "Mon, 10 Nov 2025",
                "45900",  # Excel serial -> 2025-08-31
                "25/09/25",
                "01/10/2025",
                "02/10/2025",
                "03/10/2025",
                "04/10/2025",
                "05/10/2025",
                "06/10/2025",
                "07/10/2025",
                "08/10/2025",
                "09/10/2025",
                "32/13/2025",  # 1 invalid date out of 21 -> 20/21 = 95.2% >= 95%
            ],
            "ngay_mdy": [
                "09/25/2025",
                "03/15/2025",
                "12/31/2025",
            ]
            + ["01/20/2025"] * 18,
            "thoi_diem": [
                "25/09/2025 09:30",
                "2025-09-26 14:15:05",
                "2025-09-27T08:05:00.123",
            ]
            + ["2025-09-28 00:00:00"] * 18,
        }
    )
    db_path = _make_db(tmp_path, "dates", {"orders": df})

    report = clean_database(db_path)
    assert report["tables_rebuilt"] == 1
    assert report["tables"]["orders"]["columns"]["ngay_mix"]["cleaned_from"] == "DATE_MIXED"
    assert report["tables"]["orders"]["columns"]["ngay_mix"]["target_format"] == "ISO_DATE"
    assert report["tables"]["orders"]["columns"]["ngay_mix"]["unparsed_count"] == 1
    assert report["tables"]["orders"]["columns"]["thoi_diem"]["target_format"] == "ISO_DATETIME"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT "ngay_mix", "ngay_mdy", "thoi_diem" FROM "orders";')
        rows = cur.fetchall()
        assert rows[0][0] == "2025-09-25"
        assert rows[1][0] == "2025-09-01"
        assert rows[2][0] == "2025-03-15"
        assert rows[3][0] == "2025-04-05"
        assert rows[4][0] == "2025-05-20"
        assert rows[5][0] == "2025-06-12"
        assert rows[6][0] == "2025-07-18"
        assert rows[7][0] == "2025-08-09"
        assert rows[8][0] == "2025-11-10"
        assert rows[9][0] == "2025-08-31"
        assert rows[10][0] == "2025-09-25"
        assert rows[-1][0] is None  # invalid 32/13/2025 nulled cleanly

        assert rows[0][1] == "2025-09-25"
        assert rows[1][1] == "2025-03-15"
        assert rows[2][1] == "2025-12-31"

        assert rows[0][2] == "2025-09-25 09:30:00"
        assert rows[1][2] == "2025-09-26 14:15:05"
        assert rows[2][2] == "2025-09-27 08:05:00"
    finally:
        conn.close()

    # Idempotency: 2nd run does zero rebuilds
    second_report = clean_database(db_path)
    assert second_report["tables_rebuilt"] == 0
    assert second_report["columns_cleaned"] == 0


def test_excel_serial_safety_guards(tmp_path: Path) -> None:
    """Verify 5-digit VND prices are never turned into dates, while true Excel serial date cols are."""
    df = pl.DataFrame(
        {
            "gia_ban": [45000, 50000, 40000, 42500, 48000],
            "ma_don": [45101, 45102, 45103, 45104, 45105],
            "ngay_giao_dich": [45748, 45749, 45750, 45751, 45752],
        }
    )
    db_path = _make_db(tmp_path, "excel_serial", {"sales": df})

    report = clean_database(db_path)
    cols = report["tables"]["sales"]["columns"]
    assert cols["gia_ban"]["modified"] is False
    assert cols["gia_ban"]["new_sqlite_type"] == "INTEGER"
    assert cols["ma_don"]["modified"] is False
    assert cols["ma_don"]["new_sqlite_type"] == "INTEGER"
    assert cols["ngay_giao_dich"]["cleaned_from"] == "EXCEL_SERIAL"
    assert cols["ngay_giao_dich"]["new_sqlite_type"] == "TEXT"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT "ngay_giao_dich", "gia_ban" FROM "sales" LIMIT 1;')
        assert cur.fetchone() == ("2025-04-01", 45000)
    finally:
        conn.close()


def test_clean_currencies_disambiguation_and_row_wise_scaling(tmp_path: Path) -> None:
    """Verify EU_VN vs US decimal disambiguation and mixed row-wise k/tr/ty/accounting parsing."""
    df = pl.DataFrame(
        {
            "vnd_int": ["25.000đ", "1.250.000đ", "(100.000đ)", "-đ", "50.000 vnd"],
            "us_dec": ["1,250.50", "25,000.00", "99.75", "10,000", "0.50"],
            "eu_dec": ["1.250,50", "25.000,00", "99,75", "10.000", "0,50"],
            "mixed_scale": ["500k", "1.5tr", "2,5 tỷ", "(100k)", "-"],
        }
    )
    db_path = _make_db(tmp_path, "currencies", {"ledger": df})

    report = clean_database(db_path)
    cols = report["tables"]["ledger"]["columns"]
    assert cols["vnd_int"]["new_sqlite_type"] == "INTEGER"
    assert cols["us_dec"]["new_sqlite_type"] == "REAL"
    assert cols["eu_dec"]["new_sqlite_type"] == "REAL"
    assert cols["mixed_scale"]["new_sqlite_type"] == "INTEGER"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('PRAGMA table_info("ledger");')
        affinities = {r[1]: r[2] for r in cur.fetchall()}
        assert affinities == {
            "vnd_int": "INTEGER",
            "us_dec": "REAL",
            "eu_dec": "REAL",
            "mixed_scale": "INTEGER",
        }

        cur.execute('SELECT "vnd_int", "us_dec", "eu_dec", "mixed_scale" FROM "ledger";')
        rows = cur.fetchall()
        assert [r[0] for r in rows] == [25000, 1250000, -100000, 0, 50000]
        assert [r[1] for r in rows] == [1250.5, 25000.0, 99.75, 10000.0, 0.5]
        assert [r[2] for r in rows] == [1250.5, 25000.0, 99.75, 10000.0, 0.5]
        assert [r[3] for r in rows] == [500_000, 1_500_000, 2_500_000_000, -100_000, 0]
    finally:
        conn.close()

    assert clean_database(db_path)["tables_rebuilt"] == 0


def test_value_based_safety_guards_and_text_normalization(tmp_path: Path) -> None:
    """Verify leading-zero, >15-digit, fixed-len >=8 codes, percents, JSON, low-ratio text, and NFC."""
    nfd_coffee = unicodedata.normalize("NFD", "  Cà phê sữa  ")
    df = pl.DataFrame(
        {
            "phone": ["0912345678", "0987654321", "0901234567"],
            "zero_code": ["00123", "00124", "00125"],
            "ean13": ["8934588012112", "8934588012113", "8934588012114"],
            "long_card": ["1234567890123456", "9876543210987654", "5555666677778888"],
            "short_id_text": ["1001", "1002", "1003"],
            "discount_pct": ["10%", "12.5%", "-5%"],
            "meta_json": ['{"a": 1}', '{"a": 2}', '{"a": 3}'],
            "dirty_mixed_text": ["100", "200", "không xác định"],
            "product_name": [nfd_coffee, "   ", "Trà đào  "],
        }
    )
    db_path = _make_db(tmp_path, "guards", {"items": df})

    report = clean_database(db_path)
    cols = report["tables"]["items"]["columns"]

    assert cols["phone"]["new_sqlite_type"] == "TEXT"
    assert cols["zero_code"]["new_sqlite_type"] == "TEXT"
    assert cols["ean13"]["new_sqlite_type"] == "TEXT"
    assert cols["long_card"]["new_sqlite_type"] == "TEXT"
    assert cols["short_id_text"]["new_sqlite_type"] == "INTEGER"
    assert cols["discount_pct"]["new_sqlite_type"] == "TEXT"
    assert cols["meta_json"]["new_sqlite_type"] == "TEXT"
    assert cols["dirty_mixed_text"]["new_sqlite_type"] == "TEXT"
    assert cols["product_name"]["cleaned_from"] == "TEXT_NORMALIZED"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            'SELECT "phone", "zero_code", "ean13", "short_id_text", '
            '"discount_pct", "dirty_mixed_text", "product_name" FROM "items";'
        )
        rows = cur.fetchall()
        assert [r[0] for r in rows] == ["0912345678", "0987654321", "0901234567"]
        assert [r[1] for r in rows] == ["00123", "00124", "00125"]
        assert [r[2] for r in rows] == ["8934588012112", "8934588012113", "8934588012114"]
        assert [r[3] for r in rows] == [1001, 1002, 1003]
        assert [r[4] for r in rows] == ["10%", "12.5%", "-5%"]
        assert [r[5] for r in rows] == ["100", "200", "không xác định"]
        assert rows[0][6] == unicodedata.normalize("NFC", "Cà phê sữa")
        assert rows[1][6] is None
        assert rows[2][6] == "Trà đào"
    finally:
        conn.close()


def test_unified_views_preserved_after_cleaning_and_profiling(tmp_path: Path) -> None:
    """Verify atomic rebuild preserves unified VIEWs and RawDatabaseProfiler inherits provenance."""
    df_jan = pl.DataFrame({"ma_don": ["DH01", "DH02"], "ngay": ["01/01/2025", "02/01/2025"], "tien": ["10.000đ", "20.000đ"]})
    df_feb = pl.DataFrame({"ma_don": ["DH03", "DH04"], "ngay": ["01/02/2025", "02/02/2025"], "tien": ["30.000đ", "40.000đ"]})
    db_path = _make_db(tmp_path, "views", {"ban_hang_1": df_jan, "ban_hang_2": df_feb}, create_views=True)

    profiler = RawDatabaseProfiler(db_path, clean_db=True)
    profile = profiler.profile_database()

    assert "ban_hang" in profile["tables"]
    assert "ban_hang_1" not in profile["tables"]
    assert "ban_hang_2" not in profile["tables"]

    view_prof = profile["tables"]["ban_hang"]
    assert view_prof["is_unified_view"] is True
    assert view_prof["row_count"] == 4
    assert view_prof["columns"]["tien"]["data_format"] == "INTEGER"
    assert view_prof["columns"]["tien"]["min_val"] == "10000"
    assert view_prof["columns"]["tien"]["max_val"] == "40000"
    assert view_prof["columns"]["tien"]["cleaned_from"] == "CURRENCY"
    assert "llm_hint" not in view_prof["columns"]["tien"]

    assert view_prof["columns"]["ngay"]["data_format"] == "ISO_DATE"
    assert view_prof["columns"]["ngay"]["min_val"] == "2025-01-01"
    assert view_prof["columns"]["ngay"]["max_val"] == "2025-02-02"


def test_asymmetric_containment_joins_and_noise_filtering(tmp_path: Path) -> None:
    """Verify asymmetric FK->PK containment joins, datetime-to-calendar join, and noise suppression."""
    # 200 customers in dimension table, only 10 active in orders -> Jaccard = 0.05, Containment = 1.0
    customers = pl.DataFrame(
        {
            "cust_code": [f"KH{i:04d}" for i in range(1, 201)],
            "cust_int_id": list(range(1, 201)),
            "status": ["ACTIVE" if i % 2 == 0 else "INACTIVE" for i in range(1, 201)],
        }
    )
    orders = pl.DataFrame(
        {
            "order_id": [f"HD{i:04d}" for i in range(1, 31)],
            "buyer_code": [f"KH{(i % 10) + 1:04d}" for i in range(30)],
            "buyer_int_id": [(i % 10) + 1 for i in range(30)],
            "order_ts": [f"2025-04-{(i % 10) + 1:02d} 09:30:00" for i in range(30)],
            "status": ["ACTIVE" if i % 2 == 0 else "INACTIVE" for i in range(30)],
            "total_amount": [10000, 20000, 30000] * 10,
        }
    )
    purchases = pl.DataFrame(
        {
            "po_id": [f"PO{i:04d}" for i in range(1, 11)],
            "po_date": [f"2025-04-{i:02d}" for i in range(1, 11)],
            "unit_price": [10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000],
        }
    )
    calendar = pl.DataFrame(
        {
            "date": [f"2025-04-{i:02d}" for i in range(1, 31)],
            "day": list(range(1, 31)),
            "month": [4] * 30,
        }
    )
    db_path = _make_db(
        tmp_path,
        "joins",
        {
            "customers": customers,
            "orders": orders,
            "purchases": purchases,
            "calendar": calendar,
        },
        create_views=False,
    )

    profile = RawDatabaseProfiler(db_path, clean_db=True).profile_database()
    join_pairs = {(j["col1"], j["col2"]): j for j in profile["undocumented_joins"]}

    # Asymmetric FK -> PK joins detected despite low Jaccard (0.05)
    assert ("orders.buyer_code", "customers.cust_code") in join_pairs
    j_code = join_pairs[("orders.buyer_code", "customers.cust_code")]
    assert j_code["containment"] == 1.0
    assert j_code["jaccard"] == 0.05
    assert j_code["is_col1_unique"] is False
    assert j_code["is_col2_unique"] is True

    assert ("orders.buyer_int_id", "customers.cust_int_id") in join_pairs
    # Datetime and date columns join cleanly to calendar.date
    assert ("orders.order_ts", "calendar.date") in join_pairs
    assert ("purchases.po_date", "calendar.date") in join_pairs

    # Noise suppressed:
    # 1. No business-to-business date join (orders.order_ts <-> purchases.po_date)
    assert ("orders.order_ts", "purchases.po_date") not in join_pairs
    assert ("purchases.po_date", "orders.order_ts") not in join_pairs
    # 2. No boolean/2-value status join
    assert ("orders.status", "customers.status") not in join_pairs
    assert ("customers.status", "orders.status") not in join_pairs
    # 3. No monetary multiple integer join (orders.total_amount <-> purchases.unit_price)
    assert ("orders.total_amount", "purchases.unit_price") not in join_pairs
    # 4. No spurious join to calendar.day (integer attribute)
    assert all(
        "calendar.day" not in (j["col1"], j["col2"])
        for j in profile["undocumented_joins"]
    )


def test_minhash_fallback_and_deterministic_samples(tmp_path: Path) -> None:
    """Verify MinHash fallback join discovery and deterministic sample_values ordering."""
    dim = pl.DataFrame({"sku": [f"SP{i:04d}" for i in range(50)]})
    fact = pl.DataFrame({"sku": [f"SP{i:04d}" for i in range(45)] * 2})
    db_path = _make_db(tmp_path, "minhash_fb", {"dim": dim, "fact": fact}, create_views=False)

    p1 = RawDatabaseProfiler(db_path, clean_db=True, exact_join_max_distinct=10).profile_database()
    p2 = RawDatabaseProfiler(db_path, clean_db=False, exact_join_max_distinct=10).profile_database()

    assert p1["tables"]["fact"]["columns"]["sku"]["sample_values"] == (
        p2["tables"]["fact"]["columns"]["sku"]["sample_values"]
    )
    pairs = {(j["col1"], j["col2"]) for j in p1["undocumented_joins"]}
    assert ("fact.sku", "dim.sku") in pairs


def test_profile_calendar_csv(tmp_path: Path) -> None:
    """Verify standalone calendar.csv profiling using Polars lazy scan."""
    cal_csv = tmp_path / "calendar.csv"
    cal_csv.write_text(
        "date,lunar_day,is_tet\n2025-01-28,29,1\n2025-01-29,1,1\n2025-01-30,2,1\n",
        encoding="utf-8",
    )
    prof = profile_calendar_csv(cal_csv)
    assert "calendar" in prof["tables"]
    assert prof["tables"]["calendar"]["row_count"] == 3
    assert prof["tables"]["calendar"]["columns"]["date"]["data_format"] == "ISO_DATE"
    assert "llm_hint" not in prof["tables"]["calendar"]["columns"]["date"]


@pytest.mark.parametrize("db_filename", ["biz_101.db", "biz_130.db"])
def test_integration_real_ingested_db_copy(tmp_path: Path, db_filename: str) -> None:
    """Smoke-test in-place cleaning and profiling on copies of real ingested DBs in tmp/."""
    src_db = Path("tmp") / db_filename
    if not src_db.is_file():
        pytest.skip(f"{src_db} not found")

    work_db = tmp_path / db_filename
    shutil.copy2(src_db, work_db)

    # Record original row counts of all tables and views
    conn = sqlite3.connect(work_db)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%';"
        )
        orig_entities = cur.fetchall()
        orig_counts = {}
        for name, _ in orig_entities:
            cur.execute(f'SELECT COUNT(*) FROM "{name}";')
            orig_counts[name] = cur.fetchone()[0]
    finally:
        conn.close()

    # Run clean + profile
    profile = RawDatabaseProfiler(work_db, clean_db=True).profile_database()
    assert profile["cleaning_report"] is not None
    assert len(profile["tables"]) > 0
    for tbl in profile["tables"].values():
        for col in tbl["columns"].values():
            assert "llm_hint" not in col

    clean_report = profile["cleaning_report"]
    # Verify all tables and views remain queryable with exact post-subtotal row counts
    conn = sqlite3.connect(work_db)
    try:
        cur = conn.cursor()
        for name, entity_type in orig_entities:
            cur.execute(f'SELECT COUNT(*) FROM "{name}";')
            new_count = cur.fetchone()[0]
            if entity_type == "table":
                removed = clean_report["tables"][name]["subtotal_rows_removed"]
                assert new_count == orig_counts[name] - removed
            elif clean_report["subtotal_rows_removed"] == 0:
                assert new_count == orig_counts[name]
            else:
                assert new_count <= orig_counts[name]
    finally:
        conn.close()

    # Verify strict idempotency on second cleaning pass
    second_clean = DatabaseCleaner(work_db).clean()
    assert second_clean["tables_rebuilt"] == 0
    assert second_clean["columns_cleaned"] == 0


def test_regression_dash_placeholder_text_not_corrupted(tmp_path: Path) -> None:
    """Verify dash-heavy text notes stay TEXT while dash-heavy currency columns still clean."""
    df = pl.DataFrame(
        {
            "notes": ["-"] * 98 + ["VIP", "Late"],
            "acct_fee": ["-"] * 95 + ["25.000đ"] * 5,
        }
    )
    db_path = _make_db(tmp_path, "dash_reg", {"t": df}, create_views=False)

    report = clean_database(db_path)
    cols = report["tables"]["t"]["columns"]
    assert cols["notes"]["new_sqlite_type"] == "TEXT"
    assert cols["acct_fee"]["new_sqlite_type"] == "INTEGER"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT "notes", "acct_fee" FROM "t" ORDER BY rowid DESC LIMIT 2;')
        assert cur.fetchall() == [("Late", 25000), ("VIP", 25000)]
    finally:
        conn.close()


def test_regression_ungrouped_vnd_currencies_parsed(tmp_path: Path) -> None:
    """Verify ungrouped 4+ digit VND currencies parse cleanly without silent nulling."""
    df_ungrouped = pl.DataFrame(
        {"ungrouped": ["50000đ", "100000đ", "25000 vnd", "(10000đ)", "5000đ"]}
    )
    df_mixed = pl.DataFrame({"mixed_group": ["50.000đ"] * 95 + ["25000đ"] * 5})
    db_path = _make_db(
        tmp_path,
        "ungrouped_vnd",
        {"t_ungrouped": df_ungrouped, "t_mixed": df_mixed},
        create_views=False,
    )

    report = clean_database(db_path)
    col_u = report["tables"]["t_ungrouped"]["columns"]["ungrouped"]
    col_m = report["tables"]["t_mixed"]["columns"]["mixed_group"]
    assert col_u["new_sqlite_type"] == "INTEGER"
    assert col_u["unparsed_count"] == 0
    assert col_m["new_sqlite_type"] == "INTEGER"
    assert col_m["unparsed_count"] == 0

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT "ungrouped" FROM "t_ungrouped";')
        assert [r[0] for r in cur.fetchall()] == [50000, 100000, 25000, -10000, 5000]
        cur.execute('SELECT COUNT(*) FROM "t_mixed" WHERE "mixed_group" = 25000;')
        assert cur.fetchone()[0] == 5
    finally:
        conn.close()


def test_regression_dotted_phone_and_dirty_barcode_protected(tmp_path: Path) -> None:
    """Verify dotted leading-zero phones and fixed-length codes with dirty rows remain TEXT."""
    df = pl.DataFrame(
        {
            "phone": ["0912345678"] * 99 + ["091.234.567"],
            "barcode": ["8934588012112"] * 99 + ["unknown"],
        }
    )
    db_path = _make_db(tmp_path, "id_guards_reg", {"t": df}, create_views=False)

    report = clean_database(db_path)
    cols = report["tables"]["t"]["columns"]
    assert cols["phone"]["new_sqlite_type"] == "TEXT"
    assert cols["barcode"]["new_sqlite_type"] == "TEXT"
    assert report["tables_rebuilt"] == 0


def test_regression_all_null_typed_columns_preserve_affinity_on_rebuild(tmp_path: Path) -> None:
    """Verify all-null INTEGER and REAL columns retain their SQLite affinity when table rebuilds."""
    db_path = tmp_path / "null_affinity.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('CREATE TABLE "t" (empty_int INTEGER, empty_real REAL, price TEXT);')
        conn.execute('INSERT INTO "t" VALUES (NULL, NULL, \'25.000đ\'), (NULL, NULL, \'50.000đ\');')
        conn.commit()
    finally:
        conn.close()

    report = clean_database(db_path)
    assert report["tables_rebuilt"] == 1
    assert report["tables"]["t"]["columns"]["empty_int"]["new_sqlite_type"] == "INTEGER"
    assert report["tables"]["t"]["columns"]["empty_real"]["new_sqlite_type"] == "REAL"
    assert report["tables"]["t"]["columns"]["price"]["new_sqlite_type"] == "INTEGER"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('PRAGMA table_info("t");')
        affinities = {r[1]: r[2] for r in cur.fetchall()}
        assert affinities == {"empty_int": "INTEGER", "empty_real": "REAL", "price": "INTEGER"}
    finally:
        conn.close()


def test_regression_excel_serial_handles_non_finite_floats(tmp_path: Path) -> None:
    """Verify native float Excel serial date columns with inf do not crash on Int64 cast."""
    vals = [float(45748 + i) for i in range(24)] + [float("inf")]
    df = pl.DataFrame({"ngay_giao_dich": vals})
    db_path = _make_db(tmp_path, "excel_inf", {"t": df}, create_views=False)

    report = clean_database(db_path)
    col = report["tables"]["t"]["columns"]["ngay_giao_dich"]
    assert col["cleaned_from"] == "EXCEL_SERIAL"
    assert col["target_format"] == "ISO_DATE"
    assert col["parsed_count"] == 24
    assert col["unparsed_count"] == 1


def test_clean_infix_scaled_vietnamese_currencies(tmp_path: Path) -> None:
    """Verify Vietnamese infix currency shorthand (1tr025, 1tr5, 2tỷ5, 1k5, (1tr270))."""
    df = pl.DataFrame(
        {
            "amount": [
                "1tr025",
                "1tr5",
                "409tr663",
                "2tỷ5",
                "1k5",
                "(1tr270)",
                "2tr900đ",
                "500k",
            ]
        }
    )
    db_path = _make_db(tmp_path, "infix_curr", {"t": df}, create_views=False)

    report = clean_database(db_path)
    col = report["tables"]["t"]["columns"]["amount"]
    assert col["new_sqlite_type"] == "INTEGER"
    assert col["unparsed_count"] == 0

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT "amount" FROM "t";')
        assert [r[0] for r in cur.fetchall()] == [
            1_025_000,
            1_500_000,
            409_663_000,
            2_500_000_000,
            1_500,
            -1_270_000,
            2_900_000,
            500_000,
        ]
    finally:
        conn.close()


def test_clean_drops_spreadsheet_subtotal_rows_and_preserves_views(
    tmp_path: Path,
) -> None:
    """Verify subtotal rows (in text or coerced date cols) are dropped atomically and idempotently."""
    n_regular = 20
    sales_1 = pl.DataFrame(
        {
            "order_id": [f"ORD{i:04d}" for i in range(1, n_regular + 1)] + [None],
            "date": [f"2026-04-{(i % 28) + 1:02d}" for i in range(n_regular)] + [None],
            "item_name": ["Tổng hợp rau củ"]
            + [f"Sản phẩm {i}" for i in range(2, n_regular + 1)]
            + ["Tổng tháng 4/2026"],
            "status": ["Đã hoàn thành"] * n_regular + [None],
            "qty": [1] * n_regular + [None],
            "amount": [10_000] * n_regular + [200_000],
        }
    )
    sales_2 = pl.DataFrame(
        {
            "order_id": [f"ORD{i:04d}" for i in range(101, 101 + n_regular)] + [None],
            "date": [f"{(i % 28) + 1:02d}/05/2026" for i in range(n_regular)]
            + ["Tổng cộng"],
            "item_name": [f"Sản phẩm {i}" for i in range(1, n_regular + 1)] + [None],
            "status": ["Đã hoàn thành"] * n_regular + [None],
            "qty": [2] * n_regular + [None],
            "amount": ["20.000đ"] * n_regular + ["400.000đ"],
        }
    )
    db_path = _make_db(
        tmp_path,
        "subtotal_cleanup",
        {"sales_1": sales_1, "sales_2": sales_2},
        create_views=True,
    )

    report = clean_database(db_path)
    assert report["subtotal_rows_removed"] == 2
    assert report["tables"]["sales_1"]["subtotal_rows_removed"] == 1
    assert report["tables"]["sales_1"]["row_count"] == n_regular
    assert report["tables"]["sales_2"]["subtotal_rows_removed"] == 1
    assert report["tables"]["sales_2"]["row_count"] == n_regular

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        # Unified view still exists and reflects cleaned base tables without double-counting
        cur.execute('SELECT COUNT(*), SUM("amount") FROM "sales";')
        total_rows, total_amount = cur.fetchone()
        assert total_rows == 2 * n_regular
        assert total_amount == (n_regular * 10_000) + (n_regular * 20_000)

        # Real product starting with "Tổng hợp..." must be preserved
        cur.execute(
            'SELECT COUNT(*) FROM "sales" WHERE "item_name" = \'Tổng hợp rau củ\';'
        )
        assert cur.fetchone()[0] == 1
    finally:
        conn.close()

    # Second pass must be a strict no-op (idempotent)
    second_report = clean_database(db_path)
    assert second_report["tables_rebuilt"] == 0
    assert second_report["subtotal_rows_removed"] == 0


def test_clean_preserves_summary_only_kpi_and_cap_exceeded_tables(
    tmp_path: Path,
) -> None:
    """Verify summary-only KPI tables and high-ratio matches are never wiped by subtotal removal."""
    kpi_df = pl.DataFrame(
        {
            "period": [f"Tổng tháng {m}/2026" for m in range(1, 7)],
            "orders": [100, 120, 130, 140, 150, 160],
            "revenue": [1_000_000, 1_200_000, 1_300_000, 1_400_000, 1_500_000, 1_600_000],
            "note": [None, None, None, None, None, None],
        }
    )
    # 8 out of 50 rows (16% > 15% safety cap) match structural+lexical pattern with staggered NULLs
    # so all 10 columns stay >= 90% non-null (in core_cols) and the 15% cap branch itself aborts removal
    n_regular = 42
    n_sub = 8
    cap_cols: dict[str, list[object]] = {}
    for c_idx in range(5):
        t_vals: list[object] = [f"Item_{c_idx}"] * n_regular
        n_vals: list[object] = [100] * n_regular
        for r in range(n_sub):
            keep_label = (r * 2) % 5
            keep_other = (r * 2 + 1) % 5
            if c_idx == keep_label:
                t_vals.append("Tổng tháng 1/2026")
                n_vals.append(999)
            elif c_idx == keep_other:
                t_vals.append("Meta")
                n_vals.append(100)
            else:
                t_vals.append(None)
                n_vals.append(None)
        cap_cols[f"t{c_idx}"] = t_vals
        cap_cols[f"n{c_idx}"] = n_vals
    cap_df = pl.DataFrame(cap_cols)
    db_path = _make_db(
        tmp_path,
        "subtotal_guards",
        {"kpi": kpi_df, "capped": cap_df},
        create_views=False,
    )

    report = clean_database(db_path)
    assert report["subtotal_rows_removed"] == 0
    assert report["tables"]["kpi"]["row_count"] == 6
    assert report["tables"]["capped"]["row_count"] == n_regular + n_sub


def test_clean_yearless_mixed_dates_and_fraction_guard(tmp_path: Path) -> None:
    """Verify d/m yearless dates parse via sheet year without corrupting fraction columns."""
    df = pl.DataFrame(
        {
            "ngay_lap": ["01/10/2025", "2/10", "3 thg 10 2025", "45934", "5-10"],
            "ty_le": ["1/2", "3/4", "5/10", "2/5", "7/8"],
        }
    )
    db_path = _make_db(
        tmp_path,
        "yearless_dates",
        {"SoBanHang_Thang_10_2025": df},
        create_views=False,
    )

    report = clean_database(db_path)
    tbl_rep = report["tables"]["SoBanHang_Thang_10_2025"]
    assert tbl_rep["columns"]["ngay_lap"]["target_format"] == "ISO_DATE"
    assert tbl_rep["columns"]["ty_le"]["target_format"] == "TEXT"

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            'SELECT "ngay_lap", "ty_le" FROM "SoBanHang_Thang_10_2025"'
        ).fetchall()
    finally:
        conn.close()

    assert [r[0] for r in rows] == [
        "2025-10-01",
        "2025-10-02",
        "2025-10-03",
        "2025-10-04",
        "2025-10-05",
    ]
    assert [r[1] for r in rows] == ["1/2", "3/4", "5/10", "2/5", "7/8"]
    assert clean_database(db_path)["tables_rebuilt"] == 0


def test_clean_forward_fill_grouped_order_rows_and_guards(tmp_path: Path) -> None:
    """Verify lockstep grouped headers forward-fill per order without leaking or duplicating totals."""
    df = pl.DataFrame(
        {
            "order_id": ["ORD1", None, "ORD2", None, "ORD3"],
            "order_date": ["2025-07-01", None, "2025-07-02", None, "2025-07-03"],
            "status": ["Done", None, "Done", None, "Done"],
            "customer": ["Lan", None, None, None, "Minh"],
            "shipping_fee": [30000, None, 25000, None, 20000],
            "product": ["Item A", "Item B", "Item C", "Item D", "Item E"],
            "amount": [100000, 50000, 80000, 40000, 60000],
        }
    )
    db_path = _make_db(
        tmp_path,
        "grouped_orders",
        {"order_lines": df},
        create_views=False,
    )

    report = clean_database(db_path)
    assert report["forward_filled_cells"] == 7

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            'SELECT "order_id", "order_date", "status", "customer", "shipping_fee" '
            'FROM "order_lines"'
        ).fetchall()
    finally:
        conn.close()

    assert rows == [
        ("ORD1", "2025-07-01", "Done", "Lan", 30000),
        ("ORD1", "2025-07-01", "Done", "Lan", None),
        ("ORD2", "2025-07-02", "Done", None, 25000),
        ("ORD2", "2025-07-02", "Done", None, None),
        ("ORD3", "2025-07-03", "Done", "Minh", 20000),
    ]
    second = clean_database(db_path)
    assert second["tables_rebuilt"] == 0
    assert second["forward_filled_cells"] == 0


def test_clean_drops_blank_and_unlabeled_subtotal_rows(tmp_path: Path) -> None:
    """Verify completely blank rows and unlabeled numeric-only subtotal rows are dropped."""
    df = pl.DataFrame(
        {
            "order_id": [f"ORD{i}" for i in range(1, 10)] + [None, None, None],
            "order_date": [f"2025-10-0{i}" for i in range(1, 10)] + [None, None, None],
            "product": [f"SP{i}" for i in range(1, 10)] + [None, None, None],
            "amount": [100000] * 9 + [900000, None, None],
        }
    )
    db_path = _make_db(
        tmp_path,
        "unlabeled_subtotal",
        {"sales_oct": df},
        create_views=False,
    )

    report = clean_database(db_path)
    assert report["subtotal_rows_removed"] == 1
    assert report["blank_rows_removed"] == 2
    assert report["tables"]["sales_oct"]["row_count"] == 9

    second = clean_database(db_path)
    assert second["tables_rebuilt"] == 0
    assert second["subtotal_rows_removed"] == 0
    assert second["blank_rows_removed"] == 0


def test_clean_collapses_internal_whitespace_and_canonicalizes_case_variants(
    tmp_path: Path,
) -> None:
    """Verify internal whitespace collapse, frequency-based case canonicalization, and first-appearance tie-breaking."""
    df = pl.DataFrame(
        {
            "row_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "ten_hang": [
                "SALONPAS CAO DÁN HỘP 24 GÓI",
                "Salonpas  cao dán hộp 24 gói",
                "Salonpas cao dán hộp 24 gói",
                "Salonpas Cao Dán Hộp 24 Gói",
                "Salonpas\tcao  dán\nhộp 24 gói",
                None,
                "mã hàng",
                "má hàng",
            ],
            "nhom_tie": [
                "Nhóm B",
                "NHÓM B",
                None,
                "NHÓM B",
                "Nhóm B",
                "nhóm b",
                "Khác",
                "KHÁC",
            ],
            "payload_json": [
                '{"name": "A  B"}',
                '{"name": "a  b"}',
                '{"name": "A  B"}',
                '{"name": "A  B"}',
                '{"name": "A  B"}',
                '{"name": "A  B"}',
                '{"name": "C  D"}',
                '{"name": "c  d"}',
            ],
        }
    )
    db_path = _make_db(
        tmp_path,
        "text_canonicalization",
        {"items": df},
        create_views=False,
    )

    report = clean_database(db_path)
    cols = report["tables"]["items"]["columns"]
    assert cols["ten_hang"]["modified"] is True
    assert cols["nhom_tie"]["modified"] is True
    assert cols["payload_json"]["modified"] is False

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            'SELECT "ten_hang", "nhom_tie", "payload_json" FROM "items"'
        ).fetchall()
    finally:
        conn.close()

    # ten_hang: after collapsing whitespace, "Salonpas cao dán hộp 24 gói" has freq 3 vs 1, 1
    assert [r[0] for r in rows] == [
        "Salonpas cao dán hộp 24 gói",
        "Salonpas cao dán hộp 24 gói",
        "Salonpas cao dán hộp 24 gói",
        "Salonpas cao dán hộp 24 gói",
        "Salonpas cao dán hộp 24 gói",
        None,
        "mã hàng",
        "má hàng",
    ]
    # nhom_tie: "Nhóm B" (freq 2, first idx 0) beats "NHÓM B" (freq 2, first idx 1);
    # "Khác" (freq 1, first idx 6) beats "KHÁC" (freq 1, first idx 7)
    assert [r[1] for r in rows] == [
        "Nhóm B",
        "Nhóm B",
        None,
        "Nhóm B",
        "Nhóm B",
        "Nhóm B",
        "Khác",
        "Khác",
    ]
    # payload_json: protected by JSON guard (whitespace and casing untouched)
    assert [r[2] for r in rows] == [
        '{"name": "A  B"}',
        '{"name": "a  b"}',
        '{"name": "A  B"}',
        '{"name": "A  B"}',
        '{"name": "A  B"}',
        '{"name": "A  B"}',
        '{"name": "C  D"}',
        '{"name": "c  d"}',
    ]

    # Second pass must be strictly idempotent
    second = clean_database(db_path)
    assert second["tables_rebuilt"] == 0
    assert second["columns_cleaned"] == 0


def test_clean_normalizes_order_status_variants_and_idempotency(
    tmp_path: Path,
) -> None:
    """Verify Vietnamese/English/unaccented order status variants map to 4 rulebook labels idempotently."""
    raw_statuses = [
        "Đã hoàn thành",
        "Thành công",
        "đã lấy",
        "xong",
        "ok",
        "Đã giao",
        "completed",
        "hoan thanh.",
        "Đã hủy",
        "Đã huỷ",
        "hủy đơn",
        "khách hủy",
        "Không giao được",
        "cancel",
        "cancelled",
        "da huy",
        "Trả hàng",
        "Đã hoàn hàng",
        "Đổi trả",
        "hàng trả về",
        "trả lại",
        "returned",
        "Đang giao",
        "Đang giao dịch",
        "Đang xử lý",
        "Đang vận chuyển",
        "đang gửi",
        "Chờ giao",
        "shipping",
        "N/A",
        None,
    ]
    expected = (
        ["hoàn thành"] * 8
        + ["huỷ"] * 8
        + ["trả hàng"] * 6
        + ["đang giao"] * 7
        + [None, None]
    )
    df = pl.DataFrame(
        {
            "order_id": [f"ORD{i:03d}" for i in range(len(raw_statuses))],
            "KetQua": raw_statuses,
        }
    )
    db_path = _make_db(
        tmp_path,
        "status_variants",
        {"ban_hang": df},
        create_views=False,
    )

    report = clean_database(db_path)
    col_rep = report["tables"]["ban_hang"]["columns"]["KetQua"]
    assert col_rep["modified"] is True
    assert col_rep["cleaned_from"] == "ORDER_STATUS"
    assert col_rep["parsed_count"] == 29
    assert col_rep["unparsed_count"] == 0

    conn = sqlite3.connect(db_path)
    try:
        actual = [
            row[0]
            for row in conn.execute('SELECT "KetQua" FROM "ban_hang"').fetchall()
        ]
    finally:
        conn.close()

    assert actual == expected

    # Second pass must be strictly idempotent
    second = clean_database(db_path)
    assert second["tables_rebuilt"] == 0
    assert second["columns_cleaned"] == 0
    assert second["tables"]["ban_hang"]["columns"]["KetQua"]["cleaned_from"] is None


def test_clean_order_status_consistent_across_unified_view_partitions(
    tmp_path: Path,
) -> None:
    """Verify a single-value partition table still normalizes consistently with sibling VIEW partitions."""
    df_jan = pl.DataFrame(
        {
            "ma_don": ["D1", "D2", "D3", "D4"],
            "trang_thai": ["xong", "hủy", "trả hàng", "Đang xử lý"],
            "tien": [100000, 50000, 20000, 30000],
        }
    )
    df_feb = pl.DataFrame(
        {
            "ma_don": ["D5", "D6", "D7"],
            "trang_thai": ["xong", "xong", "xong"],
            "tien": [120000, 80000, 90000],
        }
    )
    db_path = _make_db(
        tmp_path,
        "partitioned_status",
        {"DonHang_T01_2025": df_jan, "DonHang_T02_2025": df_feb},
        create_views=True,
    )

    profiler = RawDatabaseProfiler(db_path=db_path, clean_db=True)
    profile = profiler.profile_database()

    assert "DonHang" in profile["tables"]
    view_col = profile["tables"]["DonHang"]["columns"]["trang_thai"]
    assert view_col["cleaned_from"] == "ORDER_STATUS"
    assert set(view_col["top_10_samples"].keys()) == {
        "hoàn thành",
        "huỷ",
        "trả hàng",
        "đang giao",
    }

    conn = sqlite3.connect(db_path)
    try:
        feb_vals = [
            row[0]
            for row in conn.execute(
                'SELECT "trang_thai" FROM "DonHang_T02_2025"'
            ).fetchall()
        ]
    finally:
        conn.close()
    assert feb_vals == ["hoàn thành", "hoàn thành", "hoàn thành"]

    # Second pass must be idempotent
    second = clean_database(db_path)
    assert second["tables_rebuilt"] == 0


def test_clean_order_status_with_subtotals_and_grouped_forward_fill(
    tmp_path: Path,
) -> None:
    """Verify status normalization composes cleanly with subtotal removal and grouped forward-fill."""
    df = pl.DataFrame(
        {
            "order_id": [
                "ORD1",
                None,
                "ORD2",
                None,
                "ORD3",
                None,
                "ORD4",
                None,
                "ORD5",
                None,
                None,
            ],
            "order_date": [
                "01/07/2025",
                None,
                "02/07/2025",
                None,
                "03/07/2025",
                None,
                "04/07/2025",
                None,
                "05/07/2025",
                None,
                None,
            ],
            "status": [
                "đã lấy",
                None,
                "Không giao được",
                None,
                "Đổi trả",
                None,
                "Đang giao dịch",
                None,
                "Thành công",
                None,
                None,
            ],
            "item": [
                "SP1",
                "SP2",
                "SP3",
                "SP4",
                "SP5",
                "SP6",
                "SP7",
                "SP8",
                "SP9",
                "SP10",
                "TỔNG CỘNG",
            ],
            "unit": ["cái"] * 10 + [None],
            "qty": [1, 2, 1, 1, 2, 1, 1, 3, 2, 1, None],
            "sku": [f"SKU{i:02d}" for i in range(1, 11)] + [None],
            "amount": [100000, 50000, 80000, 20000, 60000, 40000, 30000, 90000, 70000, 10000, 550000],
        }
    )
    db_path = _make_db(
        tmp_path,
        "status_ffill_subtotal",
        {"orders": df},
        create_views=False,
    )

    report = clean_database(db_path)
    assert report["subtotal_rows_removed"] == 1
    assert report["tables"]["orders"]["columns"]["status"]["cleaned_from"] == "ORDER_STATUS"

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            'SELECT "order_id", "status", "item" FROM "orders"'
        ).fetchall()
    finally:
        conn.close()

    assert rows == [
        ("ORD1", "hoàn thành", "SP1"),
        ("ORD1", "hoàn thành", "SP2"),
        ("ORD2", "huỷ", "SP3"),
        ("ORD2", "huỷ", "SP4"),
        ("ORD3", "trả hàng", "SP5"),
        ("ORD3", "trả hàng", "SP6"),
        ("ORD4", "đang giao", "SP7"),
        ("ORD4", "đang giao", "SP8"),
        ("ORD5", "hoàn thành", "SP9"),
        ("ORD5", "hoàn thành", "SP10"),
    ]
    assert clean_database(db_path)["tables_rebuilt"] == 0


def test_clean_order_status_protects_non_order_status_columns(
    tmp_path: Path,
) -> None:
    """Verify non-order status columns (customer, import receipt, stock ledger, payment) are never mutated."""
    df_customers = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "trang_thai": [
                "Đang hoạt động",
                "Đang hoạt động",
                "Ngừng hoạt động",
                "Đang hoạt động",
            ],
        }
    )
    df_imports = pl.DataFrame(
        {
            "ma_phieu": [f"PN{i}" for i in range(1, 21)],
            "trang_thai": ["Đã nhập hàng"] * 19 + ["Đã hủy"],
        }
    )
    df_ledger = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "loai_gd": [
                "out_sale",
                "in_purchase",
                "in_return",
                "out_sale",
                "in_purchase",
                "out_sale",
            ],
            "kieu_chung_tu": [
                "order",
                "purchase",
                "return",
                "order",
                "purchase",
                "order",
            ],
        }
    )
    df_payments = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "pttt": [
                "Tiền mặt",
                "Chuyển khoản",
                "Thu hộ (COD)",
                "Ghi nợ",
                "Trả góp",
            ],
        }
    )
    db_path = _make_db(
        tmp_path,
        "non_order_statuses",
        {
            "khach_hang": df_customers,
            "phieu_nhap": df_imports,
            "the_kho": df_ledger,
            "thanh_toan": df_payments,
        },
        create_views=False,
    )

    report = clean_database(db_path)
    for tbl_rep in report["tables"].values():
        for col_rep in tbl_rep["columns"].values():
            assert col_rep["cleaned_from"] != "ORDER_STATUS"

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute('SELECT DISTINCT "trang_thai" FROM "phieu_nhap"').fetchall() == [
            ("Đã nhập hàng",),
            ("Đã hủy",),
        ]
        assert conn.execute('SELECT DISTINCT "loai_gd" FROM "the_kho"').fetchall() == [
            ("out_sale",),
            ("in_purchase",),
            ("in_return",),
        ]
    finally:
        conn.close()


def test_clean_order_status_preserves_unrecognized_rare_values(
    tmp_path: Path,
) -> None:
    """Verify rare unrecognized status labels are preserved verbatim rather than converted to NULL."""
    statuses = (
        ["Thành công"] * 90
        + ["Đã hủy"] * 5
        + ["Đổi trả"] * 3
        + ["Tạm hoãn", "tạm hoãn"]
    )
    df = pl.DataFrame(
        {
            "order_id": [f"ORD{i:03d}" for i in range(len(statuses))],
            "status": statuses,
        }
    )
    db_path = _make_db(
        tmp_path,
        "rare_unknown_status",
        {"orders": df},
        create_views=False,
    )

    report = clean_database(db_path)
    col_rep = report["tables"]["orders"]["columns"]["status"]
    assert col_rep["cleaned_from"] == "ORDER_STATUS"
    assert col_rep["parsed_count"] == 98
    assert col_rep["unparsed_count"] == 0

    conn = sqlite3.connect(db_path)
    try:
        counts = dict(
            conn.execute(
                'SELECT "status", COUNT(*) FROM "orders" GROUP BY "status"'
            ).fetchall()
        )
    finally:
        conn.close()

    assert counts == {
        "hoàn thành": 90,
        "huỷ": 5,
        "trả hàng": 3,
        "Tạm hoãn": 2,
    }
    assert clean_database(db_path)["tables_rebuilt"] == 0


def test_clean_order_status_respects_rulebook_canonical_spelling(
    tmp_path: Path,
) -> None:
    """Verify resolve_canonical_status_labels adapts output diacritics to the split rulebook."""
    alt_rulebook = tmp_path / "rulebook.md"
    alt_rulebook.write_text(
        "# Rulebook\n"
        "| Trạng thái đơn | mỗi đơn có đúng một trong bốn trạng thái: "
        "**hoàn thành**, **hủy**, **trả hàng**, **đang giao** |\n",
        encoding="utf-8",
    )

    assert classify_order_status_category("Không giao được") == "cancelled"
    assert classify_order_status_category("Đã hoàn hàng") == "returned"
    assert classify_order_status_category("Đang giao dịch") == "shipping"
    assert classify_order_status_category("Đã hoàn thành") == "completed"
    assert classify_order_status_category("Đã nhập hàng") is None
    assert classify_order_status_category("Đang hoạt động") is None

    default_labels = resolve_canonical_status_labels(None)
    assert default_labels["cancelled"] == "huỷ"

    alt_labels = resolve_canonical_status_labels(alt_rulebook)
    assert alt_labels["cancelled"] == "hủy"

    df = pl.DataFrame(
        {
            "order_id": ["D1", "D2", "D3", "D4"],
            "status": ["Thành công", "Đã huỷ", "Đổi trả", "Đang xử lý"],
        }
    )
    db_path = _make_db(
        tmp_path,
        "rulebook_spelling",
        {"orders": df},
        create_views=False,
    )

    profiler = RawDatabaseProfiler(
        db_path=db_path,
        clean_db=True,
        rulebook_path=alt_rulebook,
    )
    profile = profiler.profile_database()
    top_keys = set(profile["tables"]["orders"]["columns"]["status"]["top_10_samples"].keys())
    assert top_keys == {"hoàn thành", "hủy", "trả hàng", "đang giao"}


def test_raw_profiler_extracts_deterministic_diverse_sample_rows(tmp_path: Path) -> None:
    """Verify diverse sample rows capture categorical variants, numeric divergence, and truncation."""
    long_note = "Ghi chú rất dài vượt quá giới hạn ký tự cho phép trên mỗi ô dữ liệu mẫu"
    df = pl.DataFrame(
        {
            "order_id": [f"ORD{i:03d}" for i in range(1, 9)],
            "status": ["Xong", "Xong", "Xong", "Đã hủy", "Đổi trả", "Xong", "Xong", "Xong"],
            "unit": ["lon", "lon", "thùng", "lon", "lốc", "lon", "thùng", "lon"],
            "qty": [1, 2, 1, 1, 1, 3, 1, 1],
            "base_qty": [1, 2, 24, 1, 6, 3, 24, 1],
            "unit_price": [10000, 10000, 240000, 10000, 60000, 10000, 240000, 10000],
            "line_total": [10000, 20000, 240000, 10000, 60000, 30000, 228000, 10000],
            "note": [long_note] * 8,
        }
    )
    db_path = _make_db(
        tmp_path,
        "diverse_samples",
        {"sales": df},
        create_views=False,
    )

    p1 = RawDatabaseProfiler(db_path=db_path, clean_db=False).profile_database()
    p2 = RawDatabaseProfiler(db_path=db_path, clean_db=False).profile_database()

    rows_1 = p1["tables"]["sales"]["sample_rows"]
    rows_2 = p2["tables"]["sales"]["sample_rows"]
    assert rows_1 == rows_2
    assert len(rows_1) == 4
    # Must capture distinct categorical units and numeric divergence (qty != base_qty and discounted line_total)
    units_seen = {r["unit"] for r in rows_1}
    assert len(units_seen) >= 2
    assert any(r["qty"] != r["base_qty"] for r in rows_1)
    assert any(r["line_total"] != r["qty"] * r["unit_price"] for r in rows_1)
    # Long string cells are truncated cleanly
    assert all(isinstance(r["note"], str) and r["note"].endswith("...") for r in rows_1)

    # Empty table produces empty sample_rows cleanly
    empty_df = pl.DataFrame(schema={"id": pl.Int64, "name": pl.String})
    empty_db = _make_db(tmp_path, "empty_samples", {"empty_tbl": empty_df}, create_views=False)
    empty_prof = RawDatabaseProfiler(db_path=empty_db, clean_db=False).profile_database()
    assert empty_prof["tables"]["empty_tbl"]["sample_rows"] == []






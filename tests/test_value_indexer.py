"""Unit and integration tests for HybridValueIndexer and its scoring helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from zaic_2026_datamate.profiling.value_indexer import (
    HybridValueIndexer,
    ValueMatch,
    char_trigram_jaccard,
    char_trigrams,
    extract_numbers,
    hybrid_string_score,
    normalize_compact,
    normalize_text,
    token_prefix_bonus,
)

BIZ_101_DB = Path("/home/hungmtp/ZAIC_2026_DataMate/tmp/biz_101.db")


def test_normalize_text_vietnamese_and_boundaries() -> None:
    assert normalize_text("Thuốc lá Vinataba") == "thuoc la vinataba"
    assert normalize_text("Đường Đỏ Đồng Nai") == "duong do dong nai"
    assert normalize_text("Coca Cola 330ml") == "coca cola 330 ml"
    assert normalize_text("Thép cuộn phi6 Hòa Phát") == "thep cuon phi 6 hoa phat"
    assert normalize_text("NV-001") == "nv 001"
    assert normalize_text("NV001") == "nv 001"
    assert normalize_text("Tôn lạnh Hoa Sen 0.4mm") == "ton lanh hoa sen 0 4 mm"
    assert normalize_text("zalo_oa") == "zalo oa"
    assert normalize_text("   *** ---   ") == ""
    assert normalize_compact("coca cola 330 ml") == "cocacola330ml"
    assert extract_numbers("phi 6 hoa phat 330 ml") == ("6", "330")


def test_char_trigrams_and_jaccard() -> None:
    assert char_trigrams("") == frozenset()
    assert char_trigrams("a") == frozenset({" a "})
    assert char_trigrams("abc") == frozenset({" ab", "abc", "bc "})
    assert char_trigram_jaccard("", "abc") == 0.0
    assert char_trigram_jaccard("abc", "abc") == 1.0
    assert 0.0 < char_trigram_jaccard("vinatba", "vinataba") < 1.0


def test_token_prefix_bonus_variants() -> None:
    assert token_prefix_bonus((), ("a",), "", "a") == 0.0
    # Compact prefix match (len >= 3)
    bonus_compact = token_prefix_bonus(("nhang",), ("nhang", "quang", "tri"), "nhang", "nhangquangtri")
    assert bonus_compact > 4.0
    # Token-by-token prefix match
    bonus_tokens = token_prefix_bonus(("ng", "qu"), ("nhang", "quang", "tri"), "ngqu", "nhangquangtri")
    assert bonus_tokens == 0.0
    bonus_tok_ok = token_prefix_bonus(("nh", "qu"), ("nhang", "quang", "tri"), "nhqu", "nhangquangtri")
    assert bonus_tok_ok == 5.0
    # Initialism match
    bonus_init = token_prefix_bonus(("nqt",), ("nhang", "quang", "tri"), "nqt", "nhangquangtri")
    assert bonus_init == 4.0


def test_hybrid_string_score_exact_typo_and_penalties() -> None:
    assert hybrid_string_score("", "", "abc", "abc") == 0.0
    assert hybrid_string_score("   ", "", "abc", "abc") == 0.0

    q_norm = normalize_text("Coca Cola 330 ml")
    t_norm = normalize_text("Coca Cola 330ml")
    assert hybrid_string_score(q_norm, normalize_compact(q_norm), t_norm, normalize_compact(t_norm)) == 100.0

    # Typo should still score high and remain clamped to <= 99.5
    typo_q = normalize_text("Thuoc la Vinatba")
    typo_t = normalize_text("Thuốc lá Vinataba")
    typo_score = hybrid_string_score(
        typo_q, normalize_compact(typo_q), typo_t, normalize_compact(typo_t)
    )
    assert 80.0 < typo_score <= 99.5

    # Numeric conflict penalty: "phi 6" vs "phi 8" penalized relative to matching number
    phi6_q = normalize_text("thep cuon phi 6 hoa phat")
    phi6_t = normalize_text("Thép cuộn phi 6 Hòa Phát 100kg")
    phi8_t = normalize_text("Thép cuộn phi 8 Hòa Phát")
    score_same_num = hybrid_string_score(
        phi6_q, normalize_compact(phi6_q), phi6_t, normalize_compact(phi6_t)
    )
    score_diff_num = hybrid_string_score(
        phi6_q, normalize_compact(phi6_q), phi8_t, normalize_compact(phi8_t)
    )
    assert score_same_num > score_diff_num

    # Short variant conflict penalty: (L) vs (M)
    size_l = normalize_text("Cà phê muối (L)")
    size_m = normalize_text("Cà phê muối (M)")
    score_variant_diff = hybrid_string_score(
        size_l, normalize_compact(size_l), size_m, normalize_compact(size_m)
    )
    assert score_variant_diff < 92.0


def test_fts5_reserved_keywords_and_special_chars_safe() -> None:
    meta = {
        "docs.title": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": [
                "AND OR NOT NEAR",
                "Coca Cola 330ml",
                "Sữa tắm Lifebuoy 850g",
            ],
        }
    }
    with HybridValueIndexer() as idx:
        assert idx.build_index(meta) == 3

        matches = idx.query_matches('AND OR NOT NEAR * ^ () ""', top_k=5)
        assert matches
        assert matches[0].raw_val == "AND OR NOT NEAR"
        assert matches[0].score == 1.0

        assert idx.query_matches("NOT", top_k=5)[0].raw_val == "AND OR NOT NEAR"
        assert idx.query_matches("* ^ ()", top_k=5) == []


def test_build_index_input_shapes_filtering_and_idempotency() -> None:
    # Shape 1: flat ProcessedColumnMetadata with skip conditions
    flat_meta: dict[str, Any] = {
        "sales.product": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "is_json": False,
            "sample_values": [
                None,
                "   ",
                "A",
                "***",
                "Thuốc lá Vinataba",
                "X" * 300,  # exceeds default max_value_chars=256
                "Coca Cola 330ml",
            ],
        },
        "sales.legacy_col": {
            "sqlite_type": "TEXT",
            "raw_samples": ["Nếp cái hoa vàng"],
        },
        "sales.price": {
            "sqlite_type": "INTEGER",
            "data_format": "INTEGER",
            "sample_values": ["10000", "20000"],
        },
        "sales.ratio": {
            "sqlite_type": "REAL",
            "data_format": "REAL",
            "sample_values": ["0.5", "1.25"],
        },
        "sales.order_date": {
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATE",
            "sample_values": ["2025-01-01"],
        },
        "sales.created_at": {
            "sqlite_type": "TEXT",
            "data_format": "ISO_DATETIME",
            "sample_values": ["2025-01-01 10:00:00"],
        },
        "sales.empty_col": {
            "sqlite_type": "TEXT",
            "data_format": "EMPTY",
            "sample_values": ["should_skip"],
        },
        "sales.payload": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "is_json": True,
            "sample_values": ['{"sku": "ABC"}'],
        },
        "sales.int_no_format": {
            "sqlite_type": "INTEGER",
            "sample_values": ["99999"],
        },
    }

    with HybridValueIndexer(max_sample_values=10, max_value_chars=100) as idx:
        count1 = idx.build_index(flat_meta)
        assert count1 == 3
        assert idx.indexed_count == 3
        assert set(idx.raw_val_to_id.keys()) == {
            "Thuốc lá Vinataba",
            "Coca Cola 330ml",
            "Nếp cái hoa vàng",
        }

        # Shape 2a: wrapped metadata_profile (also verifies idempotent rebuild)
        wrapped_meta = {
            "metadata_profile": {
                "customers.name": {
                    "sqlite_type": "TEXT",
                    "data_format": "TEXT",
                    "sample_values": ["Cao Thu Hạnh", "Vương Hạnh Chi"],
                }
            }
        }
        count2 = idx.build_index(wrapped_meta)
        assert count2 == 2
        assert "Thuốc lá Vinataba" not in idx.raw_val_to_id
        assert idx.conn.execute("SELECT COUNT(*) FROM val_fts").fetchone()[0] == 2
        assert all(m.raw_val != "Thuốc lá Vinataba" for m in idx.query_matches("Thuoc la Vinataba"))
        assert idx.lookup_value("Thuoc la Vinataba") == set()
        assert idx.query_matches("cao thu hanh")[0].raw_val == "Cao Thu Hạnh"

        # Shape 2b: wrapped raw_profile containing DatabaseProfile tables
        wrapped_raw = {
            "raw_profile": {
                "tables": {
                    "products": {
                        "row_count": 2,
                        "columns": {
                            "name": {
                                "sqlite_type": "TEXT",
                                "data_format": "TEXT",
                                "sample_values": ["Mì Hảo Hảo tôm chua cay"],
                            },
                            "qty": {
                                "sqlite_type": "INTEGER",
                                "data_format": "INTEGER",
                                "sample_values": ["12", "24"],
                            },
                        },
                    }
                }
            }
        }
        assert idx.build_index(wrapped_raw) == 1
        assert idx.query_matches("mi hao hao tom chua cay")[0].col_key == "products.name"

        # Shape 3: direct DatabaseProfile with tables
        db_profile = {
            "tables": {
                "inventory": {
                    "columns": {
                        "item": {
                            "sqlite_type": "TEXT",
                            "data_format": "TEXT",
                            "sample_values": ["Val A", "Val B", "Val C"],
                        }
                    }
                }
            },
            "undocumented_joins": [],
            "cleaning_report": None,
        }
        idx_limited = HybridValueIndexer(max_sample_values=2)
        try:
            assert idx_limited.build_index(db_profile) == 2
            assert set(idx_limited.raw_val_to_id.keys()) == {"Val A", "Val B"}
        finally:
            idx_limited.close()


def test_multi_column_dedup_and_lookup_expansion() -> None:
    meta = {
        "danh_muc.ten_hang": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Coca Cola 330ml", "Coca Cola 330ml", "Pepsi 330ml"],
        },
        "ban_hang.ten_hang": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Coca Cola 330ml", "Sting dâu 330ml"],
        },
    }
    with HybridValueIndexer() as idx:
        assert idx.build_index(meta) == 3

        matches = idx.query_matches("coca-cola 330 ml", top_k=3)
        assert matches[0] == ValueMatch(
            col_key="danh_muc.ten_hang",
            col_keys=("danh_muc.ten_hang", "ban_hang.ten_hang"),
            raw_val="Coca Cola 330ml",
            score=1.0,
        )

        # Occupies only 1 slot in Top-K for query_literal_with_scores & query_literal
        with_scores = idx.query_literal_with_scores("coca-cola 330 ml", top_k=3)
        raw_vals = [val for _, val, _ in with_scores]
        assert raw_vals.count("Coca Cola 330ml") == 1
        assert with_scores[0] == ("danh_muc.ten_hang", "Coca Cola 330ml", 1.0)

        pairs = idx.query_literal("coca-cola 330 ml", top_k=3)
        assert pairs[0] == ("danh_muc.ten_hang", "Coca Cola 330ml")

        # lookup_value expands ALL col_keys for matches >= threshold
        cols = idx.lookup_value("coca-cola 330 ml", threshold=0.95)
        assert cols == {"danh_muc.ten_hang", "ban_hang.ten_hang"}

        # High threshold filters out weak fuzzy matches
        assert idx.lookup_value("nonexistent item xyz", threshold=0.80) == set()


def test_stage1_trigram_rescue_and_query_edge_cases() -> None:
    meta = {
        "items.name": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": [
                "Thuốc lá Vinataba",
                "Sữa tắm Lifebuoy 850g",
                "Bột ngọt Ajinomoto 400g",
                "Thép cuộn phi 6 Hòa Phát",
                "Thép cuộn phi 8 Hòa Phát",
            ],
        }
    }
    with HybridValueIndexer() as idx:
        # Empty index before build
        assert idx.query_matches("Thuoc la") == []

        idx.build_index(meta)
        assert idx.query_matches("Thuoc la", top_k=0) == []
        assert idx.query_matches("", top_k=5) == []

        # Single-token typos rescued via Stage 1b char-trigram recall
        assert idx.query_matches("Vinatba", top_k=3)[0].raw_val == "Thuốc lá Vinataba"
        assert idx.query_matches("sua tam lifeboy 850g", top_k=3)[0].raw_val == "Sữa tắm Lifebuoy 850g"
        assert idx.query_matches("thep cuon phi6 hoa phat", top_k=3)[0].raw_val == "Thép cuộn phi 6 Hòa Phát"

        # Custom stage1_limit parameter
        limited = idx.query_matches("Bot ngot Ajinomto 400 g", top_k=2, stage1_limit=10)
        assert limited
        assert limited[0].raw_val == "Bột ngọt Ajinomoto 400g"


def test_merge_existing_and_new_values_without_fts_duplicates() -> None:
    biz_meta = {
        "ban_hang.ten_hang": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Coca Cola 330ml", "Thuốc lá Vinataba"],
        }
    }
    extra_meta = {
        "danh_muc.ten_hang": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Coca Cola 330ml"],
        },
        "calendar.holiday": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Tết Nguyên Đán", "Quốc khánh"],
        },
    }

    with HybridValueIndexer() as biz_idx, HybridValueIndexer() as extra_idx, HybridValueIndexer() as empty_idx:
        assert biz_idx.build_index(biz_meta) == 2
        assert extra_idx.build_index(extra_meta) == 3

        # Self-merge and empty merge are no-ops
        assert biz_idx.merge(biz_idx) == 0
        assert biz_idx.merge(empty_idx) == 0

        added = biz_idx.merge(extra_idx)
        assert added == 2
        assert biz_idx.indexed_count == 4

        # Verify no duplicate FTS5 rows exist
        fts_count = biz_idx.conn.execute("SELECT COUNT(*) FROM val_fts").fetchone()[0]
        assert fts_count == biz_idx.indexed_count == 4

        # Existing value received the merged col_key
        coca_match = biz_idx.query_matches("Coca Cola 330ml", top_k=1)[0]
        assert coca_match.col_keys == ("ban_hang.ten_hang", "danh_muc.ten_hang")
        assert biz_idx.lookup_value("Coca Cola 330ml", threshold=0.95) == {
            "ban_hang.ten_hang",
            "danh_muc.ten_hang",
        }

        # Newly merged calendar values are searchable via exact and fuzzy queries
        tet_matches = biz_idx.query_matches("tet nguyen dan", top_k=2)
        assert tet_matches[0].col_key == "calendar.holiday"
        assert tet_matches[0].raw_val == "Tết Nguyên Đán"
        assert tet_matches[0].score == 1.0

        # Re-merging the same indexer adds 0 new values and does not duplicate col_keys
        assert biz_idx.merge(extra_idx) == 0
        assert biz_idx.query_matches("Coca Cola 330ml", top_k=1)[0].col_keys == (
            "ban_hang.ten_hang",
            "danh_muc.ten_hang",
        )
        assert biz_idx.conn.execute("SELECT COUNT(*) FROM val_fts").fetchone()[0] == 4


def test_save_load_roundtrip_overwrite_and_errors(tmp_path: Path) -> None:
    index_path = tmp_path / "nested" / "value_index.sqlite"
    meta_v1 = {
        "danh_muc.ten_hang": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Thuốc lá Vinataba", "Coca Cola 330ml"],
        },
        "ban_hang.ten_hang": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Coca Cola 330ml"],
        },
    }

    with HybridValueIndexer(
        max_sample_values=500,
        stage1_limit=40,
        max_trigram_postings=1500,
        max_value_chars=128,
    ) as idx:
        idx.build_index(meta_v1)
        before_exact = idx.query_matches("coca cola 330 ml", top_k=5)
        before_typo = idx.query_matches("Thuoc la Vinatba", top_k=5)
        before_lookup = idx.lookup_value("coca cola 330ml", threshold=0.9)
        idx.save(index_path)

    assert index_path.is_file()
    # Verify file is a genuine SQLite database (magic header)
    assert index_path.read_bytes()[:16] == b"SQLite format 3\x00"

    with HybridValueIndexer.load(index_path) as reloaded:
        assert reloaded.indexed_count == 2
        assert reloaded.max_sample_values == 500
        assert reloaded.stage1_limit == 40
        assert reloaded.max_trigram_postings == 1500
        assert reloaded.max_value_chars == 128
        assert reloaded.query_matches("coca cola 330 ml", top_k=5) == before_exact
        assert reloaded.query_matches("Thuoc la Vinatba", top_k=5) == before_typo
        assert reloaded.lookup_value("coca cola 330ml", threshold=0.9) == before_lookup

    # Overwriting an existing saved file replaces old contents cleanly
    meta_v2 = {
        "calendar.holiday": {
            "sqlite_type": "TEXT",
            "data_format": "TEXT",
            "sample_values": ["Giỗ Tổ Hùng Vương"],
        }
    }
    with HybridValueIndexer() as idx2:
        idx2.build_index(meta_v2)
        idx2.save(index_path)

    with HybridValueIndexer.load(index_path) as reloaded2:
        assert reloaded2.indexed_count == 1
        assert "Thuốc lá Vinataba" not in reloaded2.raw_val_to_id
        assert reloaded2.conn.execute("SELECT COUNT(*) FROM val_fts").fetchone()[0] == 1
        assert all(
            m.raw_val != "Thuốc lá Vinataba" for m in reloaded2.query_matches("Thuoc la Vinataba")
        )
        assert reloaded2.query_matches("gio to hung vuong")[0].raw_val == "Giỗ Tổ Hùng Vương"

    # Empty index save/load roundtrip
    empty_path = tmp_path / "empty.sqlite"
    with HybridValueIndexer() as empty_idx:
        empty_idx.save(empty_path)
    with HybridValueIndexer.load(empty_path) as loaded_empty:
        assert loaded_empty.indexed_count == 0
        assert loaded_empty.query_matches("anything") == []

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        HybridValueIndexer.load(tmp_path / "does_not_exist.sqlite")

    # Corrupted SQLite file missing val_fts raises ValueError
    bad_path = tmp_path / "bad.sqlite"
    conn = sqlite3.connect(bad_path)
    conn.execute("CREATE TABLE unrelated (id INTEGER)")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="val_fts"):
        HybridValueIndexer.load(bad_path)


def test_close_and_context_manager_lifecycle() -> None:
    idx = HybridValueIndexer()
    idx.build_index({"t.c": {"sample_values": ["Hello World"]}})
    assert idx.query_matches("hello world")[0].raw_val == "Hello World"
    idx.close()
    # Second close is safe/idempotent
    idx.close()
    with pytest.raises(RuntimeError, match="closed"):
        idx.query_matches("hello world")


@pytest.mark.skipif(not BIZ_101_DB.is_file(), reason="Optional local biz_101.db fixture not present")
def test_optional_biz_101_real_db_parity() -> None:
    conn = sqlite3.connect(BIZ_101_DB)
    try:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' AND name != 'calendar'"
            ).fetchall()
        ]
        meta: dict[str, dict[str, Any]] = {}
        for tbl in tables:
            for _, col_name, col_type, *_ in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall():
                if col_type.upper() in ("INTEGER", "REAL"):
                    continue
                vals = [
                    row[0]
                    for row in cur.execute(
                        f'SELECT DISTINCT "{col_name}" FROM "{tbl}" '
                        f'WHERE "{col_name}" IS NOT NULL LIMIT 10000'
                    ).fetchall()
                    if isinstance(row[0], str)
                ]
                if vals:
                    meta[f"{tbl}.{col_name}"] = {
                        "sqlite_type": col_type or "TEXT",
                        "sample_values": vals,
                    }
    finally:
        conn.close()

    with HybridValueIndexer() as idx:
        assert idx.build_index(meta) > 0
        assert idx.query_matches("Thuoc la Vinataba", top_k=3)[0].raw_val == "Thuốc lá Vinataba"
        assert idx.query_matches("Thuoc la Vinatba", top_k=3)[0].raw_val == "Thuốc lá Vinataba"
        assert idx.query_matches("Coca Cola 330ml", top_k=3)[0].raw_val in {
            "Coca Cola 330ml",
            "Coca  Cola 330ml",
        }
        assert idx.query_matches("coca-cola 330 ml", top_k=3)[0].raw_val in {
            "Coca Cola 330ml",
            "Coca  Cola 330ml",
        }

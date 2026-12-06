# Báo Cáo Benchmark: So Sánh BM25, LSH và Hybrid 2-Stage Value Search cho DataMate (ZAIC 2026)

> **Ngày lập báo cáo:** 2026-12-06  
> **Đối tượng so sánh:**
> 1. **BM25 (Baseline):** SQLite FTS5 (`unicode61`) trên văn bản đã chuẩn hóa không dấu.
> 2. **LSH:** `VietnameseLSHIndexer` từ `ZAIC_2026_4/src/zaic_2026_4/profiling/lsh_indexer.py` (`threshold=0.4`, `num_perm=128`, `shingle_k=3`, `max_sample_values=10000`).
> 3. **Hybrid 2-Stage Value Search:** Stage 0 Exact Hash ($O(1)$) + Stage 1 Candidate Recall (SQLite FTS5 BM25 + Char-Trigram Inverted Index) $\rightarrow$ Stage 2 Precision Reranker (tách lõi domain-agnostic từ `VacxiS_Capstone_FA26/.../catalog.py`: `rapidfuzz` `WRatio` + `token_set` + `JaroWinkler` + `DamerauLevenshtein` + `char_trigram` + numeric conflict penalty).

---

## 1. Thí Nghiệm 1: Bộ Đánh Giá Chọn Lọc Đa Tình Huống (20 Nguyên Văn + 8 Stress-Test)

- **Script:** [benchmark_value_search.py](file:///home/hungmtp/ZAIC_2026_DataMate/scripts/benchmark_value_search.py)
- **Phạm vi dữ liệu:** **14 doanh nghiệp** trong `tmp/biz_*.db` (loại bỏ bảng partition đã có unified VIEW).
- **Quy mô corpus:** **601.181 cặp `(table.col, value)`** / **337.630 giá trị unique**.
- **Tập truy vấn:**
  - **20 danh từ nguyên văn** trích từ `dataset/train_sub/questions.jsonl` (bao phủ: không dấu, có dấu, dung tích/quy cách số, phân biệt size `(M)`/`(L)`, mã ngắn `NV001`, kênh bán có dấu gạch dưới `Zalo OA` $\leftrightarrow$ `zalo_oa`, tên khách hàng, tên thuốc dài viết HOA, hoạt chất).
  - **8 ca stress-test** (sai chính tả 1–2 ký tự, tách/dính đơn vị `400 g`/`phi6`/`330 ml`, mã có gạch ngang `NV-001`, lược bớt từ).

### 1.1. Thời gian Build Index (14 doanh nghiệp)

| Phương pháp | Tổng build time | Trung bình / business | Chậm nhất (`biz_123`, ~120K cặp) |
| :--- | ---: | ---: | ---: |
| **BM25 (Baseline)** | **1,55 s** | **110,5 ms** | 308,1 ms |
| **Hybrid 2-Stage** | **4,59 s** | **328,1 ms** | 375,8 ms |
| **LSH (`lsh_indexer.py`)** | **145,25 s** | **10.375,0 ms** | **29.436,7 ms** (~29,4 s) |

### 1.2. Kết quả Main Benchmark — 20 truy vấn nguyên văn

| Phương pháp | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg ms | P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Baseline)** | **20/20 (100,0%)** | 20/20 (100,0%) | 20/20 (100,0%) | **1,0000** | **0,28** | 1,61 |
| **LSH (`lsh_indexer.py`)** | 19/20 (95,0%) | 19/20 (95,0%) | 19/20 (95,0%) | 0,9500 | 0,39 | 0,72 |
| **Hybrid 2-Stage** | **20/20 (100,0%)** | 20/20 (100,0%) | 20/20 (100,0%) | **1,0000** | 2,35 | 6,02 |

- **Lỗi của LSH:** `#12 (biz_108)` truy vấn `'Zalo OA'` (DB lưu `'zalo_oa'`) $\rightarrow$ **trả về rỗng `[]`**.

### 1.3. Kết quả Stress Test — 8 ca nhiễu

| Phương pháp | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg ms | P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Baseline)** | 5/8 (62,5%) | 7/8 (87,5%) | 7/8 (87,5%) | 0,7500 | **0,30** | 1,39 |
| **LSH (`lsh_indexer.py`)** | 5/8 (62,5%) | 5/8 (62,5%) | 5/8 (62,5%) | 0,6250 | 0,34 | 0,38 |
| **Hybrid 2-Stage** | **8/8 (100,0%)** | **8/8 (100,0%)** | **8/8 (100,0%)** | **1,0000** | 2,62 | 4,94 |

- **BM25 fail Hit@1 (3/8):** `'Thuoc la Vinatba'` $\rightarrow$ nhầm `'Thuốc lá Jet'`; `'NV-001'` $\rightarrow$ miss hoàn toàn (ra `'1,001,500'`); `'beroca performace 10 vien'` $\rightarrow$ ra `'viên'`.
- **LSH trả về rỗng `[]` (3/8):** `'Bot ngot Ajinomto 400 g'`, `'NV-001'`, `'beroca performace 10 vien'`.

---

## 2. Thí Nghiệm 2: Bộ Đánh Giá Tự Động Toàn Phần (50 Nguyên Văn + 50 Stress-Test)

- **Script:** [benchmark_50x50.py](file:///home/hungmtp/ZAIC_2026_DataMate/scripts/benchmark_50x50.py)
- **Mục tiêu:** Loại bỏ hoàn toàn selection bias bằng cách trích xuất tự động (`seed=42`, round-robin trải đều trên toàn bộ doanh nghiệp) **50 danh từ nguyên văn** từ `dataset/train_sub/questions.jsonl` và sinh **50 ca stress-test tương ứng 1-1** chia đều 5 nhóm nhiễu (10 ca/nhóm).
- **Phạm vi dữ liệu:** **24 doanh nghiệp** trong `tmp/biz_*.db`.
- **Quy mô corpus:** **846.707 cặp `(table.col, value)`** / **498.224 giá trị unique**.

### 2.1. Thời gian Build Index (24 doanh nghiệp)

| Phương pháp | Tổng build time | Trung bình / business | Chậm nhất (`biz_123`) |
| :--- | ---: | ---: | ---: |
| **BM25 (Baseline)** | **2,16 s** | **90,2 ms** | 302,9 ms |
| **Hybrid 2-Stage** | **4,64 s** | **193,2 ms** | 383,0 ms |
| **LSH (`lsh_indexer.py`)** | **209,05 s** (~3,5 phút) | **8.710,3 ms** | **30.426,5 ms** (~30,4 s) |

> Hybrid 2-Stage build nhanh hơn LSH **45 lần** trên tập 24 doanh nghiệp.

### 2.2. Kết quả Main Benchmark — 50 truy vấn nguyên văn tự động

| Phương pháp | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg ms | P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Baseline)** | **50/50 (100,0%)** | 50/50 (100,0%) | 50/50 (100,0%) | 1,0000 | **0,28** | 1,09 |
| **LSH (`lsh_indexer.py`)** | **50/50 (100,0%)** | 50/50 (100,0%) | 50/50 (100,0%) | 1,0000 | 0,41 | 0,59 |
| **Hybrid 2-Stage** | **50/50 (100,0%)** | 50/50 (100,0%) | 50/50 (100,0%) | 1,0000 | 2,59 | 7,12 |

### 2.3. Kết quả Stress Test — 50 truy vấn nhiễu tương ứng

| Phương pháp | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg ms | P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Baseline)** | 46/50 (92,0%) | 47/50 (94,0%) | 48/50 (96,0%) | 0,9350 | **0,23** | 0,96 |
| **LSH (`lsh_indexer.py`)** | 32/50 (64,0%) | 34/50 (68,0%) | 34/50 (68,0%) | 0,6600 | 0,35 | 0,50 |
| **Hybrid 2-Stage** | **49/50 (98,0%)** | **49/50 (98,0%)** | **50/50 (100,0%)** | **0,9840** | 2,26 | 6,04 |

#### Phân rã theo 5 nhóm nhiễu (`Hit@1 (Hit@5)`):

| Nhóm nhiễu (10 ca/nhóm) | BM25 | LSH (`lsh_indexer.py`) | Hybrid 2-Stage |
| :--- | :---: | :---: | :---: |
| `1_typo_1char` (sai 1 ký tự) | 10/10 (10/10) | 10/10 (10/10) | **10/10 (10/10)** |
| `2_typo_2char` (sai 2 ký tự / Telex) | 8/10 (9/10) | 8/10 (8/10) | **10/10 (10/10)** |
| `3_unit_delim_noise` (dấu `-` / tách đơn vị) | 10/10 (10/10) | **3/10 (3/10)** | **10/10 (10/10)** |
| `4_partial_drop_word` (lược bớt từ) | 10/10 (10/10) | 6/10 (8/10) | **10/10 (10/10)** |
| `5_abbrev_hard` (viết tắt chữ đầu) | 8/10 (9/10) | 5/10 (5/10) | **9/10 (10/10)** |

- **BM25 miss ngoài Top-5 (2/50):** `'thn thet'` (`thân thiết` $\rightarrow$ `[]`) và `'vd tu'` (`Ví điện tử` $\rightarrow$ nhầm `'Từ Mai Quân'`).
- **LSH miss ngoài Top-5 (16/50):** gãy nặng nhất ở `3_unit_delim_noise` (`'huy-don'`, `'Lau-ga la e'`, `'Sinh-to bo (M)'` đều trả về `[]`), `5_abbrev_hard` (`'c (m)'`, `'tk cheese'`, `'vd tu'`), và `4_partial_drop_word` (`'com mi'`).

---

## 3. Phân Tích Nguyên Nhân & Khuyến Nghị Chốt cho DataMate

1. **Tại sao LSH (`lsh_indexer.py`) kém phù hợp cho Value Search:**
   - **Lỗi phình tập shingle khi dùng dual-shingle:** Ghép cả shingle có dấu và không dấu vào cùng 1 tập khiến chuỗi DB có dấu dài gấp ~2 lần chuỗi query không dấu $\implies$ mẫu số Jaccard phình to, chỉ cần lệch 1 ký tự hoặc dấu `-`/`_` là tụt dưới `threshold=0.4` và **trả về rỗng `[]`**.
   - **Chi phí build quá lớn:** ~8,7 s/doanh nghiệp (tối đa ~30 s/doanh nghiệp), chậm hơn BM25 gần 100 lần và chậm hơn Hybrid 2-Stage 45 lần.
2. **Tại sao chọn Hybrid 2-Stage làm Value Searcher chính thức cho DataMate:**
   - Giữ trọn độ chính xác **100%** trên truy vấn sạch và đẩy độ bền trên truy vấn nhiễu lên **98% Hit@1 / 100% Hit@5** (vượt BM25 ở các ca typo nặng, mã gạch ngang, viết tắt).
   - Chi phí bổ sung so với BM25 gần như bằng 0 trong bài toán DataMate: chỉ thêm **~103 ms build/doanh nghiệp** và **~2 ms/query** (so với ngân sách 40.000 ms/câu).
   - **Ghi chú:** Chỉ giữ lại MinHash ở bước **Implicit Join Discovery** (so khớp cột–cột), không dùng MinHashLSH cho **Value Search**; và nhớ thêm `rapidfuzz` vào `pyproject.toml` khi đóng gói Docker offline.

---

## 4. Phụ Lục: Danh Sách Đầy Đủ Các Tập Truy Vấn Nguyên Văn & Stress-Test

### 4.1. Thí Nghiệm 1 — 20 Truy Vấn Nguyên Văn (`benchmark_value_search.py`)

| # | Business | Question ID | Truy vấn nguyên văn | Nhóm tình huống | Ground Truth (DB) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `biz_101` | `q_15fd3e0d0363` | `Thuoc la Vinataba` | `unaccented_product` | `Thuốc lá Vinataba` |
| 2 | `biz_101` | `q_62a9a454f35b` | `Coca Cola 330ml` | `unit_and_dirty_space` | `Coca Cola 330ml` |
| 3 | `biz_102` | `q_0e8470f64962` | `Bột ngọt Ajinomoto 400g` | `accented_unit` | `Bột ngọt Ajinomoto 400g` |
| 4 | `biz_103` | `q_1ae34ce74d14` | `nhang quảng trí` | `partial_product` | `Nhang Quảng Trí bó` |
| 5 | `biz_103` | `q_226d3b203118` | `Nếp cái hoa vàng` | `accented_product` | `Nếp cái hoa vàng` |
| 6 | `biz_104` | `q_01a252a82858` | `Cà phê muối (L)` | `size_variant` | `Cà phê muối (L)` |
| 7 | `biz_105` | `q_03cf8b6c4b16` | `nuoc ep dua hau (l)` | `unaccented_size_variant` | `Nước ép dưa hấu (L)` |
| 8 | `biz_106` | `q_0d5667212f41` | `tra sua o long (m)` | `unaccented_size_case` | `Trà sữa ô long (M)` |
| 9 | `biz_106` | `q_b710460c01da` | `cao thu hanh` | `unaccented_customer` | `Cao Thu Hạnh` |
| 10 | `biz_107` | `q_2e6869364adf` | `sua tam lifebuoy 850g` | `unaccented_brand_unit` | `Sữa tắm Lifebuoy 850g` |
| 11 | `biz_108` | `q_058e9b27fb45` | `mi hao hao tom chua cay` | `unaccented_long` | `Mì Hảo Hảo tôm chua cay` |
| 12 | `biz_108` | `q_14ea21a5b6a1` | `Zalo OA` | `underscore_channel` | `zalo_oa` |
| 13 | `biz_108` | `q_16a0a8ef25c5` | `NV001` | `short_code` | `NV001` |
| 14 | `biz_108` | `q_13fc08e94004` | `thuc pham` | `unaccented_category` | `thực phẩm` |
| 15 | `biz_111` | `q_0279f675859e` | `than thiet` | `unaccented_segment` | `thân thiết` |
| 16 | `biz_115` | `q_02f8f6235ddb` | `thep cuon phi 6 hoa phat` | `numeric_conflict` | `Thép cuộn phi 6 Hòa Phát` |
| 17 | `biz_116` | `q_0cad040011d1` | `Tôn lạnh Hoa Sen 0.4mm` | `decimal_unit` | `Tôn lạnh Hoa Sen 0.4mm` |
| 18 | `biz_120` | `q_2b2a3485b81b` | `berocca performance vien sui tuyp 10 vien` | `very_long_uppercase` | `BEROCCA PERFORMANCE VIÊN SỦI TUÝP 10 VIÊN` |
| 19 | `biz_123` | `q_11d72b8e4f6a` | `Vương Hạnh Chi` | `accented_customer` | `Vương Hạnh Chi` |
| 20 | `biz_124` | `q_0f6233b739e9` | `natri clorid` | `short_active_ingredient` | `Natri clorid` |

### 4.2. Thí Nghiệm 1 — 8 Truy Vấn Stress-Test (`benchmark_value_search.py`)

| # | Business | Truy vấn stress-test | Nhóm nhiễu | Ground Truth (DB) |
| :-: | :--- | :--- | :--- | :--- |
| 101 | `biz_101` | `Thuoc la Vinatba` | `typo_missing_char` | `Thuốc lá Vinataba` |
| 102 | `biz_102` | `Bot ngot Ajinomto 400 g` | `typo_plus_split_unit` | `Bột ngọt Ajinomoto 400g` |
| 103 | `biz_107` | `sua tam lifeboy 850g` | `typo_brand` | `Sữa tắm Lifebuoy 850g` |
| 104 | `biz_115` | `thep cuon phi6 hoa phat` | `concat_letter_digit` | `Thép cuộn phi 6 Hòa Phát` |
| 105 | `biz_108` | `NV-001` | `code_with_dash` | `NV001` |
| 106 | `biz_116` | `ton lanh hoa sen 0.4 mm` | `unaccented_split_decimal` | `Tôn lạnh Hoa Sen 0.4mm` |
| 107 | `biz_101` | `coca-cola 330 ml` | `dash_and_space_unit` | `Coca Cola 330ml` |
| 108 | `biz_120` | `beroca performace 10 vien` | `typo_partial_drug` | `BEROCCA PERFORMANCE VIÊN SỦI TUÝP 10 VIÊN` |

### 4.3. Thí Nghiệm 2 — 50 Cặp Truy Vấn Nguyên Văn $\rightarrow$ Stress-Test Tự Động (`benchmark_50x50.py`)

| # | Business | Question ID | Truy vấn nguyên văn | Truy vấn stress-test | Nhóm nhiễu | Ground Truth (DB) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `biz_101` | `q_1703b4f93db8` | `Kẹo Alpenliebe 100g` | `Kẹo Alpelniebe 100g` | `1_typo_1char` | `Kẹo Alpenliebe 100g` |
| 2 | `biz_102` | `q_e3c28882e17a` | `Đậu phộng rang muối 200g` | `Dau phng rag muoi 200g` | `2_typo_2char` | `Đậu phộng rang muối 200g` |
| 3 | `biz_103` | `q_2eba6308baa7` | `huy don` | `huy-don` | `3_unit_delim_noise` | `hủy đơn` |
| 4 | `biz_104` | `q_95ba0a84670f` | `Bánh croissant` | `Banh croissa` | `4_partial_drop_word` | `Bánh croissant` |
| 5 | `biz_105` | `q_d3837b22e001` | `cappuccino (m)` | `c (m)` | `5_abbrev_hard` | `Cappuccino (M)` |
| 6 | `biz_106` | `q_97378cee7c0e` | `Vũ Cường Quân` | `Vũ Cưng Quân` | `1_typo_1char` | `Vũ Cường Quân` |
| 7 | `biz_107` | `q_2d2b39ab0b27` | `Nếp cái hoa vàng` | `Nep cai hoa vangs` | `2_typo_2char` | `Nếp cái hoa vàng` |
| 8 | `biz_108` | `q_0c3c29045c1e` | `Nếp cái hoa vàng` | `Nep-cai hoa vang` | `3_unit_delim_noise` | `Nếp cái hoa vàng` |
| 9 | `biz_111` | `q_e4af6840f35a` | `thân thiết` | `than thi` | `4_partial_drop_word` | `thân thiết` |
| 10 | `biz_112` | `q_c2cf63cc7bc0` | `Topping Kem cheese` | `tk cheese` | `5_abbrev_hard` | `Topping Kem cheese` |
| 11 | `biz_113` | `q_756cb06c26cc` | `công tắc 1 chiều panasonic wide kèm mặt` | `công tắc 1 chiều panaonic wide kèm mặt` | `1_typo_1char` | `Công tắc 1 chiều Panasonic Wide kèm mặt` |
| 12 | `biz_114` | `q_edac1af0eaa6` | `bo van day gas namilux` | `bo van day gas nmilux` | `2_typo_2char` | `Bộ van dây gas Namilux` |
| 13 | `biz_115` | `q_ac89d5a26986` | `Chong tham Kova CT-11A tuong 20kg` | `Chong tham Kova CT-11 A tuong 20 kg` | `3_unit_delim_noise` | `Chống thấm Kova CT-11A tường 20kg` |
| 14 | `biz_116` | `q_f8fbad01c2a6` | `Thép Pomina D14 cây 11.7m` | `Pomina D14 cay 11.7m` | `4_partial_drop_word` | `Thép Pomina D14 cây 11.7m` |
| 15 | `biz_117` | `q_59beb968f122` | `Thép Pomina D14 cây 11.7m` | `tp d14 cay 11.7m` | `5_abbrev_hard` | `Thép Pomina D14 cây 11.7m` |
| 16 | `biz_119` | `q_2c5b660fce33` | `Gaviscon hộp 24 gói x 10ml` | `Gavicon hộp 24 gói x 10ml` | `1_typo_1char` | `Gaviscon hộp 24 gói x 10ml` |
| 17 | `biz_120` | `q_ecd3c08dfb4d` | `ho cảm cúm` | `ho cam cums` | `2_typo_2char` | `ho cảm cúm` |
| 18 | `biz_122` | `q_e4e13d921216` | `Cetirizin` | `Cetirizin` | `3_unit_delim_noise` | `Cetirizin` |
| 19 | `biz_123` | `q_95d57f989168` | `vitamin khoáng chất` | `vitamin khoang` | `4_partial_drop_word` | `vitamin khoáng chất` |
| 20 | `biz_124` | `q_756afdf869ce` | `Plusssz Max Multivitamin viên sủi tuýp 20 viên` | `pm multivitamin vien sui tuyp 20 vien` | `5_abbrev_hard` | `Plusssz Max Multivitamin viên sủi tuýp 20 viên` |
| 21 | `biz_125` | `q_ef10692b3089` | `Má heo nướng nước mắm` | `Má heo nớưng nước mắm` | `1_typo_1char` | `Má heo nướng nước mắm` |
| 22 | `biz_126` | `q_9b1420ec01b5` | `Nghêu hấp sả` | `Nheu hap sa` | `2_typo_2char` | `Nghêu hấp sả` |
| 23 | `biz_127` | `q_5b5eca8b20c3` | `Lẩu gà lá é` | `Lau-ga la e` | `3_unit_delim_noise` | `Lẩu gà lá é` |
| 24 | `biz_130` | `q_17c7ddd15b22` | `cơm mì cháo` | `com mi` | `4_partial_drop_word` | `cơm mì cháo` |
| 25 | `biz_101` | `q_f15a518beadc` | `tuong ot chinsu 250g` | `to chinsu 250g` | `5_abbrev_hard` | `Tương ớt Chinsu 250g` |
| 26 | `biz_102` | `q_0e8470f64962` | `Bột ngọt Ajinomoto 400g` | `Bột ngọt Ajionmoto 400g` | `1_typo_1char` | `Bột ngọt Ajinomoto 400g` |
| 27 | `biz_103` | `q_1aa59362b405` | `thuoc la vinataba` | `thoc la vinaaba` | `2_typo_2char` | `Thuốc lá Vinataba` |
| 28 | `biz_104` | `q_13afb3a15b07` | `Sinh tố bơ (M)` | `Sinh-to bo (M)` | `3_unit_delim_noise` | `Sinh tố bơ (M)` |
| 29 | `biz_105` | `q_8f9439750230` | `topping trân châu đen` | `tran chau den` | `4_partial_drop_word` | `Topping Trân châu đen` |
| 30 | `biz_106` | `q_a0b2d8694b3d` | `ví điện tử` | `vd tu` | `5_abbrev_hard` | `Ví điện tử` |
| 31 | `biz_107` | `q_9e21b57bd33c` | `Nước rửa chén Sunlight 750g` | `Nước rửa chén Sunilght 750g` | `1_typo_1char` | `Nước rửa chén Sunlight 750g` |
| 32 | `biz_108` | `q_da99d9648ae3` | `thân thiết` | `thn thet` | `2_typo_2char` | `thân thiết` |
| 33 | `biz_111` | `q_1c41ad190bbd` | `sinh tố` | `sinh-to` | `3_unit_delim_noise` | `sinh tố` |
| 34 | `biz_112` | `q_8b18ac4853bf` | `nước ép` | `nuoc ep` | `4_partial_drop_word` | `nước ép` |
| 35 | `biz_113` | `q_df88bdab431d` | `Keo dán gạch Weber.tai fix xám 25kg` | `kd gach weber.tai fix xam 25kg` | `5_abbrev_hard` | `Keo dán gạch Weber.tai fix xám 25kg` |
| 36 | `biz_114` | `q_689b129e020c` | `Sơn lót Jotun Jotashield chống kiềm 5L` | `Sơn lót Jotun Jotasield chống kiềm 5L` | `1_typo_1char` | `Sơn lót Jotun Jotashield chống kiềm 5L` |
| 37 | `biz_115` | `q_8b533d790ead` | `Thước thủy nhôm Total 60cm` | `Thoc thy nhom Total 60cm` | `2_typo_2char` | `Thước thủy nhôm Total 60cm` |
| 38 | `biz_116` | `q_fcdacd705ef0` | `hoan thien` | `hoan-thien` | `3_unit_delim_noise` | `hoàn thiện` |
| 39 | `biz_117` | `q_88c1a733dfd0` | `son maxilite trong nha 18L` | `maxilite trong nha 18L` | `4_partial_drop_word` | `Sơn Maxilite trong nhà 18L` |
| 40 | `biz_119` | `q_4dd228e342c3` | `betadine gargle suc hong chai 125ml` | `bg suc hong chai 125ml` | `5_abbrev_hard` | `Betadine Gargle súc họng chai 125ml` |
| 41 | `biz_120` | `q_d224682865b3` | `Acyclovir Stella kem 5% tuýp 5g` | `Acycovir Stella kem 5% tuýp 5g` | `1_typo_1char` | `Acyclovir Stella kem 5% tuýp 5g` |
| 42 | `biz_122` | `q_c8f0093945fb` | `Fugacar 500mg hộp 1 viên` | `Fugcar 500mg hop 1 vin` | `2_typo_2char` | `Fugacar 500mg hộp 1 viên` |
| 43 | `biz_123` | `q_a302479ed1e5` | `tieu hoa` | `tieu-hoa` | `3_unit_delim_noise` | `tiêu hoá` |
| 44 | `biz_124` | `q_00195e1e4049` | `Natri clorid` | `Natri clor` | `4_partial_drop_word` | `Natri clorid` |
| 45 | `biz_125` | `q_c282d9a0161c` | `Sun ga rang muoi` | `sg rang muoi` | `5_abbrev_hard` | `Sụn gà rang muối` |
| 46 | `biz_126` | `q_54c30a98b2f5` | `Gỏi khoai môn hải sản` | `Gỏi khai môn hải sản` | `1_typo_1char` | `Gỏi khoai môn hải sản` |
| 47 | `biz_127` | `q_117496103d90` | `ngheu hap sa` | `nheu hap sa` | `2_typo_2char` | `Nghêu hấp sả` |
| 48 | `biz_130` | `q_dc90f61d0af0` | `Mực chiên nước mắm` | `Muc-chien nuoc mam` | `3_unit_delim_noise` | `Mực chiên nước mắm` |
| 49 | `biz_101` | `q_daa477dd5e4a` | `Nếp cái hoa vàng` | `cai hoa vang` | `4_partial_drop_word` | `Nếp cái hoa vàng` |
| 50 | `biz_102` | `q_6a5401d8e030` | `nep cai hoa vang` | `nc hoa vang` | `5_abbrev_hard` | `Nếp cái hoa vàng` |

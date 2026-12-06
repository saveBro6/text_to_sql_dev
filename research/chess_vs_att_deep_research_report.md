# Deep Research: So Sánh CHESS (`2405.16755`) vs AT&T Auto Metadata (`2505.19988`) & Hướng Đi Tiếp Theo Cho DataMate

Tài liệu này so sánh chuyên sâu **các phần còn lại (ngoài Profiling)** của hai công trình nghiên cứu Text-to-SQL:
1. **CHESS** — *Contextual Harnessing for Efficient SQL Synthesis* (`arXiv:2405.16755`, Talaei et al., 05/2024)
2. **AT&T Auto Metadata** — *Automatic Metadata Extraction for Text-to-SQL* (`arXiv:2505.19988`, Shkapenyuk et al., 05/2025)

và đối chiếu trực tiếp với hiện trạng codebase DataMate cùng các ràng buộc của ZAIC 2026 (`docs/4.rule.md`, `docs/2.evaluation.md`).

## 1. Hiện Trạng DataMate Đã Hoàn Thiện (Điểm Xuất Phát)

Từ codebase hiện tại (`src/zaic_2026_datamate/profiling/profile_manager.py`, `vector_indexer.py`, `value_indexer.py`, `constants.py`), tầng tiền xử lý & profiling đã vượt qua mức nền của cả hai bài báo:
- **Profiling chuẩn AT&T:** Đã có in-place SQLite cleaner, raw statistical profiler + containment join discovery (implicit FK), **Maximal Profile** (mechanistic prose) và **Minimal Profile** (1 câu tiếng Việt bằng `Qwen/Qwen3-1.7B`).
- **Dual Indexing:** Đã có **FAISS cosine** (`AITeamVN/Vietnamese_Embedding_v2`) trên column profiles và **`HybridValueIndexer`** (O(1) exact + SQLite FTS5 BM25 + char-trigram + RapidFuzz multi-signal rerank) — xử lý dấu tiếng Việt/viết tắt/typo tốt hơn hẳn MinHash LSH thuần của cả CHESS và AT&T.
- **Đặc thù schema DataMate (đo trên 30 business `train`):** Trung vị **5 bảng (~30–55 cột)**, lớn nhất `biz_123` có **17 bảng / ~157 cột**. Không phải schema enterprise 1.000+ cột.
- **Ngân sách tham số hiện tại ($\le 15\text{B}$ tổng mọi model lúc inference):** `Qwen3-1.7B` (1.7B) + `Vietnamese_Embedding_v2` (~0.56B) + `Qwen3.5-9B` (~9B) = **~11.26B** (hợp lệ, còn dư ~3.7B; lưu ý nếu sau này đổi lên model 14B thì phải bỏ `Qwen3-1.7B` và dùng chung model 14B cho cả summarize để không vượt 15B).

## 2. So Sánh Chuyên Sâu Các Thành Phần Còn Lại Của 2 Bài Báo

| Giai đoạn Pipeline | CHESS (`2405.16755`) | AT&T (`2505.19988`) | Đánh giá cho DataMate ($\le 15\text{B}$, PA `+1/0/-1`) |
| :--- | :--- | :--- | :--- |
| **1. Retrieval (IR — Giá trị & Ngữ cảnh)** | **Upfront 3 bước:** (1) LLM `extract_keywords` từ câu hỏi + evidence; (2) `retrieve_entity` qua MinHash LSH $\rightarrow$ Edit Distance $\rightarrow$ Embedding rerank; (3) `retrieve_context` qua Vector DB trên catalog. *(Bỏ IR tụt ~5% EX trên BIRD).* | **Upfront + Iterative Query-Guided:** (1) FAISS trên profile mô tả cột + LSH trên literal; (2) **Điểm đắt giá nhất:** sinh SQL nháp $Q$, tách các cột ($Fields_Q$) và literal ($Lits_Q$) từ $Q$, dùng LSH quét ngược toàn DB để phát hiện cột bị sót/nhầm rồi mở rộng schema. | **Kết hợp cả 2:** Dùng `extract_keywords` upfront gọi `HybridValueIndexer` + `SemanticVectorIndexer`, **cộng thêm** cơ chế tách `Lits_Q` của AT&T khi câu SQL trả về rỗng/lỗi. |
| **2. Schema Linking / Pruning** | **Schema Selector (SS) 3 bước bằng LLM:** `filter_column` (chấm từng cột/nhóm) $\rightarrow$ `select_tables` $\rightarrow$ `select_columns`. Cắt token ~5× trên DB khổng lồ, tăng 2.7–6.1% EX. | **Ma trận Scope $\times$ Granularity (5 biến thể):** `Full` vs `Focused` $\times$ `Minimal` vs `Maximal` vs `Full (README+Maximal)`. Không prune cứng bằng nhiều lượt LLM mà xây **Focused Schema** từ FAISS + LSH + iterative expansion. | **Chọn AT&T, BỎ CHESS SS.** Schema DataMate nhỏ–vừa (10–157 cột). `filter_column` của CHESS tốn hàng chục LLM call/câu, dễ làm model 9B rớt recall (thiếu 1 cột = `-1` điểm), và **phá hỏng vLLM Prefix Caching**. |
| **3. Candidate Generation & Revision** | **Candidate Generator (CG):** Dùng Divide-and-Conquer / CoT sinh nhiều ứng viên ($N=10\text{–}20$), sau đó chạy vòng lặp **Execution-Guided `revise`** (sửa lỗi syntax, lỗi runtime, kết quả rỗng/NULL). *(Bỏ revise tụt ~6.8% EX).* | **Multi-Variant Context Diversity + Refinement:** Sinh SQL trên các góc nhìn schema khác nhau (Focused/Full $\times$ Minimal/Maximal) và tinh chỉnh lặp lại dựa trên kết quả thực thi + literal augmentation. | **Kết hợp cả 2:** Dùng CoT/Divide-and-Conquer + `revise` của CHESS (2–3 vòng) kết hợp đa dạng hóa context kiểu AT&T (thay vì chỉ random temperature trên 1 prompt cố định). |
| **4. Candidate Selection & Verification** | **Unit Tester (UT) — Vũ khí mạnh nhất của CHESS:** Chỉ kích hoạt khi các ứng viên cho **kết quả thực thi khác nhau**. LLM sinh $M$ (5–10) **Natural Language Unit Tests** đánh thẳng vào điểm khác biệt giữa các ứng viên, chấm ma trận Pass/Fail trên từng `(SQL, execution_result)` rồi chọn ứng viên điểm cao nhất. | Chủ yếu dựa vào chất lượng metadata + refinement trên frontier LLM (GPT-4o); **không** có tầng Unit Tester chuyên biệt để phân xử lỗi logic hệ thống của model nhỏ. | **CHESS UT thắng tuyệt đối cho DataMate.** Model 9B rất hay mắc lỗi hệ thống cùng lúc (vd: 4/5 nhánh cùng quên lọc đơn hủy theo `rulebook.md`). Majority Voting sẽ chọn sai (`-1`), còn UT kiểm tra từng điều kiện `rulebook.md` có thể cứu `+1` hoặc kích hoạt `abstain` (`0`). |
| **5. Điểm mù chung của cả 2 bài với DataMate** | Không có `rulebook.md` động, không có `python_eval`, không có `unanswerable` và metric phạt `-1` (`abstain`). | Có **Query Log Analysis** và **SQL-to-Text** — nhưng DataMate **không có query logs** ở public/private test nên bỏ qua 2 phần này. Cũng không có `abstain`/`unanswerable`. | Phải bổ sung thêm **3 mảnh ghép đặc thù DataMate**: (a) Dynamic Rulebook Injection, (b) Calibrated Abstain & Unanswerable Gate, (c) Post-processing / Python Sandbox cho phép tính phức tạp. |

## 3. Bản Chất Khác Biệt Triết Lý Giữa 2 Bài Báo

- **AT&T (`2505.19988`)** giải bài toán **Input Representation & Recall**: *"Làm sao để LLM nhìn thấy đúng dữ liệu, đúng format, đúng cột mà không bị thiếu thông tin hay nhiễu?"* $\rightarrow$ Cực mạnh ở **Hybrid Schema (Minimal vs Maximal)** và **Iterative Literal-Guided Schema Augmentation**.
- **CHESS (`2405.16755`)** giải bài toán **Inference-Time Compute & Verification cho model vừa/nhỏ**: *"Khi không dùng GPT-4o mà dùng model mở nhỏ hơn, làm sao biến nhiều lần thử có lỗi thành 1 đáp án chính xác?"* $\rightarrow$ Cực mạnh ở **Execution-Guided Revision (`revise`)** và **Unit Tester (`UT`)**.

Hai bài báo **bổ trợ gần như hoàn hảo** cho nhau: AT&T cho nửa đầu (Context & Schema), CHESS cho nửa sau (Generate, Revise & Unit Test).

## 4. Chốt Hướng Đi Tiếp Theo Cho DataMate (Kiến Trúc & Lộ Trình Cụ Thể)

Vì phần Profiling + Dual Indexing đã hoàn thiện, các bước triển khai tiếp theo bám sát **4 module kế tiếp** theo thứ tự ưu tiên ROI cao nhất:

### Bước 1: Context Builder kiểu AT&T — 2-Tier Schema + Prefix Caching (BỎ CHESS Schema Selector)
- **Tối ưu vLLM Prefix Caching theo `business_id`:** Gom nhóm toàn bộ câu hỏi theo `business_id` khi chạy inference. Phần System Prefix cố định cho mỗi business gồm:
  - `rulebook.md` của split hiện tại + `README.md` của business + **Full Schema kèm Minimal Profile** (1 câu/cột — toàn bộ business chỉ tốn ~1K–3K token, đảm bảo **100% schema recall**, không bao giờ bị mất cột như CHESS `filter_column`).
  - *Mẹo:* Với các business nhỏ ($\le 35$ cột), đưa thẳng **Full Schema + Maximal Profile** vào Prefix Cache.
- **Per-question Suffix (Focused Maximal Context):**
  - Dùng `Qwen3-1.7B` (hoặc regex/n-gram + 1 call ngắn) chạy **CHESS `extract_keywords`** trích thực thể/thuật ngữ từ câu hỏi tiếng Việt.
  - Truy vấn song song `SemanticVectorIndexer` (top-$k$ cột liên quan nhất) + `HybridValueIndexer` (top-$m$ giá trị khớp chính xác trong DB) + các cạnh implicit join liên quan.
  - Bơm **Maximal Profile** (stats, enum, format, min/max, top values, implicit joins) + **Matched DB Values** của đúng nhóm cột Focused này vào user prompt.

### Bước 2: Candidate Generator + Execution-Guided Revision (CHESS CG + AT&T Literal Augmentation)
- Chạy `Qwen3.5-9B` sinh **$K = 5\text{–}7$ ứng viên** với **đa dạng hóa ngữ cảnh kiểu AT&T** thay vì chỉ tăng temperature:
  - 3 nhánh dùng **2-Tier Hybrid (Full-Minimal + Focused-Maximal)** với `temperature = 0.2–0.5` và CoT Divide-and-Conquer.
  - 2 nhánh dùng **Focused-Only + Maximal** (giảm nhiễu cho business nhiều bảng như `biz_123`).
  - (Tùy chọn) 1–2 nhánh ép kiểm tra tường minh `rulebook.md` (đơn hủy/hoàn trả, VAT, voucher, `as_of_date`, lịch âm Tết, tie-break mã tăng dần).
- **Vòng lặp `revise` tối đa 2–3 lượt trên SQLite Sandbox** (read-only, timeout 5s, giới hạn rows):
  - **Lỗi syntax/runtime SQLite:** Đẩy nguyên văn lỗi SQLite về để LLM tự sửa.
  - **Kết quả rỗng / `NULL` bất thường (AT&T `Lits_Q` trick):** Tự động parse các string literal trong mệnh đề `WHERE`/`LIKE` của câu SQL vừa chạy $\rightarrow$ tra cứu lại trên `HybridValueIndexer` $\rightarrow$ trả về gợi ý `"Giá trị 'X' không tồn tại trong cột Y; giá trị gần nhất trong DB là: ['A', 'B']"` rồi cho LLM sửa SQL.
  - **Kiểm tra cấu trúc đầu ra theo `type`:** Nếu câu hỏi hỏi 1 giá trị (`number`/`percent`/`string`/`date`) mà SQL trả về nhiều dòng/nhiều cột, báo lỗi cấu trúc ngay trong vòng `revise`.
- **Hỗ trợ tính toán phức tạp (vượt ngoài SQLite thuần):** Các bài toán như giá vốn bình quân gia quyền theo lô nhập (`weighted-average cost by lot`) hoặc làm tròn/định dạng `table`/`list` rất dễ sai nếu viết SQLite thuần lồng nhiều CTE — nên cho phép 1 bước nhẹ `python_postprocess` / `python_eval` (hoặc chỉ kích hoạt khi câu hỏi thuộc nhóm tính giá vốn/lợi nhuận).

### Bước 3: Rulebook-Aware Unit Tester + Calibrated Abstain Gate (CHESS UT cải tiến cho PA `+1/0/-1`)
Đây là **đòn bẩy điểm số lớn nhất** dưới metric Penalized Accuracy:
1. **Normalized Execution Clustering:** Chuẩn hóa kết quả của $K$ nhánh theo đúng luật chấm điểm trong `docs/2.evaluation.md` (Unicode NFC, làm tròn 2 chữ số cho `percent`, chuẩn hóa tên/mã cho `string`, set-of-rows cho `table`), gom thành các cụm kết quả.
2. **Fast Path (tiết kiệm latency):** Nếu toàn bộ cụm đồng thuận tuyệt đối ($r = |C_{\max}| / K \ge 0.85$) và không có cảnh báo thiếu cột $\rightarrow$ bỏ qua UT, xuất kết quả ngay.
3. **CHESS Unit Tester (chỉ chạy khi các nhánh bất đồng):**
   - Lấy tối đa 3–4 đại diện SQL có kết quả khác nhau.
   - Yêu cầu `Qwen3.5-9B` sinh $M = 5\text{–}6$ **Unit Tests bằng tiếng Việt** tập trung vào: (i) điểm khác biệt giữa các câu SQL, và (ii) các ràng buộc bắt buộc của `rulebook.md` (lọc đơn hủy/trả hàng, đúng mốc `as_of_date`, đúng đơn vị/công thức, đúng thứ tự tie-break).
   - Chấm điểm từng đại diện trên bộ Unit Test $\rightarrow$ chọn ứng viên có điểm UT cao nhất (kết hợp trọng số nhẹ từ kích thước cụm).
4. **Calibrated Abstain & Unanswerable Gate:**
   - **Phân biệt `unanswerable` vs `abstain`:** Chỉ trả về `unanswerable` khi LLM xác nhận tường minh *thiếu cột/bảng nghiệp vụ* dựa trên Full Schema + README (vd: hỏi lợi nhuận nhưng toàn DB không có cột giá vốn/giá nhập), tuyệt đối không gán `unanswerable` chỉ vì SQL chạy ra rỗng.
   - **Ngưỡng `abstain`:** Hiệu chỉnh ngưỡng $(\tau_r, \tau_{ut})$ trên tập Validation **chia nghiêm ngặt theo `business_id`** (ví dụ 24 train / 6 val trên 30 business hiện có): chỉ xuất đáp án khi xác suất đúng thực nghiệm $P(\text{đúng}) > 0.50$; ngược lại trả về `abstain` (`0` điểm thay vì `-1`).

### Bước 4: Đánh Giá Baseline Trước, Fine-Tune (SFT/GRPO) Sau
- **Không fine-tune vội** trước khi dựng xong Bước 1–3 và đo PA thực tế trên 6 business Validation.
- Dùng pipeline Bước 1–3 làm **Baseline Zero-shot** để phân loại error taxonomy trên Val (tỷ lệ lỗi do Retrieval, sai `rulebook.md`, lỗi SQL logic, hay `unanswerable`).
- Sau khi có log lỗi thực tế, tận dụng 24 business Train để chạy SFT (hoặc Privileged-Trace SFT + GRPO như đã phác thảo trong `research/text_to_sql_deep_research_report.md`) đánh thẳng vào các nhóm lỗi lớn nhất — đồng thời giữ tổng tham số $\le 15\text{B}$ và độ lệch tái lập $|\Delta \text{PA}| \le 0.03$ (cố định seed vLLM).

## 5. Tài Liệu Tham Khảo

1. Talaei, S., Pourreza, M., Chang, Y.-C., Mirhoseini, A., & Saberi, A. (2024). *CHESS: Contextual Harnessing for Efficient SQL Synthesis*. `arXiv:2405.16755`.
2. Shkapenyuk, V., Srivastava, D., Johnson, T., & Ghane, P. (2025). *Automatic Metadata Extraction for Text-to-SQL*. `arXiv:2505.19988`.

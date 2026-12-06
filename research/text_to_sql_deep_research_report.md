# Báo Cáo Deep Research: Các Phương Pháp Text-to-SQL Tiên Tiến (2025–2026) và Lộ Trình Áp Dụng cho DataMate (ZAIC 2026)

> **Ngày lập báo cáo:** 2026-12-05  
> **Phạm vi nghiên cứu:** 5 công trình/tài liệu trọng tâm về Text-to-SQL, Agentic RL, Metadata Automation và Test-Time Scaling  
> **Mục tiêu:** Phân tích chi tiết *technical method*, *điểm mạnh*, *điểm yếu* của từng nghiên cứu và thiết kế kiến trúc, lộ trình triển khai tối ưu cho hệ thống **DataMate (Zalo AI Challenge 2026)**.

---

## 1. Bối Cảnh & Ràng Buộc Kỹ Thuật của DataMate (ZAIC 2026)

Để đánh giá đúng tính khả thi của từng phương pháp nghiên cứu, mọi đề xuất phải đối chiếu trực tiếp với các ràng buộc cứng trong `docs/problem_contract-vi.md` và hạ tầng hiện có của dự án:

1. **Giới hạn tổng tham số $\le 15\text{B}$:** Tổng tham số của **toàn bộ** các mô hình cộng lại (LLM + Embedding + Reranker + Classifier). Với kiến trúc Mixture-of-Experts (MoE), BTC tính **tổng tham số toàn phần (sparse + router)**, không tính active parameters. Hiện dự án đã có `models/Vietnamese_Embedding_v2` (~0.56B tham số), do đó quỹ tham số còn lại cho LLM chính là khoảng **$\le 14\text{B}$**.
2. **Môi trường Offline hoàn toàn (`--net=none`):** Chạy độc lập trong Docker trên phần cứng **$2 \times \text{NVIDIA RTX 5090}$ (tổng 64 GB VRAM)**, 512 GB RAM. Giới hạn wall-clock time là **6 giờ** cho ~500 câu hỏi Private Test ($\approx 40$ giây/câu trung bình tối đa, tính cả thời gian load model và tiền xử lý).
3. **Metric phạt nặng — Penalized Accuracy (PA):**
   $$\text{PA} = \frac{1}{N} \sum_{i=1}^{N} s_i, \quad s_i \in \{+1 \text{ (đúng)},\ 0 \text{ (abstain)},\ -1 \text{ (sai)}\}$$
   Kỳ vọng toán học $\mathbb{E}[s] = 2 \cdot P(\text{đúng}) - 1 \implies$ hệ thống chỉ có lợi khi trả lời ở ngưỡng $P(\text{đúng}) > 0.50$. Ngoài ra, hệ thống phải phân biệt được `unanswerable` (được $+1$ điểm nếu nhận diện đúng) với `abstain` ($0$ điểm).
4. **Dữ liệu thực tế SMB Việt Nam & tính động:**
   - Dữ liệu đa nguồn (`.csv`, `.xlsx` nhiều sheet, `.sqlite`, lên tới ~300.000 dòng/doanh nghiệp), đã có tầng ingestion chuẩn hóa về một tệp SQLite riêng biệt `<business_id>.db` kèm bảng `calendar` và unified VIEWs (`src/zaic_2026_datamate/ingestion/`).
   - Chất lượng `README.md` không đồng đều (từ chi tiết đến gần như trống).
   - `rulebook.md` thay đổi theo từng split, tuyệt đối cấm hardcode quy tắc theo tập train hay theo `business_id`.
   - 82% câu hỏi tập train là `number` (62.80%) và `percent` (19.27%), yêu cầu khớp chính xác tuyệt đối (exact match / làm tròn 2 chữ số thập phân).

---

## 2. Phân Tích Chuyên Sâu 5 Công Trình Nghiên Cứu

### 2.1. ReToolSQL: Agentic Reinforcement Learning for Robust Text-to-SQL
- **Nguồn:** `arXiv:2608.27796` — Pratik Kakkar, Chandra Dhir, Ravi Shankar, Pareekshit Reddy Gaddam, Anup Shirgaonkar.
- **Bài toán giải quyết:** Khắc phục sự mong manh của mô hình Text-to-SQL một lượt (single-turn) bằng cách biến quá trình sinh SQL thành bài toán ra quyết định tuần tự nhiều lượt (**propose–verify–repair**) có sự dẫn dắt của phản hồi thực thi từ CSDL.

#### Technical Method
1. **Quy trình huấn luyện 2 giai đoạn ($\text{SFT} \rightarrow \text{RFT}$):**
   - **Giai đoạn 1 — Supervised Warm-Start (SFT):** Kết hợp 2 nguồn dữ liệu chuỗi suy luận: (i) *self-generated traces* từ các câu hỏi dễ mà mô hình tự giải đúng, và (ii) **privileged-teacher traces** cho các câu hỏi khó ("all-wrong" cases), trong đó mô hình được cấp quyền truy cập đặc quyền vào gold SQL để sinh ra lộ trình suy luận & gọi tool từng bước đã được kiểm chứng. Mục tiêu của SFT là mở rộng trần năng lực (`pass@k` coverage) trên các câu khó.
   - **Giai đoạn 2 — Agentic Reinforcement Fine-Tuning (RFT):** Khởi tạo từ checkpoint SFT và tối ưu bằng **GRPO (Group Relative Policy Optimization)**. Với mỗi câu hỏi, lấy mẫu song song một nhóm $G = 16$ trajectories đa lượt, tính advantage theo chuẩn hóa tương đối trong nhóm (không cần value network riêng). RFT chuyển hóa phần `pass@k` mở rộng ở SFT thành độ chính xác single-pass và khả năng tự sửa lỗi thực sự.
2. **Môi trường Sandbox & Bộ công cụ Read-Only:**
   - `sqlite_query`: Chỉ cho phép `SELECT` / `WITH`, trả về tên cột + mẫu dòng hoặc thông báo lỗi cấu trúc để agent tự sửa.
   - **Column Profiler:** Kiểm tra schema, kiểu dữ liệu và phân bố giá trị cột.
   - **BM25-based Value Searcher:** Tìm kiếm giá trị thực tế trong bảng/cột để giải quyết sự lệch pha giữa từ ngữ tự nhiên và mã/giá trị lưu trong DB.
3. **Hàm thưởng (Composite Reward):** Neo chủ yếu vào **Execution Accuracy (EX)** kết hợp các thành phần shaping về schema-linking và phạt các truy vấn thừa/vòng lặp vô hạn để tối ưu hiệu quả gọi tool.

#### Kết quả thực nghiệm nổi bật
- Áp dụng trên mô hình dense **Gemma 4 (31B)** đạt **~74.32% single-pass EX** và **~74.77% EX** khi kết hợp self-consistency trên BIRD-SQL, tiệm cận hoặc vượt các hệ thống proprietary lớn hơn nhiều lần.

#### Điểm mạnh
- Vòng lặp **propose–verify–repair** hoàn toàn khớp với bản chất dữ liệu bẩn, thiếu tài liệu của DataMate (không cần đoán mò tên cột/giá trị chuỗi tiếng Việt).
- Kỹ thuật **Privileged-Teacher SFT** là giải pháp cực tốt để khai thác 3.000 câu hỏi + đáp án của tập `train` DataMate tạo dữ liệu huấn luyện agent mà không cần viết tay gold SQL cho từng câu.
- Bộ 3 tool (`sqlite_query`, Column Profiler, BM25 Value Searcher) tốn **0 tham số** mô hình, chạy cực nhanh trên SQLite đã ingest.

#### Điểm yếu & Rủi ro với DataMate
- Mô hình gốc (Gemma 4 31B) **vượt trần 15B tham số** của ZAIC 2026; cần chuyển giao recipe sang mô hình $\le 14\text{B}$ (ví dụ 7B–14B hoặc 4B–8B).
- Huấn luyện GRPO với $G=16$ multi-turn trajectories tốn nhiều tài nguyên tính toán (compute) và thời gian thiết kế sandbox huấn luyện.
- Nguy cơ *over-exploration* (gọi quá nhiều lượt tool ở câu khó) có thể đẩy latency vượt ngưỡng trung bình ~40s/câu nếu không đặt giới hạn `max_turns` chặt chẽ.

---

### 2.2. Prime SeQueL (Amazon Prime Video CLUE)
- **Nguồn:** Notion technical post (`kaput-taxicab-252.notion.site/Prime-SeQueL-...`) và bảng xếp hạng BIRD Leaderboard (Single Trained Model Track) — nhóm **Amazon Prime Video CLUE**.
- *Lưu ý minh bạch nguồn:* Trang Notion gốc không được lập chỉ mục toàn văn công khai qua công cụ tìm kiếm; các thông số kỹ thuật dưới đây được tổng hợp từ thông tin đã xác thực trên BIRD Leaderboard và tài liệu đối chiếu công khai.

#### Technical Method
1. **Kiến trúc nền tảng:** Sử dụng mô hình **Mixture-of-Experts (MoE) cỡ 35B-A3B** (35 tỷ tổng tham số, 3 tỷ tham số kích hoạt mỗi token) được huấn luyện chuyên biệt cho bài toán Text-to-SQL đơn mô hình (Single Trained Model Track).
2. **Các trụ cột kỹ thuật cốt lõi cho BIRD:**
   - **Extractive Schema Linking:** Lọc nhiễu schema quy mô lớn, ánh xạ chính xác cụm từ ngôn ngữ tự nhiên mơ hồ sang bảng/cột/giá trị cụ thể.
   - **External Knowledge & Value Grounding:** Xử lý các điều kiện nghiệp vụ ẩn và điều kiện JOIN không có khóa ngoại tường minh.
   - **Text-to-Efficient-SQL Optimization:** Tối ưu cấu trúc truy vấn để vừa chính xác (EX) vừa tối ưu hiệu năng thực thi (VES — tránh subquery dư thừa, quét toàn bảng trên DB lớn).

#### Kết quả thực nghiệm nổi bật
- Xếp nhóm dẫn đầu toàn cầu trên BIRD Leaderboard (Single Trained Model Track) với **~75.95% – 77.81% EX**.

#### Điểm mạnh
- Chứng minh một mô hình đơn (không cần pipeline đa-agent cồng kềnh) với active parameters nhỏ (3B) vẫn đạt tốc độ suy luận rất cao và độ chính xác SOTA khi được train bài bản về schema linking + efficient SQL.
- Tư duy tối ưu **Efficient SQL** rất hữu ích cho DataMate vì một số doanh nghiệp có bảng lên tới **300.000 dòng** (truy vấn kém hiệu quả trên SQLite có thể gây timeout hoặc kéo dài tổng thời gian chạy).

#### Điểm yếu & Rủi ro với DataMate
- **Không hợp lệ về tham số:** Kiến trúc 35B-A3B có tổng tham số 35B > 15B (luật DataMate tính *tổng tham số MoE*, không tính 3B active).
- Thiếu tài liệu công khai đầy đủ về bộ dữ liệu huấn luyện và mã nguồn chi tiết của nội bộ Amazon, khó tái lập 1-1.

---

### 2.3. Google Cloud: "How to get Gemini to deeply understand your database"
- **Nguồn:** Google Cloud Blog (`cloud.google.com/blog/products/databases/how-to-get-gemini-to-deeply-understand-your-database`).

#### Technical Method
Google trình bày công thức 3 bước (3-stage recipe) từng đưa Gemini (Gemini 2.5 Pro) lên nhóm dẫn đầu BIRD Leaderboard (76%–80%+ EX trên Single Trained Model Track), kết hợp với thực hành triển khai thực tế:

1. **Bước 1 — Data Filtering nghiêm ngặt (Clean Foundation):**
   - **Execution-Based Validation:** Thực thi toàn bộ cặp câu hỏi–SQL trên sandbox để loại bỏ truy vấn lỗi cú pháp, lỗi runtime hoặc trả về tập kết quả rỗng/sai.
   - **Multi-LLM Semantic Validation:** Dùng nhiều LLM judge đánh giá xem SQL có thực sự trả lời đúng ý định nghiệp vụ của câu hỏi hay chỉ vô tình chạy được.
2. **Bước 2 — Multitask Supervised Fine-Tuning (SFT):**
   - Không chỉ fine-tune trên tác vụ thuần Text-to-SQL mà huấn luyện đồng thời trên nhiều tác vụ bổ trợ: *query explanation*, *error self-correction*, *schema reasoning*, *Chain-of-Thought (CoT) planning* (giải thích lý do chọn bảng/cột/filter trước khi viết SQL).
3. **Bước 3 — Test-Time Scaling với Self-Consistency:**
   - Sinh đồng thời $N$ ứng viên SQL với `temperature > 0` (ví dụ $N = 5\text{–}10$).
   - Thực thi toàn bộ ứng viên trên read-only sandbox, **gom cụm (cluster) theo tập kết quả thực thi thực tế**, và chọn truy vấn đại diện từ cụm có **đồng thuận lớn nhất (majority voting)**.
4. **Tối ưu Production:** Bổ sung metadata mô tả chi tiết, cung cấp few-shot examples chuẩn hóa cho các công thức nghiệp vụ đặc thù.

#### Điểm mạnh
- **Execution-Based Self-Consistency Voting** là kỹ thuật mang lại giá trị **trực tiếp và lớn nhất** cho metric **Penalized Accuracy (+1 / 0 / -1)** của DataMate:
  - Không chỉ tăng độ chính xác nhờ hội tụ nhiều nhánh suy luận khác nhau, mà tỷ lệ đồng thuận $\frac{\max_c |C_c|}{N}$ còn là một **tín hiệu ước lượng độ tin cậy (confidence score)** tự nhiên để quyết định khi nào trả lời và khi nào `abstain`.
- **Multitask SFT** giúp mô hình nhỏ hiểu sâu hơn cả khâu lập kế hoạch, tự sửa lỗi và giải thích, thay vì học vẹt ánh xạ câu hỏi → SQL.
- **Data Filtering 2 lớp (Execution + Semantic Judge)** cực kỳ hữu ích khi tự tổng hợp dữ liệu huấn luyện (synthetic traces) từ tập `train` 3.000 câu của DataMate.

#### Điểm yếu & Rủi ro với DataMate
- Phụ thuộc hệ sinh thái đóng của Google Cloud (Gemini Pro, Vertex AI Tuning API, BigQuery/AlloyDB AI operators) — **không thể dùng trực tiếp** do ràng buộc `--net=none` và giới hạn $\le 15\text{B}$.
- Chi phí suy luận tăng tuyến tính theo số lượng mẫu $N$ ở bước Self-Consistency; cần tối ưu batching song song trên $2 \times \text{RTX 5090}$ (với vLLM / prefix caching) để đảm bảo tốc độ.

---

### 2.4. Native mini on BIRD (`usenative.ai`)
- **Nguồn:** Native AI Blog (`usenative.ai/blog/native-mini-bird`).

#### Technical Method
1. **Mô hình siêu gọn 4B tham số (Dense):** Được thiết kế để triển khai cục bộ (on-premise/private) sát nguồn dữ liệu doanh nghiệp.
2. **Pure Data-Reasoning RL Agent:**
   - Thay vì thiết kế các pipeline kỹ thuật cồng kềnh gắn chặt với benchmark (BIRD-specific engineering) hay ép mô hình học thuộc cú pháp SQL tĩnh, Native mini được huấn luyện bằng **Reinforcement Learning (RL)** như một **agent suy luận dữ liệu thuần túy**.
   - **Data-Grounded vs. Syntax-Grounded:** Trong quá trình huấn luyện RL, agent buộc phải tự khám phá CSDL nhiều lượt, đối chiếu giả thuyết trực tiếp trên các dòng dữ liệu thô, kiểm chứng lại kết quả và sửa sai trước khi kết luận.

#### Kết quả thực nghiệm nổi bật
- **76.86% EX trên tập ẩn (hidden test set) của BIRD** — xếp hạng #3 toàn đội trên bảng xếp hạng Single Trained Model Track (chỉ sau Google và JPMorganChase, vượt nhiều đội dùng mô hình lớn gấp ~8 lần).
- **96.53% trên Spider 2.0** (#1).
- Tốc độ suy luận đạt tới **~2.000 tokens/giây trên H100**, dễ dàng chạy song song nhiều môi trường agent cùng lúc.

#### Điểm mạnh
- **Bằng chứng thực nghiệm mạnh mẽ nhất cho ràng buộc $\le 15\text{B}$ của DataMate:** Một mô hình chỉ **4B tham số** hoàn toàn có thể đạt đẳng cấp SOTA thế giới nếu được huấn luyện đúng theo hướng *RL Data-Reasoning Agent*.
- Cực kỳ lợi thế về tốc độ trên $2 \times \text{RTX 5090}$: cho phép chạy **multi-turn agent + self-consistency ($N=5\text{–}8$)** mà vẫn dư dả ngân sách thời gian 6 giờ, thậm chí còn giữ lợi thế ở tiêu chí phụ xếp hạng (wall-clock time thấp hơn).
- Tính khái quát hóa (generalization) rất cao trên các CSDL chưa từng thấy — giải quyết trực tiếp bài toán **Private Test có loại hình kinh doanh mới** của DataMate.

#### Điểm yếu & Rủi ro với DataMate
- Trọng số/recipe RL chi tiết của Native mini là tài sản nghiên cứu của Native AI; nếu không có trọng số công khai trước mốc `01/10/2026` hoặc mô hình gốc yếu tiếng Việt, đội ngũ không thể dùng trực tiếp mà phải học theo triết lý huấn luyện trên mô hình nền mở mạnh tiếng Việt (như Qwen2.5/Qwen3 4B–14B).
- Mô hình 4B có dung lượng tri thức thế giới (world knowledge) nhỏ hơn mô hình 14B, dễ gặp khó khăn với khẩu ngữ tiếng Việt không dấu, viết tắt ngành hàng Việt Nam nếu không được bổ sung metadata tốt và SFT tiếng Việt.

---

### 2.5. Automatic Metadata Extraction for Text-to-SQL
- **Nguồn:** `arXiv:2505.19988` — Vladislav Shkapenyuk, Divesh Srivastava, Theodore Johnson, Parisa Ghane (AT&T Chief Data Office).

#### Technical Method
Nghiên cứu chỉ ra nút thắt cổ chai lớn nhất của Text-to-SQL thực tế không nằm ở năng lực suy luận của LLM mà ở **thiếu hụt metadata sạch và ngữ nghĩa ẩn trong CSDL công nghiệp**. Hệ thống tự động trích xuất metadata qua 3 cơ chế:

1. **Database Profiling toàn diện:**
   - **Thống kê cơ bản:** Số dòng (`row count`), tỷ lệ `NULL`, lực lượng phân biệt (`cardinality` / distinct count), khoảng giá trị `min`/`max`.
   - **Value Shape & Patterns:** Độ dài chuỗi, kiểu ký tự, tiền tố phổ biến, biểu thức cấu trúc/regex (ví dụ nhận diện cột ngày có format `DD/MM/YYYY` hay `YYYY-MM-DD`, hay cột chứa mã sản phẩm `SP####`).
   - **Frequency Distributions:** Top-$k$ giá trị xuất hiện nhiều nhất và tần suất (cực kỳ quan trọng để bắt các trạng thái đơn hàng như `"Hủy"`, `"Hoàn trả"`, `"Hoàn thành"`, hoặc giá trị mặc định).
   - **Set Resemblance bằng MinHash & LSH:** Tính xấp xỉ độ tương đồng Jaccard giữa tập giá trị của các cặp cột mà không cần cross-join nặng nề $\implies$ **tự động phát hiện khóa ngoại ẩn (implicit foreign keys) và đường JOIN hợp lệ** giữa các bảng từ file CSV/Excel rời rạc.
2. **Query Log Analysis:** Phân tích lịch sử truy vấn (nếu có) để suy luận các đường JOIN và bộ lọc nghiệp vụ thường dùng.
3. **LLM-Based Summarization & Focused Schema:**
   - Chuyển thống kê thô $\rightarrow$ **Mechanistic Description** (mô tả cấu trúc tự động bằng rule).
   - Dùng LLM sinh **Short Summary** (ngữ nghĩa ngắn gọn) và **Long Summary** (chi tiết format, giá trị mẫu, ngoại lệ) để tạo tầng ngữ nghĩa.
   - Đưa qua bước **Schema Linking** để chỉ bơm phần metadata liên quan vào prompt, tránh phình context window.

#### Kết quả thực nghiệm nổi bật (BIRD MiniDev, GPT-4o, không fine-tune)
| Cấu hình Metadata | Execution Accuracy (EX) | Chênh lệch so với Baseline |
| :--- | :---: | :---: |
| Không có Metadata (Baseline) | 49.8% | — |
| Metadata thủ công của BIRD (Human) | 59.6% | +9.8% |
| **Auto Profiling Metadata Only** | **61.2%** | **+11.4%** |
| **Fused Metadata (Human + Auto Profiling)** | **63.2%** | **+13.4%** |

- Từng đạt **#1 BIRD Leaderboard** nhiều đợt liên tiếp (09/2024, 11/2024, 03/2025) chỉ nhờ kết hợp Auto Profiling với GPT-4o (không cần fine-tune).

#### Điểm mạnh
- **Tác động tức thì, ROI cao nhất, 100% data-agnostic (không data leakage):** Tự động hóa hoàn toàn từ dữ liệu runtime trong `<business_id>.db`.
- Giải quyết triệt để điểm đau lớn nhất của DataMate: `README.md` sơ sài/trống, file CSV/Excel không có khai báo `FOREIGN KEY`, cột ngày tháng/trạng thái đơn hàng không đồng nhất giữa các doanh nghiệp.
- **Fused Metadata** (kết hợp `README.md` gốc + Auto Profiling) được chứng minh mạnh hơn cả tài liệu do con người viết.

#### Điểm yếu & Rủi ro với DataMate
- DataMate không có **Query Logs** lịch sử ở tập test, nên chỉ áp dụng được trụ cột 1 (DB Profiling + MinHash) và trụ cột 3 (Mechanistic/LLM Summary).
- Nếu gọi LLM để tóm tắt mọi cột cho mọi bảng có thể tốn thời gian khởi động; cần ưu tiên **Mechanistic Profiling bằng SQL/Polars thuần** (chạy trong vài trăm mili-giây/doanh nghiệp) và chỉ dùng LLM tóm tắt ở cấp bảng/nhóm cột mơ hồ nếu ngân sách thời gian cho phép.

---

## 3. Bảng So Sánh Tổng Hợp Đối Chiếu với DataMate

| Tiêu chí | ReToolSQL (`2608.27796`) | Prime SeQueL (Amazon) | Google Cloud Gemini | Native mini (`usenative.ai`) | Auto Metadata (`2505.19988`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Trọng tâm kỹ thuật** | SFT (Privileged) + GRPO Multi-turn Tool Agent | MoE 35B-A3B, Schema Linking, Efficient SQL | Data Filtering + Multitask SFT + Execution Self-Consistency | 4B Dense Pure Data-Reasoning RL Agent | DB Profiling + MinHash LSH + Fused Metadata |
| **Quy mô mô hình** | 31B Dense (Gemma 4) | 35B-A3B MoE | Proprietary (Gemini 2.5 Pro) | **4B Dense** | Model-agnostic (0B cho profiler) |
| **Tương thích luật $\le 15\text{B}$ & Offline** | Cần hạ scale về $\le 14\text{B}$ | Không hợp lệ (MoE 35B > 15B) | Không hợp lệ (Cloud API), nhưng **recipe áp dụng được** | **Rất cao** (4B dư quỹ cho Embedding/Ensemble) | **100% tương thích** |
| **Xử lý `README.md` thiếu & dữ liệu bẩn** | Tốt (nhờ Profiler + BM25 tool) | Khá | Trung bình (phụ thuộc metadata đầu vào) | Rất tốt (tự khám phá data) | **Xuất sắc** (giải quyết tận gốc) |
| **Hỗ trợ Metric PA (+1 / 0 / -1)** | Cao (tự sửa lỗi giảm sai) | Trung bình | **Xuất sắc** (Execution Clustering làm confidence gate) | Cao (giảm hallucination) | Gián tiếp (giảm lỗi schema/format) |
| **Độ khó & Chi phí triển khai** | Cao (GRPO multi-turn) | Không mở công khai | Trung bình (SFT + Voting dễ làm) | Cao (RL environment) | **Thấp — Triển khai ngay** |

---

## 4. Phương Án & Kiến Trúc Đề Xuất Cho DataMate

Không một bài báo đơn lẻ nào giải quyết trọn vẹn bài toán DataMate (vì DataMate kết hợp đồng thời: *ràng buộc $\le 15\text{B}$ offline*, *tiếng Việt SMB*, *`rulebook.md` động*, *dữ liệu thiếu FK/README*, và *metric phạt $-1$*). Hướng đi tối ưu là **Kiến trúc lai 5 tầng**, kết hợp điểm mạnh bổ trợ của cả 5 nghiên cứu trên nền tầng ingestion SQLite hiện có (`src/zaic_2026_datamate/ingestion/`).

### 4.1. Kiến Trúc Hệ Thống 5 Tầng

```mermaid
flowchart TD
    A["Dữ liệu thô Business (CSV/XLSX/SQLite) + calendar.csv"] --> B["Tầng 1: SQLite Ingestion (đã có) + Auto DB Profiler & MinHash LSH"]
    R["README.md + rulebook.md (động theo split)"] --> C["Fused Semantic Context & BM25 Value Index"]
    B --> C
    Q["Câu hỏi tiếng Việt + as_of_date"] --> D["Tầng 2: Dynamic Schema & Rulebook Linking (Embedding + BM25)"]
    C --> D
    D --> E["Tầng 3: Multi-Turn Propose-Verify-Repair Agent (LLM <= 14B)"]
    E <--> T["Sandbox Tools: sqlite_query | column_profiler | bm25_search | python_calc"]
    E --> F["Tầng 4: Execution-Based Self-Consistency (K rollouts) & Calibrated Abstain Gate"]
    F -->|"Đủ tự tin (P > threshold)"| G["Hậu xử lý định dạng chuẩn (NFC, rounding, ISO date) -> submission.jsonl"]
    F -->|"Rủi ro cao (P <= threshold)"| H["Chủ động trả về abstain (0 điểm)"]
```

#### Tầng 1: Automated Metadata Profiling & Fused Context (kế thừa AT&T `2505.19988`)
Chạy **1 lần duy nhất cho mỗi `business_id`** ngay sau `ingest_business()` (với 10–20 doanh nghiệp ở Private Test, chỉ mất tổng cộng vài chục giây):
- **SQL/Polars Mechanistic Profiler:** Với mỗi bảng/cột trong `<business_id>.db`, tự động trích xuất: `row_count`, `null_rate`, `distinct_count`, `min/max`, `top_k_values` (đặc biệt cho các cột categorical có cardinality $\le 30$ như trạng thái đơn hàng, kênh bán, phương thức thanh toán), và `value_shape` (phát hiện định dạng ngày tháng, chuỗi số, mã sản phẩm).
- **MinHash / Value-Overlap Implicit Join Detector:** So sánh tập giá trị phân biệt giữa các cột dạng ID/mã (hoặc chuỗi có cardinality cao) giữa các bảng để suy luận các cặp khóa JOIN tiềm năng (ví dụ `orders.ma_sp <-> products.product_code`) khi không có khai báo `FOREIGN KEY`.
- **Fused Context:** Gộp (fuse) bản profile tự động với nội dung `README.md` gốc của doanh nghiệp (nếu có). Điều này đảm bảo kể cả doanh nghiệp có `README.md` trống rỗng, Agent vẫn nhìn thấy toàn bộ cấu trúc, định dạng ngày và các giá trị phân loại thực tế.

#### Tầng 2: Phân Bổ Ngân Sách Tham Số $\le 15\text{B}$ (kế thừa Native mini & ReToolSQL)
Với giới hạn cứng $\le 15\text{B}$ (tính cả embedding) và $2 \times \text{RTX 5090}$ (64 GB VRAM):
- **Phương án A (Khuyến nghị chính — Cân bằng trí thông minh tiếng Việt & tốc độ):**
  - **1 LLM Dense cỡ 14B** (ví dụ nhóm Qwen2.5-14B / Qwen3-14B hoặc model mở tương đương mạnh cả tiếng Việt + SQL/Python, công bố trước `01/10/2026`), chạy lượng tử hóa FP8/AWQ trên vLLM với Tensor Parallelism = 2 hoặc 2 replica độc lập (1 replica/GPU) để tối đa hóa throughput.
  - **Embedding:** `Vietnamese_Embedding_v2` (~0.56B, đã có sẵn trong `models/`) cho semantic retrieval trên `rulebook.md`, `README.md` và cột/bảng.
  - **Value Search:** BM25 / SQLite FTS5 (**0B tham số**).
  - **Tổng tham số:** $\approx 14.56\text{B} \le 15\text{B}$ (an toàn tuyệt đối, cần kiểm đếm chính xác từ `config.json` của từng model trước khi chốt).
- **Phương án B (Dự phòng tốc độ cao / Multi-rollout sâu — lấy cảm hứng từ Native mini 4B):**
  - **1 LLM Dense cỡ 4B–8B** được huấn luyện chuyên sâu SFT + GRPO trên tập train DataMate + dữ liệu Text-to-SQL mở. Tốc độ suy luận gấp 2–3× so với 14B, cho phép chạy số lượt rollout Self-Consistency lớn hơn ($K = 8\text{–}12$) trong cùng quỹ thời gian 6 giờ.

#### Tầng 3: Multi-Turn Propose–Verify–Repair Agent Loop (kế thừa ReToolSQL & Native mini)
Thay vì ép LLM viết một câu SQL duy nhất ngay lập tức, cho Agent hoạt động trong vòng lặp tối đa $T_{\max} = 5\text{–}6$ lượt với bộ tool read-only:
1. `sqlite_query(sql)`: Chỉ cho phép `SELECT`/`WITH`, giới hạn số dòng trả về (ví dụ 50 dòng) + timeout (ví dụ 5s/query) để tránh treo trên bảng 300K dòng. Trả về lỗi SQLite nguyên bản để Agent tự sửa.
2. `inspect_column(table, col)`: Xem nhanh phân bố top-$k$ giá trị, mẫu dữ liệu, kiểm tra xem cột có chứa `NULL` hay định dạng ngày hỗn hợp không.
3. `search_values(query, table=None)`: Tìm kiếm BM25 / fuzzy (hỗ trợ cả tiếng Việt có dấu và không dấu!) để ánh xạ chính xác thực thể trong câu hỏi khẩu ngữ (ví dụ `"xi mang ha tien"`, `"sting dau"`) sang giá trị chính xác trong DB.
4. `python_eval(code)` *(mở rộng đặc thù cho DataMate)*: Thực thi Python/Polars đọc kết quả trung gian từ SQLite để xử lý các phép tính cực khó viết bằng SQLite thuần — đặc biệt là **giá vốn bình quân gia quyền theo lô nhập hàng**, xử lý lịch âm–dương phức tạp, làm tròn chính xác 2 chữ số thập phân cho `percent`, và định dạng `list`/`table`.

#### Tầng 4: Execution-Based Self-Consistency & Calibrated Abstain Gate (kế thừa Google Cloud Blog)
Đây là thành phần **quyết định thứ hạng Leaderboard** dưới metric **Penalized Accuracy (+1 / 0 / -1)**:
1. **Multi-Trajectory Sampling:** Với mỗi câu hỏi, chạy song song $K$ nhánh agent độc lập (ví dụ $K = 5$ với model 14B, hoặc $K = 7\text{–}9$ với model 4B–8B ở `temperature = 0.4–0.6`, có thể đa dạng hóa bằng prompt hướng dẫn hoặc thứ tự cột).
2. **Normalized Execution Clustering:** Chuẩn hóa kết quả cuối cùng của từng nhánh theo đúng quy tắc so khớp trong hợp đồng bài toán (Unicode NFC + lowercase cho `string`, làm tròn 2 chữ số cho `percent`, set-of-rows cho `table`), sau đó gom cụm các nhánh có cùng kết quả (bao gồm cả cụm `unanswerable`).
3. **Calibrated Abstain Gate:**
   - Gọi $r = \frac{|C_{\max}|}{K}$ là tỷ lệ đồng thuận của cụm lớn nhất, kết hợp các đặc trưng phụ (số nhánh gặp lỗi runtime, câu hỏi có nằm trong nhóm `unanswerable` hay không, độ phức tạp truy vấn).
   - Huấn luyện/hiệu chỉnh (calibrate) ngưỡng quyết định $\tau$ (theo từng `type` câu hỏi) trên tập validation tách theo `business_id` sao cho **chỉ trả lời khi xác suất đúng thực nghiệm $P(\text{đúng} \mid r, \text{features}) > 0.50$**.
   - Nếu không đạt ngưỡng $\tau$: trả về `{"type": "abstain"}` (0 điểm thay vì rủi ro $-1$ điểm).
   - **Xử lý riêng `unanswerable`:** Yêu cầu Agent xác minh tường minh thiếu cột/bảng cần thiết (dựa trên Auto Profiler & `README.md`) trước khi kết luận `unanswerable`, tránh nhầm lẫn giữa "query sai ra rỗng" với "dữ liệu không đủ thông tin".

#### Tầng 5: Chiến Lược Huấn Luyện 2 Giai Đoạn trên Tập Train DataMate (kế thừa ReToolSQL + Google Cloud)
Tập `train` có **30 doanh nghiệp (~3.000 câu hỏi + `answers.jsonl`)** — nguồn tài nguyên cực quý nếu khai thác đúng cách mà **không gây data leakage**:
1. **Chia Train / Validation nghiêm ngặt theo `business_id`:** Ví dụ 24 doanh nghiệp Train / 6 doanh nghiệp Val (cân bằng giữa nhóm 40 câu và nhóm 118–119 câu, đảm bảo tập Val có đủ `unanswerable`, `table`, `boolean`, và các ngành hàng khác nhau). Tuyệt đối không split ngẫu nhiên theo câu hỏi.
2. **Bước 1 — Data Generation & Filtering (Google Cloud + ReToolSQL):**
   - Dùng một mô hình teacher mạnh (chỉ dùng trong giai đoạn tạo dữ liệu offline ở bước train nếu hợp lệ theo luật, hoặc self-sampling từ chính mô hình base 14B) để sinh multi-turn trajectories trên 24 doanh nghiệp Train.
   - Với các câu khó ("all-wrong"), áp dụng **Privileged-Teacher Trace Generation**: đưa đáp án chuẩn (`answers.jsonl`) vào prompt tạo trace để sinh lộ trình lập luận & gọi tool từng bước hợp lý, sau đó **bắt buộc thực thi lại** (execution-based validation) để đảm bảo code/SQL thực sự chạy ra đúng đáp án mà không hardcode số.
   - Kết hợp **Multitask SFT**: ngoài quỹ đạo agent giải câu hỏi, thêm các mẫu huấn luyện về *tự sửa lỗi SQLite*, *đọc & trích xuất công thức từ `rulebook.md` động*, và *nhận diện câu hỏi `unanswerable`*.
3. **Bước 2 — Agentic GRPO Fine-Tuning (ReToolSQL + Native mini):**
   - Khởi tạo từ checkpoint SFT và huấn luyện GRPO ($G = 8\text{–}16$) với hàm thưởng bám sát bài toán DataMate:
     - $+1.0$: Khớp chính xác đáp án (theo đúng bộ chấm điểm chuẩn của từng `type`, kể cả `unanswerable`).
     - $+0.1$: Format JSON đúng chuẩn & SQL thực thi không lỗi (shaping reward nhẹ ở giai đoạn đầu).
     - $-0.5$ đến $-1.0$: Trả lời sai giá trị (đặc biệt phạt nặng nếu trả lời số liệu cho câu `unanswerable`).
     - Phạt nhẹ theo số lượt tool vượt mức cần thiết để rèn tính gọn nhẹ cho inference.

---

## 5. Lộ Trình Triển Khai Đề Xuất (3 Giai Đoạn)

| Giai đoạn | Mục tiêu & Hạng mục công việc | Thành phần kế thừa từ nghiên cứu | Kết quả kỳ vọng |
| :--- | :--- | :--- | :--- |
| **Phase 1: High-ROI Baseline (Không cần train)** | 1. Xây dựng module **Auto DB Profiler + MinHash Implicit Join + Fused Context** nối thẳng vào `ingest_business()`.<br>2. Xây dựng **Multi-turn Agent Loop** (4 tools: `sqlite_query`, `inspect_column`, `search_values` BM25 không dấu/có dấu, `python_eval`) chạy trên base model $\le 14\text{B}$ + `vLLM`.<br>3. Tích hợp **Execution Self-Consistency ($K=5$)** + **Abstain Gate** hiệu chỉnh trên 6 business Val.<br>4. Đảm bảo stream & flush `submission.jsonl` + log đầy đủ + tính tái lập ($\Delta \text{PA} \le 0.03$). | AT&T `2505.19988` + ReToolSQL (tools) + Google Cloud (Self-Consistency) | Có ngay pipeline end-to-end mạnh, chạy ổn định offline, đo được PA baseline chính xác trên Val và nộp thử Public Test. |
| **Phase 2: Multitask SFT & Privileged Traces** | 1. Sinh tập trajectories chuẩn hóa trên 24 business Train (kết hợp self-generated + privileged traces cho câu khó + execution filtering).<br>2. Fine-tune (LoRA/Full SFT) mô hình nền $\le 14\text{B}$ (hoặc so sánh 8B vs 14B) trên tác vụ đa mục tiêu: Agent SQL/Python + Rulebook adherence + Error repair + `unanswerable`.<br>3. Hiệu chỉnh lại ngưỡng Abstain Gate trên Val. | ReToolSQL (Stage 1) + Google Cloud (Data Filtering + Multitask SFT) | Tăng mạnh `pass@k` và độ tuân thủ `rulebook.md` động, giảm rõ rệt lỗi cú pháp và lỗi format tiếng Việt. |
| **Phase 3: Agentic GRPO & Tối ưu Hệ thống** | 1. Chạy **Agentic GRPO** từ checkpoint SFT với reward bám sát PA và độ gọn của trajectory.<br>2. Tối ưu tốc độ trên $2 \times \text{RTX 5090}$: prefix caching (cho `rulebook.md` + Fused Metadata của cùng `business_id` bằng cách **gom nhóm câu hỏi theo `business_id`** khi inference!), giới hạn query timeout, lượng tử hóa FP8/AWQ.<br>3. Kiểm thử stress-test toàn bộ Docker `--net=none` và kiểm tra độ lệch tái lập (reproducibility). | ReToolSQL (Stage 2 GRPO) + Native mini (Data-Reasoning RL) + Prime SeQueL (Efficient SQL) | Đẩy single-pass EX và consensus PA lên mức tối đa, đồng thời giữ tổng thời gian chạy dưới 2–3 giờ (dưới xa trần 6 giờ). |

> **Mẹo tối ưu cực lớn cho Phase 1–3 (Prefix Caching theo `business_id`):**  
> Vì 500 câu hỏi Private Test chỉ nằm trong 10–20 doanh nghiệp (~25–50 câu/doanh nghiệp), hãy **sắp xếp và xử lý các câu hỏi theo từng `business_id`**. Khi kết hợp với Automatic Prefix Caching của vLLM, toàn bộ phần prompt dài chứa `rulebook.md` + `README.md` + Fused Metadata của doanh nghiệp đó chỉ cần tính KV-cache **1 lần duy nhất**, giúp tăng tốc độ chạy Multi-turn Agent + Self-Consistency ($K=5\text{–}8$) lên nhiều lần mà không tốn thêm VRAM đáng kể.

---

## 6. Tài Liệu Tham Khảo

1. Kakkar, P., Dhir, C., Shankar, R., Gaddam, P. R., & Shirgaonkar, A. *ReToolSQL: Agentic Reinforcement Learning for Robust Text-to-SQL*. arXiv:2608.27796 (`https://arxiv.org/pdf/2608.27796`).
2. Amazon Prime Video CLUE Team. *Prime SeQueL* (`https://kaput-taxicab-252.notion.site/Prime-SeQueL-411b10b493c4803e926ded9803781122`) & BIRD-SQL Leaderboard (Single Trained Model Track).
3. Google Cloud Blog. *How to get Gemini to deeply understand your database* (`https://cloud.google.com/blog/products/databases/how-to-get-gemini-to-deeply-understand-your-database`).
4. Native AI. *Native mini on BIRD* (`https://usenative.ai/blog/native-mini-bird`).
5. Shkapenyuk, V., Srivastava, D., Johnson, T., & Ghane, P. (AT&T CDO). *Automatic Metadata Extraction for Text-to-SQL*. arXiv:2505.19988.

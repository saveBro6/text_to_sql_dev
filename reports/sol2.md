Tài liệu của đội **Fuho** (tác giả **Toan Doan** – Deakin Applied Artificial Intelligence Initiative, Đại học Deakin, Úc) tại cuộc thi **Zalo Challenge 2026** trình bày một hệ thống hỏi đáp dữ liệu kinh doanh lộn xộn cho doanh nghiệp nhỏ Việt Nam theo triết lý **tổng quát hóa thay vì chuyên biệt hóa** (*generalize rather than specialize*). Giữ nguyên mô hình ngôn ngữ có sẵn **Ornith-1.5-9B** không tinh chỉnh lại, nhóm tập trung toàn lực vào hệ thống bao quanh (*harness*), tối ưu hóa tầng suy luận GPU và cơ chế bỏ phiếu linh hoạt theo thời gian (*anytime voting*) để tối đa hóa số lượt suy luận độc lập trong giới hạn 6 giờ.

---

## 1. Bài toán, ràng buộc và triết lý thiết kế

Hệ thống tiếp nhận dữ liệu thực tế từ nhiều doanh nghiệp nhỏ để trả về đáp án định lượng hoặc chủ động từ chối trả lời khi không chắc chắn:

* **Đầu vào (Input):** Các tệp bảng tính Excel và CSV của doanh nghiệp, bộ quy tắc tính toán (`rulebook`), và 500 câu hỏi tiếng Việt trải trên nhiều doanh nghiệp.
* **Đầu ra (Output):** Một con số (đáp án) hoặc chọn `abstain` (từ chối trả lời) cho từng câu hỏi.
* **Thang điểm (Penalized Accuracy – PA):** **+1** điểm nếu đúng, **-1** điểm nếu sai, **0** điểm nếu `abstain`, tính trung bình trên $N$ câu hỏi: $PA = \frac{1}{N}\sum_{i} s_i$.
* **Ràng buộc triển khai:** Đóng gói trong một Docker image chạy hoàn toàn ngoại tuyến (offline), sử dụng mô hình mở $\le 15\text{B}$ tham số, vận hành trong tối đa **6 giờ** trên **2× RTX 5090**.
* **Nguyên tắc cốt lõi:** Không huấn luyện lại mô hình do hạn chế thời gian lặp thử, không viết nhánh mã riêng theo từng doanh nghiệp hay mã hóa cứng `rulebook` vào logic; thay vào đó xây dựng bộ máy tổng quát giúp mô hình nhỏ suy luận hiệu quả trên dữ liệu chưa từng gặp.



---

## 2. Kiến trúc đường ống xử lý (Pipeline)

Mỗi câu hỏi đi qua 6 bước tuần tự trong đó chỉ bước chạy thử của tác tử mới sử dụng tài nguyên GPU, gồm các thành phần tự xây dựng, chỉnh sửa (fork) và hạ tầng thượng nguồn được vá lỗi:

1. **Dữ liệu doanh nghiệp (Business data):** Tiếp nhận các bảng tính thô và `rulebook`.
2. **Tiền xử lý (Preprocess – *tự xây dựng*):** Thực hiện **một lần cho mỗi doanh nghiệp**, chuyển đổi dữ liệu thành các bảng chuẩn hóa (`tables`) và tệp mô tả cấu trúc `catalog.md`.
3. **Lượt chạy của Agent (Agent attempt – *fork + tự xây dựng*):** Thực thi vòng lặp Codex (`Codex loop`) kết hợp nhân Python (`Python kernel`) để đọc dữ liệu và tính toán.
4. **Máy chủ mô hình (Model server – *upstream đã vá lỗi*):** Phục vụ mô hình **Ornith-1.5-9B** trên **SGLang** (2× RTX 5090, tối ưu lượng tử hóa **FP8** và giải mã phỏng đoán **DFlash2**), nhận prompt và trả về token cho agent.
5. **Bộ bỏ phiếu linh hoạt (Anytime voter – *tự xây dựng*):** Tổng hợp kết quả và gửi câu hỏi quay lại chạy thêm lượt (tối đa $\le 8$ lượt) cho đến khi đáp án hội tụ hoặc cạn ngân sách thời gian; tự động chuyển sang `abstain` nếu vẫn chưa đủ tin cậy.
6. **Xuất kết quả (Submission):** Ghi đáp án cuối cùng hoặc `abstain` cho từng câu hỏi.



---

## 3. Mô hình toán học và tư duy tối ưu hóa (Mental Model)

Dựa trên tinh thần kết hợp lý thuyết và thực hành (trích dẫn Donald E. Knuth), nhóm mô hình hóa toàn bộ bài toán theo hai trục: ngưỡng quyết định xác suất và ràng buộc ngân sách tính toán.

### Ngưỡng tối ưu cho quyết định Abstain

Nếu hệ thống tin rằng đáp án ứng viên cho câu hỏi $i$ đúng với xác suất $p_i$, giá trị kỳ vọng khi trả lời là $p_i - (1 - p_i) = 2p_i - 1$, dẫn đến chính sách tối ưu:

$$\mathbb{E}[PA] = \frac{1}{N} \sum_{i=1}^{N} \max(2p_i - 1, 0), \qquad \text{trả lời câu } i \iff p_i > \frac{1}{2}$$

Do đó, `abstain` là một quyết định tối ưu chứ không phải thất bại: một harness biết khi nào mình không chắc chắn có giá trị hơn một hệ thống chỉ nhỉnh hơn một chút về độ chính xác. Vì $p_i$ không thể quan sát trực tiếp, hệ thống ước lượng $p_i$ với chi phí thấp bằng cách cho mô hình giải cùng một câu hỏi nhiều lần độc lập.

### Bài toán phân bổ ngân sách token

Mỗi lượt thử cho câu hỏi $q$ là một quỹ đạo $\tau = (c_0, a_1, o_1, \dots, a_H)$ của mô hình $M$ dưới harness $h$ (quy định bộ tạo ngữ cảnh $C$, tập công cụ $T$ và luồng điều khiển). Với $n_q$ lượt độc lập và quy tắc chọn đáp án $g$, bài toán tối ưu có dạng:

$$J(h, g) = \mathbb{E}_q \left[ s\left(g(\tau^{(1)}, \dots, \tau^{(n_q)})\right) \right] \quad \text{với điều kiện} \quad \sum_q \sum_{k \le n_q} L(\tau^{(k)}) \le R \cdot T_{\text{budget}}$$

Trong đó $L$ là số token sinh ra, $R$ là thông lượng hiệu dụng ($\text{tok/s}$ theo thời gian thực), và $T_{\text{budget}}$ là 6 giờ trừ thời gian nạp mô hình cùng 10 phút dự phòng. Số lượt thử trung bình trên mỗi câu hỏi tuân theo hệ thức:

$$\bar{n} \approx \frac{R \cdot T_{\text{budget}}}{N \bar{L}}$$

Khi $T_{\text{budget}}$ và $N$ cố định, chiến lược của nhóm là **tăng mạnh $R$** (nhờ FP8, prefix cache, DFlash2) đồng thời **giảm $\bar{L}$** (nhờ tiền xử lý, Python kernel, Codex) để "mua" thêm nhiều lượt thử cho mỗi câu hỏi, rồi giao cho bộ bỏ phiếu $g$ lọc ra đáp án đáng tin cậy.

---

## 4. Tối ưu hóa Agent Harness và Tầng suy luận (Serving Stacks)

### Chỉnh sửa Codex CLI (Agents Harness)

Nhóm fork và tùy biến phiên bản viết bằng **Rust của Codex CLI** nhằm tối đa hóa độ gối đầu giữa CPU và GPU (*CPU-GPU overlap*) với ba cải tiến trọng tâm:

* **Quản lý ngân sách theo token thực tế:** Áp đặt giới hạn ngân sách cho cả phiên làm việc (*session budget*) lẫn từng lượt chạy (*rollout budget*), kèm cơ chế gửi tin nhắn hệ thống (`developer message`) trước khi kích hoạt nén ngữ cảnh tự động (*automatic compaction*).
* **Nén ngữ cảnh thân thiện với bộ nhớ đệm (Cache-friendly compaction) & Headless trimming:** Ở bản gốc (upstream), việc cắt bớt công cụ hoặc lịch sử cũ làm mất khớp tiền tố (*cache miss*), buộc máy chủ phải tính toán prefill lại toàn bộ. Phiên bản chỉnh sửa giữ nguyên phần tiền tố đã lưu đệm (`system`, `tools`, `history`) và thiết lập `tool_choice: none` để duy trì khớp tiền tố (*prefix hit*).
* **Hiệu quả đo đạc:** Tỷ lệ token prefill được phục vụ trực tiếp từ bộ nhớ đệm tăng vọt từ **31% lên 89%**.



### Tăng tốc suy luận GPU (Serving Stacks)

Để nâng thông lượng $R$, nhóm can thiệp sâu vào hai nút thắt lớn nhất của pha giải mã (*decode*) trên 2× RTX 5090:

| Kỹ thuật tối ưu | Cơ chế hoạt động | Kết quả thực nghiệm |
| --- | --- | --- |
| **FP8 GEMM qua cuBLAS** *(thay CUTLASS mặc định)* | Phép nhân ma trận FP8 chiếm **49–56%** thời gian GPU lúc decode. Hệ thống lượng tử hóa theo từng token $\hat{x} = \text{fp8}(x/s_x)$ với $s_x = \max\lvert x\rvert / 448$, chạy nhân gộp cuBLAS FP8 rồi áp hệ số tỷ lệ một lần duy nhất: $y_j \approx s_x s_{w,j}\sum_k \hat{x}_k \hat{w}_{jk}$. | Giữ nguyên đầu ra giống hệt nhau (*identical outputs*); tăng tốc decode **+28%** ở mức 8 phiên (từ ~2.000 lên gần 3.000 tok/s) và **+23%** ở mức 16 phiên (đạt **4.769 tok/s**). |
| **Speculative Decoding + DFlash2** | Thay vì chốt 1 token/lượt, dùng mô hình nháp $\gamma = 8$ token với xác suất chấp nhận mỗi token là $\alpha$, kỳ vọng số token được chốt mỗi lượt là $E[\tau] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$. Khởi tạo $f_{\text{DFlash2}}(\cdot; \theta_0) \equiv f_{\text{DFlash}}(\cdot)$. | Số token được chốt mỗi lượt mô hình mục tiêu tăng từ **1** (plain decode) $\rightarrow$ **4,24** (DFlash) $\rightarrow$ **4,64** (DFlash2); tốc độ decode tăng thêm **+4,5%** so với DFlash.

 |

---

## 5. Cơ chế bỏ phiếu linh hoạt (Anytime Voting) và kết quả

### Cơ sở xác suất của sự đồng thuận

Giả sử mỗi lượt thử có xác suất đúng là $p$ và xác suất hai lượt sai tình cờ ra cùng một kết quả là $\kappa$ (rất nhỏ do các con số tính sai hiếm khi trùng khớp chính xác). Khi có hai lượt đồng thuận, xác suất đúng hậu nghiệm là:

$$\Pr(\text{correct} \mid 2\text{ agree}) = \frac{p^2}{p^2 + (1 - p)^2 \kappa}$$

Ngay cả ở mức $p = 0,6$ và $\kappa = 0,2$, xác suất đúng khi hai lượt trùng khớp đã đạt **0,92**, vượt xa ngưỡng quyết định $0,5$.

### Quy tắc dừng, lập lịch và giá trị chẩn đoán

Hệ thống áp dụng chiến lược bỏ phiếu tuần tự kết hợp lập lịch thích ứng theo thời gian thực:

* **Bước đi ngẫu nhiên có biên dừng (SPRT-style Vote Walk):** Quá trình gom phiếu hoạt động tương tự kiểm định tỷ số xác suất tuần tự (SPRT) với biên đối xứng. Một câu hỏi dừng ngay khi đáp án dẫn đầu đạt **$\ge 2$ phiếu** và bỏ xa mọi đối thủ ít nhất **2 phiếu** (ví dụ dừng sớm ở tỉ số `2–0`).
* **Quy tắc nộp bài:** Nộp đáp án dẫn đầu nếu có **$\ge 2$ phiếu và không hòa**; chỉ chấp nhận một đáp án đơn lẻ (1 phiếu) nếu câu hỏi mới chạy tối đa **3 lượt**; các trường hợp còn lại chọn **`abstain`**.
* **Lập lịch Anytime (Anytime schedule):** Mọi câu hỏi đều được cấp lượt thử đầu tiên trước khi bất kỳ câu nào chạy lượt thứ hai, đồng thời tệp kết quả (`submission file`) được ghi đè cập nhật sau mỗi lượt để hệ thống có thể dừng an toàn tại bất kỳ thời điểm hết giờ nào.
* **Phân bố số lượt thử trên 500 câu hỏi:** Phần lớn hội tụ ngay ở **2 lượt** (**262 câu**); số còn lại phân bổ ở 1 lượt (43 câu, có ghi nhận bị ảnh hưởng bởi lỗi tiền xử lý), 3 lượt (45), 4 lượt (42), 5 lượt (42), 6 lượt (21), 7 lượt (20) và 8 lượt (25).
* **Tác động của việc truy vết bất đồng lên điểm số:** Các câu hỏi có phiếu bầu chia rẽ thường chỉ điểm chính xác nơi dữ liệu chứa "bẫy". Việc truy ngược các trường hợp bất đồng này để vá lỗi ở khâu tiền xử lý đã giúp điểm **Public PA** của đội tăng từ **0,478 lên 0,651**.



---

## 6. Hệ sinh thái công nghệ và tài liệu tham chiếu

Giải pháp kế thừa và kết hợp nhiều nền tảng mở hiện đại trong lĩnh vực suy luận LLM và phân tích dữ liệu:

* **Suy luận & Tăng tốc LLM:** SGLang cùng bộ nhớ đệm phân tầng HiCache, giải mã phỏng đoán (Speculative Decoding / Speculative Sampling), DFlash / DFlash2, SpecForge, MARLIN, định dạng FP8, Gated Delta Networks, Multi-token Prediction và các thư viện nhân ma trận NVIDIA cuBLAS / CUTLASS.
* **Suy luận tác tử & Thống kê:** Self-Consistency, Kiểm định tỷ số xác suất tuần tự (SPRT của Abraham Wald), giao thức ngữ cảnh mô hình (Model Context Protocol – MCP).
* **Thực thi dữ liệu an toàn:** Cơ sở dữ liệu phân tích nhúng **DuckDB** và công cụ cô lập tiến trình không đặc quyền **bubblewrap**.
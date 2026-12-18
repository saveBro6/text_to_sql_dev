Tài liệu **“Better Harness, Not More Training: An Agent for Messy Small-Business Data”** của tác giả Nguyễn Thế Minh Đức (đội DUCNTM) trình bày giải pháp đạt điểm Penalized Accuracy **0,879** trên tập kiểm thử công khai (Public Test) tại cuộc thi **Zalo AI Challenge 2026 – hạng mục DataMate**. Luận điểm trung tâm của giải pháp là với các mô hình ngôn ngữ cỡ nhỏ ($\le 15\text{B}$ tham số), việc xây dựng hệ thống bao quanh (*harness*) — gồm tiền xử lý dữ liệu, công cụ, sandbox và cơ chế bỏ phiếu — mang lại hiệu quả vượt trội hơn nhiều so với việc tinh chỉnh (*fine-tuning*) mô hình.

---

## 1. Mô tả bài toán và ràng buộc

Giải pháp xử lý bài toán hỏi đáp dữ liệu kinh doanh thực tế của các cửa hàng nhỏ lẻ tại Việt Nam với các đặc điểm sau:

* **Đầu vào (Input):** 1–23 tệp dữ liệu lộn xộn của một cửa hàng (`xlsx`, `csv`, `sqlite` xuất từ máy POS hoặc sổ ghi tay) kèm tệp `README`; một câu hỏi tiếng Việt đời thường (thường không dấu, viết tắt, sai chính tả); mốc thời gian “hôm nay” (`as_of_date`); và bộ quy tắc nghiệp vụ (`rulebook`).
* **Đầu ra (Output):** Câu trả lời theo đúng kiểu dữ liệu yêu cầu (`number`, `percent`, `string`, `date`, `boolean`, `list`, `table`), hoặc `unanswerable` (không thể trả lời), hoặc `abstain` (từ chối trả lời).
* **Thang điểm (Penalized Accuracy – PA):** **+1** nếu đúng cả giá trị lẫn kiểu dữ liệu, **0** nếu chọn `abstain`, và **-1** nếu sai.
* **Giới hạn hệ thống:** Mô hình tối đa 15B tham số, chạy hoàn toàn ngoại tuyến (offline), giải 500 câu hỏi trong tối đa 6 giờ trên 2× RTX 5090; kết quả khi ban tổ chức chạy lại Docker image phải khớp trong sai số $0,03$.
* **Quy mô dữ liệu:** Tập huấn luyện gồm 30 cửa hàng / 3.000 câu hỏi chuẩn; Public test gồm 14 cửa hàng / 1.000 câu hỏi; Private 1 gồm 14 cửa hàng / 500 câu hỏi; Private 2 (chung kết) gồm 17 cửa hàng / 500 câu hỏi.



Một số ví dụ câu hỏi nguyên văn và đáp án chuẩn trong tập huấn luyện:

| Câu hỏi (tập train, nguyên văn) | Đáp án chuẩn (Gold answer) |
| --- | --- |
| *thang 9/2025 cua hang co bnhiu % don bi huy* | `percent` `1.66` |
| *trong các tháng 11/2025, 12/2025 và 1/2026, cửa hàng có dthu cao nhất vào tháng nào* | `date` `"2025-12"` |
| *Ai là người lành nghề nhất trong số nhân viên?* | `unanswerable`

 |

---

## 2. Kiến trúc hệ thống 4 thành phần

Quy trình hoạt động chia thành ba giai đoạn: tiền xử lý **một lần cho mỗi cửa hàng** (lưu vào bộ nhớ đệm Cache), chạy vòng lặp Agent **cho từng câu hỏi** (tối đa 24 bước), và **bỏ phiếu ra quyết định** cuối cùng.

### 2.1. Lớp dữ liệu và cấu trúc (Data & Structure Layer)

Thành phần này tự động sửa lỗi dữ liệu thô và lập hồ sơ cấu trúc bảng trước khi mô hình tiếp cận:

* **Chuẩn hóa dữ liệu sổ sách thô (minh họa trên `train biz_117`):**
* **Tên khách hàng:** Chuẩn hóa biến thể như `"lẻ"` thành `"Khách lẻ"` (6.436 ô được gom chuẩn).
* **Ngày tháng:** Quy đổi các định dạng hỗn tạp (`"1/1"`, `"1 thg 1 2025"`, mã số ngày Excel `45658`) về chuẩn `2025-01-01`.
* **Tiền tệ:** Chuyển `"1tr440"`, `"600.000đ"`, `"35.000đ"` thành số nguyên (`1440000`, `600000`, `35000`).
* **Trạng thái đơn hàng:** Ánh xạ 9 cách ghi khác nhau (`"Thành công"`, `"Đã hoàn thành"`, `"đã lấy"`, v.v.) về đúng 4 nhãn chuẩn của `rulebook` (như `"hoàn thành"`).
* **Xử lý bảng:** Nhận diện dòng tiêu đề nằm ở dòng 2, gộp 17 sheet thành 1 bảng, loại bỏ 473 dòng trùng lặp và tự động điền giá trị từ trên xuống (`fill-down`) cho các ô để trống mang nghĩa "như trên" — giúp sửa doanh thu của `biz_121` từ `136.532.300` (sai) thành `257.202.500` (đúng).


* **Thẻ cấu trúc (Structure Card):** Đo đạc tự động và cung cấp trực tiếp cho mô hình thông tin về đơn vị mỗi dòng (ví dụ `biz_105`: bảng `sobanhang` có 137.983 dòng tương ứng từng sản phẩm trong 86.142 đơn hàng, cột tiền theo dòng là `Trị giá`). Do các cửa hàng ở tập public thường lặp lại tổng tiền đơn hàng trên từng dòng sản phẩm (trung bình 2,93 cột/cửa hàng so với 0,73 ở tập train), thẻ này ngăn lỗi cộng trùng (*double-counting*) và tạo bước nhảy điểm lớn nhất trong một lần cải tiến: PA (public, 1 lượt chạy) tăng từ **0,671 → 0,803** (+0,132).



### 2.2. Môi trường cô lập (Sandbox) và 9 công cụ

Mô hình tương tác với dữ liệu thông qua 9 công cụ được phân thành 3 nhóm chức năng:

* **Khám phá dữ liệu:** `get_business_context` (đọc README, bảng, cảnh báo, Structure Card), `list_tables`, `inspect_table` (xem cột, giá trị, xác định mức dòng/đơn), và `search_values` (dò tìm tên thực tế như `"bac siu"` → `"Bạc xỉu (M)"`).
* **Quy tắc & Thời gian:** `get_rules` (trích nguyên văn rulebook), `resolve_time_range` (quy đổi cụm từ như `"tuần rồi"` → `26/01–01/02` khi hôm nay là `05/02`), và `check_data_coverage` (phân biệt thiếu dữ liệu với doanh thu bằng 0).
* **Tính toán & Trả lời:** `execute_python` (chạy `pandas` trong sandbox) và `submit_answer` (kiểm tra kiểu dữ liệu, làm tròn *round half-up*).
* **Bảo mật đa lớp cho Sandbox:** Cô lập theo 3 tầng: Docker không mạng & thư mục `/data` chỉ đọc $\rightarrow$ tiến trình mới (fresh process), thư mục tạm rỗng & giới hạn thời gian $\rightarrow$ cấm `open`/`exec`, chỉ cho phép thư viện trong danh sách trắng và nạp bảng đã làm sạch qua `load_table()`.
* **Sửa lỗi ngầm của Pandas:** Phép lọc `time <= "2026-01-31"` trong pandas mặc định chỉ lấy đến mốc `00:00` của ngày cuối, làm rơi 53/1.813 hóa đơn ở `train biz_123`. Việc vá lỗi trực tiếp trong sandbox giúp số câu đúng trên 34 trường hợp bị ảnh hưởng tăng từ **5/34 lên 23/34** (chuyển 18 câu sai thành đúng, 0 câu bị suy giảm).



### 2.3. Vòng lặp tác tử (Agent Loop)

Hệ thống sử dụng mô hình **Gemma-4-12B-it** nguyên bản (bật chế độ *thinking*, `temperature = 1.0`, `top-p = 0.95`, `top-k = 64`) chạy theo chu trình suy luận $\rightarrow$ gọi công cụ $\rightarrow$ nối kết quả JSON (giới hạn 6k/12k ký tự) vào lịch sử.

* **Cơ chế bảo vệ (Guards):** Giới hạn tối đa 24 bước và 15 phút mỗi câu; tự nhắc nhở (*nudge*) nếu mô hình không gọi công cụ hoặc lặp bước; tự động `abstain` (0 điểm) nếu thất bại.
* **Thống kê thực tế (310 câu train, 2.808 lượt gọi tool):** `execute_python` chiếm 56,7% (lỗi 14%), `inspect_table` 11,6%, `get_business_context` 11,0%, `submit_answer` 11,0% (lỗi 1%), `resolve_time_range` 4,1%, `search_values` 3,2% (lỗi 7%), `get_rules` 3,2%, `list_tables` 1,1% (lỗi 28%), còn `check_data_coverage` không bao giờ được gọi.
* **Hành vi và ảnh hưởng của lỗi:** Các câu trả lời đúng trung bình chỉ cần 8,8 lượt gọi tool (sai: 10,5 lượt; bỏ qua: 18 lượt). Nếu gặp lỗi Python giữa chừng, độ chính xác giảm từ **92,1%** xuống còn **80,5%** dù có thử lại.
* **Minh họa luồng chạy thực tế (`biz_105`):** Với câu *"tỉ lệ huỷ đơn tháng 6/2025 là nhiêu %"*, agent trải qua 6 chặng (9 lượt gọi tool, 152 giây): đọc ngữ cảnh cửa hàng $\rightarrow$ tra Luật 1.9 (`cancelled / all`) $\rightarrow$ giải mã tháng 6/2025 $\rightarrow$ kiểm tra bảng đơn hàng $\rightarrow$ chạy Python tính `103 / 4.944` (4 lần chạy, 1 lần lỗi) $\rightarrow$ nộp `2.08%` trùng đáp án chuẩn.



### 2.4. Bỏ phiếu đa lượt (Multi-pass Voting)

Để đối phó với mức phạt -1 của thang đo PA, hệ thống chạy đa lượt độc lập:

* **Lượt 1 & 2 (seed độc lập):** Nếu 2 lượt trùng khớp (chiếm **89,7%** số câu hỏi), hệ thống nộp ngay kết quả với độ chính xác đạt **96,6%**.
* **Lượt 3 (phân xử mù – *blind tie-break*):** Nếu 2 lượt đầu bất đồng (**10,3%**), hệ thống chạy thêm lượt 3 độc lập (độ chính xác 82–90%). Nếu 2 trên 3 lượt khớp nhau thì nộp kết quả đó; nếu cả 3 khác nhau thì chọn **Abstain** (0 điểm), vì xác suất đúng của nhóm mâu thuẫn chỉ là 41% (thấp hơn ngưỡng hòa vốn 50%).
* **Ưu thế của chạy độc lập:** Dùng một mô hình "trọng tài" đọc cả 2 đáp án đầu để phán quyết cho điểm thấp hơn (**0,850** so với **0,868** trên public) vì trọng tài dễ bị thiên lệch theo một phía. Kiểm tra khả năng tái lập bằng lệnh của ban tổ chức cho kết quả khớp **24/24** câu giống hệt nhau.



---

## 3. Thực nghiệm, tinh chỉnh kỹ thuật và kết quả

### So sánh các mô hình (trên tập Held-out Train)

Quá trình thử nghiệm cho thấy việc chọn mô hình nền mạnh vượt xa việc fine-tune mô hình yếu hơn:

| Mô hình | Cấu hình thử nghiệm | Điểm PA (Held-out Train) | Mức tăng |
| --- | --- | --- | --- |
| **Qwen3-14B** | Mô hình gốc (base) | `-0,420` | — |
|  | + SFT từ dữ liệu giải của thầy 27B | `0,122` | `+0,542` |
| **Qwen3.5-9B** | Mô hình gốc (lấy luật qua tool) | `0,448` | — |
|  | + Đưa toàn bộ rulebook vào prompt | `0,608` | `+0,160` |
|  | + Chuẩn hóa trạng thái về 4 nhãn rulebook | `0,665` | `+0,057` |
| **Gemma-4-12B-it** | Mô hình gốc (base) | `0,777` | — |
| *(Được chọn)* | + Sửa định dạng đáp án (answer-format fix) | `0,819` | `+0,042` |
|  | + 3 lượt chạy, bỏ phiếu quá bán *(Final)* | **`0,840`** | `+0,021` |
|  | + RFT (tự huấn luyện trên câu đúng) *(Loại)* | `0,823` | Không tăng

 |

Các bài học rút ra từ thực nghiệm mô hình bao gồm:

* **SFT không giúp tổng quát hóa bố cục mới:** `Qwen3-14B` SFT tăng độ chính xác khi trả lời trên tập held-out train từ 25,7% lên 58,8% (chủ yếu học cách biết im lặng), nhưng trên public vẫn kẹt dưới `0,253` và phải huấn luyện lại mỗi khi sửa công cụ. Trong khi đó, `Gemma-4-12B-it` nguyên bản đạt ngay `0,560` ở lần nộp đầu tiên.
* **Tự huấn luyện (RFT) không có ích:** Khi mô hình đã đúng khoảng 90% trên tập train, các lỗi còn lại thuộc về khái niệm chưa gặp (voucher, trả góp, tên viết tắt) nên tự huấn luyện không cải thiện kết quả.
* **Đánh giá bằng điểm PA, không dựa vào loss:** Phiên bản SFT v2 có hàm mất mát (*loss*) thấp hơn nhưng điểm public rơi xuống `-0,184`.



### Các cải tiến kỹ thuật được giữ lại và loại bỏ

| Thay đổi kỹ thuật | Bằng chứng thực nghiệm | Quyết định |
| --- | --- | --- |
| `get_rules` trả đủ 90 quy tắc (thay vì 14) | 55,7% lượt gọi trước đó bị thiếu luật; mô hình thầy đúng 94,4% (đủ luật) so với 83,0% | Giữ lại (✓) |
| Chuẩn hóa trạng thái đơn về 4 nhãn rulebook | 8/8 câu bị ảnh hưởng khớp đáp án chuẩn; train PA tăng `0,608 → 0,665` | Giữ lại (✓) |
| Tăng giới hạn đầu ra tool dữ liệu `6k → 12k` ký tự | Khắc phục việc 52% lượt gọi `get_business_context` bị cắt cụt nội dung | Giữ lại (✓) |
| Sửa lỗi gọi tool bị hỏng khi có số âm | Khắc phục 10/2.000 lượt chạy bị mất đáp án; thêm +6 câu trả lời trên public | Giữ lại (✓) |
| Time parser v2 (hỗ trợ viết tắt tên tháng) | Giảm tỷ lệ từ chối từ 39% → 0% (không đổi điểm do mô hình đã tự lọc đúng 514/530 lượt) | Giữ lại (✓) |
| Working notes v7 (do agent kiểm toán đề xuất) | Giảm số câu đúng trên 308 câu train từ `281 → 267` (một câu mơ hồ biến 9 đáp án list thành table) | Loại bỏ (✗) |
| Cảnh báo khi phép `join` lặp dòng | Các câu trả lời bị lặp dòng do join chỉ sai 4,2% → gây nhiễu | Loại bỏ (✗) |
| Điền dòng tiếp nối cho sổ công nợ | Làm giảm điểm public từ `0,879 → 0,875` | Loại bỏ (✗)

 |

### Lộ trình điểm số và kết quả cuối trên Public Test

Diễn tiến điểm PA trên 1.000 câu hỏi Public Test qua các giai đoạn (từ 07/11 đến 16/11):

1. **Giai đoạn SFT `Qwen3-14B` (07–11/11):** SFT v1 (`-0,016`) $\rightarrow$ SFT v2 (`-0,184`) $\rightarrow$ 3-sample vote (`0,175`) $\rightarrow$ chỉ nhận khi 3/3 đồng thuận (`0,188`) $\rightarrow$ sửa dữ liệu (`0,253`).
2. **Đổi mô hình nền (12/11):** Chuyển sang `Gemma-4-12B-it` nguyên bản nhảy vọt **+0,307** lên **`0,560`**.
3. **Cải tiến Harness (13–15/11):** Sửa lỗi ngày (`0,596`) $\rightarrow$ bỏ phiếu 2 lượt (`0,638`) $\rightarrow$ rà soát harness (`0,671`) $\rightarrow$ bổ sung Structure Layer nhảy vọt **+0,132** lên **`0,803`**.
4. **Hoàn thiện Voting & bản cuối (16/11):** Pass 3 có đọc 2 lượt đầu (`0,850`) $\rightarrow$ Pass 3 chạy độc lập đạt **`0,868`** (+0,065 so với `0,803`) $\rightarrow$ phiên bản cuối **v6 final** đạt **`0,879`**.
5. **Chỉ số chung cuộc (v6 final):** Đạt **0,879 PA**, trả lời **971 / 1.000** câu hỏi (bỏ qua 29 câu) với độ chính xác khi trả lời đạt **95,3%** (đúng 925/971 câu).



---

## 4. Các kết luận cốt lõi

Bốn nguyên lý kỹ thuật quan trọng nhất được đúc kết từ toàn bộ dự án là:

* **Harness quan trọng hơn huấn luyện ở phân khúc $\le 15\text{B}$:** Một mô hình 12B nguyên bản vượt xa mô hình 14B đã fine-tune ngay lần đầu; mọi bước tiến điểm số sau đó đều đến từ mã nguồn và prompt bao quanh.
* **Tường minh hóa cấu trúc dữ liệu:** Cho mô hình biết chính xác cột tiền nào tính theo dòng và cột nào tính theo đơn mang lại bước nhảy điểm lớn nhất (`0,671 → 0,803`).
* **Xử lý lỗi ở tầng mô hình không quan sát được:** Giữ nguyên bộ 9 công cụ từ đầu và tập trung sửa lỗi ngầm trong sandbox cũng như khâu kiểm định đầu ra, vì cơ chế thử lại không thể khôi phục hoàn toàn độ chính xác sau khi gặp lỗi thực thi.
* **Biết thời điểm nên dừng lại:** Kết hợp chạy độc lập nhiều lượt với quyền `abstain` biến nhiễu ngẫu nhiên thành tín hiệu đánh giá độ tin cậy, tối ưu hóa điểm số dưới hình phạt -1.
# Báo cáo thống kê câu hỏi theo `type` và `business_id` (Train)

Nguồn dữ liệu: `dataset/train/answers.jsonl` và `dataset/train/questions.jsonl`
Tổng quan: **3.000 câu hỏi**, khớp 1-1 hoàn toàn theo `id`, gồm **30 `business_id`**.

## 1. Phân bố câu hỏi theo `type`

| Type | Số lượng | Tỷ lệ |
| :--- | ---: | ---: |
| `number` | 1.884 | 62,80% |
| `percent` | 578 | 19,27% |
| `list` | 193 | 6,43% |
| `date` | 145 | 4,83% |
| `string` | 88 | 2,93% |
| `unanswerable` | 70 | 2,33% |
| `boolean` | 23 | 0,77% |
| `table` | 19 | 0,63% |
| **Tổng** | **3.000** | **100,00%** |

## 2. Số lượng câu hỏi và phân bố `type` theo `business_id`

| `business_id` | Tổng | `number` | `percent` | `list` | `date` | `string` | `unanswerable` | `boolean` | `table` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `biz_101` | 40 | 34 | 0 | 0 | 4 | 2 | 0 | 0 | 0 |
| `biz_102` | 119 | 80 | 20 | 13 | 5 | 1 | 0 | 0 | 0 |
| `biz_103` | 119 | 59 | 31 | 7 | 5 | 2 | 12 | 3 | 0 |
| `biz_104` | 119 | 83 | 22 | 6 | 5 | 3 | 0 | 0 | 0 |
| `biz_105` | 119 | 67 | 25 | 12 | 3 | 5 | 5 | 2 | 0 |
| `biz_106` | 119 | 72 | 19 | 11 | 1 | 3 | 7 | 1 | 5 |
| `biz_107` | 40 | 35 | 0 | 0 | 4 | 1 | 0 | 0 | 0 |
| `biz_108` | 119 | 72 | 33 | 4 | 6 | 4 | 0 | 0 | 0 |
| `biz_109` | 118 | 75 | 18 | 13 | 3 | 3 | 2 | 2 | 2 |
| `biz_110` | 40 | 35 | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| `biz_111` | 118 | 72 | 29 | 9 | 6 | 0 | 0 | 0 | 2 |
| `biz_112` | 118 | 73 | 25 | 5 | 1 | 0 | 12 | 2 | 0 |
| `biz_113` | 40 | 35 | 0 | 0 | 2 | 3 | 0 | 0 | 0 |
| `biz_114` | 40 | 31 | 0 | 0 | 6 | 3 | 0 | 0 | 0 |
| `biz_115` | 118 | 82 | 23 | 3 | 9 | 1 | 0 | 0 | 0 |
| `biz_116` | 118 | 80 | 22 | 10 | 6 | 0 | 0 | 0 | 0 |
| `biz_117` | 118 | 67 | 24 | 11 | 6 | 5 | 3 | 2 | 0 |
| `biz_118` | 118 | 62 | 32 | 5 | 6 | 7 | 6 | 0 | 0 |
| `biz_119` | 118 | 81 | 24 | 5 | 5 | 3 | 0 | 0 | 0 |
| `biz_120` | 118 | 82 | 25 | 6 | 3 | 2 | 0 | 0 | 0 |
| `biz_121` | 118 | 57 | 31 | 11 | 5 | 4 | 7 | 3 | 0 |
| `biz_122` | 118 | 59 | 38 | 8 | 5 | 2 | 4 | 2 | 0 |
| `biz_123` | 118 | 68 | 16 | 13 | 4 | 11 | 2 | 1 | 3 |
| `biz_124` | 118 | 59 | 25 | 11 | 6 | 9 | 2 | 3 | 3 |
| `biz_125` | 40 | 35 | 0 | 0 | 3 | 2 | 0 | 0 | 0 |
| `biz_126` | 40 | 30 | 0 | 0 | 6 | 4 | 0 | 0 | 0 |
| `biz_127` | 118 | 73 | 23 | 14 | 4 | 2 | 0 | 0 | 2 |
| `biz_128` | 118 | 87 | 22 | 2 | 4 | 3 | 0 | 0 | 0 |
| `biz_129` | 118 | 75 | 22 | 8 | 9 | 2 | 0 | 0 | 2 |
| `biz_130` | 118 | 64 | 29 | 6 | 8 | 1 | 8 | 2 | 0 |

## 3. Nhận xét nhanh

- **2 nhóm quy mô `business_id`:**
  - **7 business có 40 câu** (`biz_101`, `biz_107`, `biz_110`, `biz_113`, `biz_114`, `biz_125`, `biz_126`): chỉ gồm `number`, `date`, `string` (không có `percent`, `list`, `unanswerable`, `boolean`, `table`).
  - **23 business còn lại có 118–119 câu** (6 business có 119 câu, 17 business có 118 câu).
- `unanswerable` xuất hiện ở 12/30 business, `boolean` ở 11/30 business, và `table` chỉ xuất hiện ở 7/30 business.

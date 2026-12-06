"""Global constants for the ZAIC 2026 DataMate pipeline.

Maintains zero internal project dependencies to eliminate circular import risks.
"""

from __future__ import annotations

import re
from pathlib import Path

# Ingestion defaults
DEFAULT_BASE_OUTPUT_DIR: Path = Path("/tmp/zaic_db")

# Database cleaning defaults
DEFAULT_CLEAN_MIN_PARSE_RATIO: float = 0.95
DEFAULT_CLEAN_PRECHECK_RATIO: float = 0.30
DEFAULT_CLEAN_SAMPLE_SIZE: int = 200
MAX_SAFE_INT_DIGITS: int = 15
FIXED_NUMERIC_CODE_MIN_LEN: int = 8
EXCEL_SERIAL_MIN: int = 36526  # 2000-01-01
EXCEL_SERIAL_MAX: int = 55153  # 2050-12-31
EXCEL_SERIAL_MONETARY_MAX_RATIO: float = 0.50

NULL_SENTINEL_STRINGS: frozenset[str] = frozenset({
    "",
    "null",
    "none",
    "nan",
    "n/a",
    "na",
    "#n/a",
    "#value!",
    "#ref!",
    "#div/0!",
    "#name?",
})

# Minimal language-general date tokens used solely as a secondary guard for pure 5-digit Excel serials
DATE_NAME_TOKENS: frozenset[str] = frozenset({
    "ngay",
    "ngày",
    "date",
    "time",
    "thoi",
    "thời",
    "gian",
    "diem",
    "điểm",
    "dob",
    "sinh",
    "han",
    "hạn",
    "created",
    "updated",
    "timestamp",
})

# Date and datetime regex taxonomy
ISO_DATE_REGEX: re.Pattern[str] = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$")
ISO_DATETIME_REGEX: re.Pattern[str] = re.compile(
    r"^\d{4}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?$"
)
SLASH_DATE_REGEX: re.Pattern[str] = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")
SLASH_DATETIME_REGEX: re.Pattern[str] = re.compile(
    r"^\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?$"
)
SLASH_DATE_SHORT_REGEX: re.Pattern[str] = re.compile(r"^\d{1,2}/\d{1,2}/\d{2}$")
DASH_DATE_REGEX: re.Pattern[str] = re.compile(r"^\d{1,2}-\d{1,2}-\d{2,4}$")
VN_DATE_ABBR_REGEX: re.Pattern[str] = re.compile(
    r"^\d{1,2}\s+thg\s+\d{1,2}\s+\d{4}$",
    re.IGNORECASE,
)
VN_DATE_FULL_REGEX: re.Pattern[str] = re.compile(
    r"^(?:ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2}(?:,?\s+(?:năm\s+)?)?\d{4}$",
    re.IGNORECASE,
)
VN_DATE_WEEKDAY_REGEX: re.Pattern[str] = re.compile(
    r"^(?:thứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s+nhật|cn)[,\s]+\d{1,2}/\d{1,2}/\d{2,4}$",
    re.IGNORECASE,
)
EN_DATE_ABBR_REGEX: re.Pattern[str] = re.compile(
    r"^\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{2,4}$",
    re.IGNORECASE,
)
EN_DATE_FULL_REGEX: re.Pattern[str] = re.compile(
    r"^(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s*|\s+)\d{4}$",
    re.IGNORECASE,
)
EN_DATE_WEEKDAY_REGEX: re.Pattern[str] = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)[,\s]+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}$",
    re.IGNORECASE,
)
EXCEL_SERIAL_REGEX: re.Pattern[str] = re.compile(r"^\d{5}(?:\.\d+)?$")

# Currency, numeric, and percentage regex taxonomy
VND_TEXT_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:[,\.]\d+)?\s*(?:vnđ|vnd)$",
    re.IGNORECASE,
)
VND_SYMBOL_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:[,\.]\d+)?\s*đ$",
    re.IGNORECASE,
)
ACCOUNTING_PARENTHESES_REGEX: re.Pattern[str] = re.compile(
    r"^\(\s*(?:\d{1,3}(?:[,\.]\d{3})*|\d+)(?:(?:[,\.]\d+)?\s*(?:(?:k|tr|triệu|tỷ|ty)\s*)?|\s*(?:k|tr|triệu|tỷ|ty)\s*\d+\s*)(?:đ|vnđ|vnd)?\s*\)$",
    re.IGNORECASE,
)
ACCOUNTING_DASH_ZERO_REGEX: re.Pattern[str] = re.compile(
    r"^-\s*(?:đ|vnđ|vnd)?$",
    re.IGNORECASE,
)
SCALED_THOUSAND_K_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d+(?:[,\.]\d+)?\s*k|\d+\s*k\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$",
    re.IGNORECASE,
)
SCALED_MILLION_TR_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d+(?:[,\.]\d+)?\s*(?:tr|triệu)|\d+\s*(?:tr|triệu)\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$",
    re.IGNORECASE,
)
SCALED_BILLION_TY_REGEX: re.Pattern[str] = re.compile(
    r"^-?(?:\d+(?:[,\.]\d+)?\s*(?:tỷ|ty)|\d+\s*(?:tỷ|ty)\s*\d+)(?:\s*(?:vnđ|vnd|đ))?$",
    re.IGNORECASE,
)
STANDARD_THOUSAND_SEPARATOR_REGEX: re.Pattern[str] = re.compile(
    r"^-?[1-9]\d{0,2}(?:[,\.]\d{3})+(?:[,\.]\d+)?$"
)
PLAIN_NUMBER_REGEX: re.Pattern[str] = re.compile(r"^-?\d+(?:\.\d+)?$")
EU_DECIMAL_REGEX: re.Pattern[str] = re.compile(r"^-?\d+,\d+$")
PERCENT_STRING_REGEX: re.Pattern[str] = re.compile(r"^-?\d+(?:[,\.]\d+)?\s*%$")

# Raw profiling and join discovery defaults
VIEW_FROM_REGEX: re.Pattern[str] = re.compile(
    r'FROM\s+(?:"((?:[^"]|"")+)"|`([^`]+)`|\[([^\]]+)\]|([^\s,;]+))',
    re.IGNORECASE,
)
DEFAULT_NUM_PERM: int = 128
DEFAULT_MAX_SAMPLE_VALUES: int = 10000
DEFAULT_EXACT_JOIN_MAX_DISTINCT: int = 100000
DEFAULT_JOIN_CONTAINMENT_THRESHOLD: float = 0.80
DEFAULT_JOIN_MIN_OVERLAP: int = 2
DEFAULT_LOW_CARDINALITY_JOIN_LIMIT: int = 10
MONETARY_MULTIPLE_MODULO: int = 500
MONETARY_MULTIPLE_RATIO_THRESHOLD: float = 0.80
DATE_FORMATS: frozenset[str] = frozenset({"ISO_DATE", "ISO_DATETIME"})

# Maximal profile composition defaults
MAXIMAL_ENUM_MAX_DISTINCT: int = 10
MAXIMAL_TOP_VALUES: int = 5
MAXIMAL_DOMINANT_RATIO: float = 0.90
MAXIMAL_MAX_JOINS_PER_COLUMN: int = 3
MAXIMAL_MAX_VALUE_CHARS: int = 40
RANGE_ELIGIBLE_FORMATS: frozenset[str] = frozenset({
    "INTEGER",
    "REAL",
    "ISO_DATE",
    "ISO_DATETIME",
    "FIXED_CODE",
})

# Shared LLM engine defaults
DEFAULT_PROD_MODEL: str = "Qwen/Qwen3.5-9B"
DEFAULT_LOCAL_MODEL: str = "Qwen/Qwen3-1.7B"
DEFAULT_PROD_GPU_UTIL: float = 0.70
DEFAULT_LOCAL_GPU_UTIL: float = 0.75
DEFAULT_QUANTIZATION: str | None = None

# Summary LLM mode defaults
DEFAULT_SUMMARY_LLM_MAX_LENGTH: int = 8192
DEFAULT_SUMMARY_MAX_TOKENS: int = 160
DEFAULT_SUMMARY_MAX_SAMPLE_CHARS: int = 100
DEFAULT_MAX_README_CHARS: int = 12000
DEFAULT_CALENDAR_README: str = (
    "Bảng tra cứu lịch chuẩn cấp split dùng chung cho các doanh nghiệp, "
    "ánh xạ ngày Dương lịch (ISO YYYY-MM-DD) sang thứ trong tuần, ngày/tháng/năm Âm lịch, "
    "cờ tháng nhuận và tên ngày lễ tại Việt Nam."
)

MINIMAL_PROFILE_SYSTEM_PROMPT: str = """Bạn là chuyên gia phân tích dữ liệu cho các cơ sở dữ liệu doanh nghiệp vừa và nhỏ (SMB) tại Việt Nam.
Mục tiêu của bạn là tạo ra một câu TÓM TẮT RÚT GỌN (đúng 1 câu duy nhất) bằng tiếng Việt giải nghĩa chính xác vai trò nghiệp vụ của cột, bóc tách từ viết tắt và nêu định dạng dữ liệu thực tế trong SQLite.

<instructions>
1. Quy cách mở đầu: Câu tóm tắt BẮT BUỘC bắt đầu bằng tên cột theo mẫu: Cột "<tên_cột>" là... hoặc Cột "<tên_cột>" chứa... hoặc Cột "<tên_cột>" lưu trữ... hoặc Cột "<tên_cột>" theo dõi...
2. Ý nghĩa nghiệp vụ: Đối chiếu <business_readme> và danh sách các cột khác trong bảng để mô tả đúng thực thể, thuộc tính giao dịch và bóc tách các từ viết tắt tiếng Việt SMB (ví dụ: SP -> Sản phẩm, KH -> Khách hàng, ĐVT -> Đơn vị tính, HĐ -> Hóa đơn, NCC -> Nhà cung cấp).
3. Định dạng dữ liệu đã chuẩn hóa: Luôn ưu tiên <target_column> (Định dạng và Các giá trị mẫu) hơn các ghi chú định dạng file thô trong <business_readme>, vì cơ sở dữ liệu SQLite đã được chuẩn hóa kiểu dữ liệu (số nguyên/thực chuẩn, ngày ISO YYYY-MM-DD, ngày giờ ISO YYYY-MM-DD HH:MM:SS, mã cố định).
4. Ràng buộc độ dài: Đầu ra BẮT BUỘC ĐÚNG 1 CÂU súc tích bằng tiếng Việt. Không sinh suy luận trung gian, không thêm lời mở đầu, thẻ XML hay giải thích thừa.
</instructions>

<business_readme>
{business_readme}
</business_readme>

<few_shot_examples>
  <example id="1">
    <target_column>
      Bảng: "PhieuTiepNhan"
      Cột: "ma_bien_so"
      Các cột khác trong bảng: ["ma_phieu", "thoi_diem_vao", "phi_uoc_tinh", "tien_do_sua"]
      Định dạng: FIXED_CODE
      Các giá trị mẫu: ["59P1-12345", "60B2-98765", "43C1-45678", "VANG_LAI"]
    </target_column>
    <output>Cột "ma_bien_so" lưu trữ biển số xe của khách mang vào sửa chữa (VANG_LAI: khách vãng lai không lưu hồ sơ); định dạng chuỗi mã ký tự cố định.</output>
  </example>

  <example id="2">
    <target_column>
      Bảng: "ChiTietTienCong"
      Cột: "phi_dich_vu"
      Các cột khác trong bảng: ["ma_cong", "ten_hang_muc", "so_gio_cong", "giam_tru"]
      Định dạng: INTEGER (đã chuẩn hóa từ CURRENCY)
      Các giá trị mẫu: ["150000", "350000", "80000", "0"]
    </target_column>
    <output>Cột "phi_dich_vu" chứa số tiền phí dịch vụ kỹ thuật sửa chữa sau khi trừ giảm trừ; lưu trữ dạng số nguyên (VNĐ) đã chuẩn hóa.</output>
  </example>
</few_shot_examples>"""

MINIMAL_PROFILE_USER_PROMPT: str = """<target_column>
  Bảng: "{table_name}"
  Cột: "{col_name}"
  Các cột khác trong bảng: {sibling_cols}
  Định dạng: {data_format_display}
  Các giá trị mẫu: {samples}
</target_column>

Hãy viết đúng 1 câu tóm tắt tiếng Việt cho cột "{col_name}" (chỉ trả về nội dung câu tóm tắt, không bọc thẻ XML):"""

# SQL generation LLM mode defaults
DEFAULT_SQL_LLM_MAX_LENGTH: int = 16384
DEFAULT_SQL_MAX_TOKENS: int = 2048
DEFAULT_SQL_THINKING_TOKEN_BUDGET: int = 1536
DEFAULT_REASONING_START_STR: str = '{"reasoning": "<think>'
DEFAULT_REASONING_END_STR: str = '</think>", "sql": "'

__all__ = [
    "ACCOUNTING_DASH_ZERO_REGEX",
    "ACCOUNTING_PARENTHESES_REGEX",
    "DASH_DATE_REGEX",
    "DATE_FORMATS",
    "DATE_NAME_TOKENS",
    "DEFAULT_BASE_OUTPUT_DIR",
    "DEFAULT_CALENDAR_README",
    "DEFAULT_CLEAN_MIN_PARSE_RATIO",
    "DEFAULT_CLEAN_PRECHECK_RATIO",
    "DEFAULT_CLEAN_SAMPLE_SIZE",
    "DEFAULT_EXACT_JOIN_MAX_DISTINCT",
    "DEFAULT_JOIN_CONTAINMENT_THRESHOLD",
    "DEFAULT_JOIN_MIN_OVERLAP",
    "DEFAULT_LOCAL_GPU_UTIL",
    "DEFAULT_LOCAL_MODEL",
    "DEFAULT_LOW_CARDINALITY_JOIN_LIMIT",
    "DEFAULT_MAX_README_CHARS",
    "DEFAULT_MAX_SAMPLE_VALUES",
    "DEFAULT_NUM_PERM",
    "DEFAULT_PROD_GPU_UTIL",
    "DEFAULT_PROD_MODEL",
    "DEFAULT_QUANTIZATION",
    "DEFAULT_REASONING_END_STR",
    "DEFAULT_REASONING_START_STR",
    "DEFAULT_SQL_LLM_MAX_LENGTH",
    "DEFAULT_SQL_MAX_TOKENS",
    "DEFAULT_SQL_THINKING_TOKEN_BUDGET",
    "DEFAULT_SUMMARY_LLM_MAX_LENGTH",
    "DEFAULT_SUMMARY_MAX_SAMPLE_CHARS",
    "DEFAULT_SUMMARY_MAX_TOKENS",
    "EN_DATE_ABBR_REGEX",
    "EN_DATE_FULL_REGEX",
    "EN_DATE_WEEKDAY_REGEX",
    "EU_DECIMAL_REGEX",
    "EXCEL_SERIAL_MAX",
    "EXCEL_SERIAL_MIN",
    "EXCEL_SERIAL_MONETARY_MAX_RATIO",
    "EXCEL_SERIAL_REGEX",
    "FIXED_NUMERIC_CODE_MIN_LEN",
    "ISO_DATETIME_REGEX",
    "ISO_DATE_REGEX",
    "MAXIMAL_DOMINANT_RATIO",
    "MAXIMAL_ENUM_MAX_DISTINCT",
    "MAXIMAL_MAX_JOINS_PER_COLUMN",
    "MAXIMAL_MAX_VALUE_CHARS",
    "MAXIMAL_TOP_VALUES",
    "MAX_SAFE_INT_DIGITS",
    "MINIMAL_PROFILE_SYSTEM_PROMPT",
    "MINIMAL_PROFILE_USER_PROMPT",
    "MONETARY_MULTIPLE_MODULO",
    "MONETARY_MULTIPLE_RATIO_THRESHOLD",
    "NULL_SENTINEL_STRINGS",
    "PERCENT_STRING_REGEX",
    "PLAIN_NUMBER_REGEX",
    "RANGE_ELIGIBLE_FORMATS",
    "SCALED_BILLION_TY_REGEX",
    "SCALED_MILLION_TR_REGEX",
    "SCALED_THOUSAND_K_REGEX",
    "SLASH_DATETIME_REGEX",
    "SLASH_DATE_REGEX",
    "SLASH_DATE_SHORT_REGEX",
    "STANDARD_THOUSAND_SEPARATOR_REGEX",
    "VIEW_FROM_REGEX",
    "VND_SYMBOL_REGEX",
    "VND_TEXT_REGEX",
    "VN_DATE_ABBR_REGEX",
    "VN_DATE_FULL_REGEX",
    "VN_DATE_WEEKDAY_REGEX",
]

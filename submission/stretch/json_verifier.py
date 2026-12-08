"""Verifier cho đầu ra dạng JSON có trường net_quantity (bonus S3).

Hợp đồng chấm (tự đặt, chặt hơn hợp đồng C1):
- Toàn bộ completion (sau khi bỏ whitespace hai đầu) phải là đúng MỘT đối
  tượng JSON hợp lệ, không cho phép nội suy hằng NaN/Infinity.
- Không được có khóa trùng (duplicate keys) ở bất kỳ mức lồng nào —
  json.loads mặc định giữ cặp cuối và nuốt lỗi, nên kiểm bằng
  object_pairs_hook.
- Bắt buộc có khóa "net_quantity" mang giá trị int ĐÚNG KIỂU: không nhận
  bool (True/False), không nhận float, không nhận chuỗi chữ số. Lý do
  kiểm theo type thay vì ==: trong Python True == 1 nên so bằng == sẽ
  chấm nhầm '{"net_quantity": true}' là đúng với answer "1".
- Giá trị phải bằng int(answer); answer phải là chuỗi số nguyên chuẩn C0
  (0, hoặc dấu trừ tùy chọn + chữ số đầu 1..9).
Trả float 1.0 khi đạt tất cả, 0.0 trong các ca còn lại (kể cả text/answer
không phải str). Tái hiện bằng test cùng thư mục.
"""

import json
import re

REQUIRED_KEY = "net_quantity"
_CANONICAL_INT = re.compile(r"(0|-?[1-9][0-9]*)")


def _no_duplicate_keys(pairs):
    """object_pairs_hook: từ chối đối tượng có khóa trùng ở mọi mức lồng."""
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise ValueError(f"Khóa JSON bị trùng: {key!r}")
        seen.add(key)
    return dict(pairs)


def _reject_constant(name):
    """parse_constant: từ chối NaN, Infinity, -Infinity."""
    raise ValueError(f"JSON không chấp nhận hằng số {name}.")


def verify_json_output(text: str, answer: str) -> float:
    """Chấm completion dạng JSON theo hợp đồng ở docstring mô-đun."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys,
                           parse_constant=_reject_constant)
    except (ValueError, TypeError):
        return 0.0
    if not isinstance(value, dict):
        return 0.0
    if REQUIRED_KEY not in value:
        return 0.0
    quantity = value[REQUIRED_KEY]
    if type(quantity) is not int:
        return 0.0
    return 1.0 if quantity == int(answer) else 0.0

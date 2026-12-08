"""Biến thể objective DR-GRPO (bonus S4) — tính tay kèm test.

DR-GRPO bỏ hai trục lệch của GRPO chuẩn (nguồn ý tưởng: slide 61–63 Day 22
và bài báo Dr. GRPO):

1. Trục lệch chia std trong advantage: GRPO chia (r − mean) cho std mẫu của
   nhóm, nên nhóm "gần thuần đúng/sai" (std nhỏ) tạo advantage phóng đại
   vượt quá khoảng giá trị reward — phạt hoặc thưởng quá mức trên câu dễ.
   DR-GRPO chỉ trừ trung bình nhóm, không chia std. Ở bài lab này tương
   đương `group_advantages(rewards, G, scale="none")` trong
   `rlvr/objectives.py` (mẫu số 1).

2. Trục lệch gộp loss theo độ dài: GRPO lấy trung bình token trong từng
   completion rồi trung bình các completion — token của completion dài bị
   pha loãng 1/|o| (mỗi completion chiếm trọng số bằng nhau bất kể độ dài).
   DAPO lấy trung bình trên mọi token — mỗi token bằng trọng số nhưng mẫu
   số là TỔNG TOKEN THỰC TẾ của batch, nên quy mô loss phụ thuộc thành phần
   độ dài của batch. DR-GRPO chia tổng loss token cho MỘT HẰNG SỐ max_len
   (đúng `max_completion_length` của profile, 128): trọng số mỗi token độc
   lập với độ dài response và thành phần batch.

Ví dụ tính tay (lặp lại trong test):
  rewards [1, 1, 1, 0]  (câu dễ, 3 đúng 1 sai)
    GRPO  : std mẫu = 0,5 → advantage ≈ [+0,4999, +0,4999, +0,4999, −1,4997]
            (thế phạt −1,5 vượt khoảng reward [0,1] → phóng đại)
    DR-GRPO: [+0,25, +0,25, +0,25, −0,75] (giữ nguyên khoảng reward)
  per_token = [[−1]×10, [+0,5]×30], mask toàn 1, max_len = 32:
    GRPO  : (−1 + 0,5)/2 = −0,25        (completion dài bị pha loãng)
    DAPO  : (−10 + 15)/40 = +0,125      (token của completion dài thắng thế)
    DR-GRPO: (−10 + 15)/32 = 5/32 = +0,15625 (mẫu số hằng số 32)
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float]) -> list[float]:
    """Advantage kiểu DR-GRPO: (r − mean nhóm) KHÔNG chia std.

    rewards là list số hữu hạn khác rỗng, không nhận bool. Sai kiểu ngoài
    miền gây ValueError. List rỗng trả []. Tương đương
    group_advantages(..., scale="none") nhưng trả đúng thứ tự và luôn
    theo một nhóm duy nhất.
    """
    if not isinstance(rewards, (list, tuple)):
        raise ValueError("rewards phải là danh sách.")
    values = []
    for value in rewards:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Reward phải là số hữu hạn.")
        values.append(float(value))
    if not values:
        return []
    mean = math.fsum(values) / len(values)
    return [value - mean for value in values]


def dr_grpo_token_objective(per_token: list[list[float]], mask: list[list[int]],
                            max_len: int) -> float:
    """Loss token kiểu DR-GRPO: tổng loss được giữ / hằng số max_len.

    per_token và mask kiểm tra kiểu như `aggregate_loss` trong
    `rlvr/objectives.py` (cùng kích thước từng hàng, loss hữu hạn, mask
    chỉ 0/1); max_len là int dương không phải bool. Trả float tổng loss
    token mask=1 chia cho max_len (không chia số token thực tế).
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai danh sách cùng số hàng.")
    total = 0.0
    for tokens, flags in zip(per_token, mask):
        if not isinstance(tokens, list) or not isinstance(flags, list) or len(tokens) != len(flags):
            raise ValueError("Hai list phải trùng kích thước theo từng hàng.")
        for value, flag in zip(tokens, flags):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Token loss phải là số hữu hạn.")
            if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("Mask chỉ nhận 0 hoặc 1.")
            if flag == 1:
                total += float(value)
    return total / max_len

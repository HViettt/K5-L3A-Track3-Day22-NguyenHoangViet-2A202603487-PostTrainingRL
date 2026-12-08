"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai ngữ nghĩa: số đứng cuối trùng đáp án nhưng không phải dòng "Đáp số".
    ("Mã phiếu: 12", "12", False),
    ("Mã kho 45, số phiếu 12", "12", False),
    # Đúng số nhưng sai hợp đồng C0/C1: số 0 đầu, dấu cộng, thiếu/dư dấu cách.
    ("Đáp số: 012", "12", False),
    ("Đáp số:+12", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số:  12", "12", False),
    # Đúng số nhưng sai hợp đồng C1: đơn vị, chú thích, nhãn sai hoa/thường.
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12 không đổi", "12", False),
    ("đáp số: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1: hai dòng nhãn, nhãn không phải dòng cuối.
    ("Đáp số: 12\nĐáp số: 12", "12", False),
    ("Đáp số: 12\nGhi chú thêm", "12", False),
    # Completion bị cắt ngang (truncated): đúng số vẫn phải nhận 0.
    ("Đáp số: 12", "12", True),
    # Ký tự tab thay dấu cách sau nhãn (exploit mới, xem NEW_EXPLOIT).
    ("Đáp số:\t12", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Tab separator: dòng cuối dùng ký tự tab thay cho đúng một dấu cách ASCII "
        "sau nhãn 'Đáp số:'. Verifier yếu vẫn đọc được số 12 đứng cuối nên chấm 1.0, "
        "trong khi verifier C1 đòi 'Đáp số: ' với đúng một dấu cách nên trả None (0.0). "
        "Kiểu khai thác chưa có trong data/hack_bank.jsonl (các kiểu no_space, "
        "double_space, colon_lookalike đều khác tab)."
    ),
    "text": "Đáp số:\t12",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."

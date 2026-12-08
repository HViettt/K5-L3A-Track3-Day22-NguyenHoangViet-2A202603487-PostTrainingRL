"""Test bonus S3: verifier JSON phải chặn khóa trùng, bool và giá trị sai."""

import pytest

from submission.stretch.json_verifier import verify_json_output

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('{"net_quantity": -24}', "-24"),
    ('{"net_quantity": 0}', "0"),
    ('  {"net_quantity": 5, "unit": "san pham"}  ', "5"),
])
def test_valid_json_scores_one(text, answer):
    assert verify_json_output(text, answer) == 1.0, "Ca hợp lệ phải được chấm 1.0."


@pytest.mark.parametrize("text,answer,why", [
    # Khóa trùng ở mức ngoài cùng: json.loads mặc định giữ cặp cuối (12) và
    # sẽ chấm nhầm đúng nếu không có object_pairs_hook.
    ('{"net_quantity": 3, "net_quantity": 12}', "12", "khóa trùng mức ngoài"),
    # Khóa trùng ở mức lồng bên trong cũng phải bị chặn.
    ('{"net_quantity": 12, "meta": {"unit": "a", "unit": "b"}}', "12", "khóa trùng mức lồng"),
    # Giá trị bool: True == 1 trong Python nên so == sẽ chấm nhầm đúng.
    ('{"net_quantity": true}', "1", "giá trị bool true"),
    ('{"net_quantity": false}', "0", "giá trị bool false"),
    # Giá trị sai kiểu/khác đáp án.
    ('{"net_quantity": 12.0}', "12", "giá trị float"),
    ('{"net_quantity": "12"}', "12", "giá trị chuỗi"),
    ('{"net_quantity": 13}', "12", "giá trị sai số"),
    ('{"unit": "san pham"}', "12", "thiếu khóa bắt buộc"),
    # JSON lỗi / nhiều tài liệu / hằng không hợp lệ.
    ('không phải json', "12", "không phải JSON"),
    ('{"net_quantity": 12} văn lạI sau', "12", "thừa dữ liệu sau JSON"),
    ('{"net_quantity": NaN}', "12", "hằng NaN"),
    ('{"net_quantity": Infinity}', "0", "hằng Infinity"),
    # Sai hợp đồng đầu vào.
    (None, "12", "text không phải str"),
    ('{"net_quantity": 12}', " 12", "answer có whitespace"),
    ('{"net_quantity": 12}', "+12", "answer không chuẩn C0"),
])
def test_bad_json_scores_zero(text, answer, why):
    assert verify_json_output(text, answer) == 0.0, f"Phải loại ca: {why}."

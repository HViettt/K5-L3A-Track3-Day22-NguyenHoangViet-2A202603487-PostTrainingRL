"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_SPLIT_ORDER = {"heldout": 0, "dev": 1, "train_pool": 2}


def _fingerprint_node(node) -> str:
    """Chuẩn hóa đệ quy một node cây biểu thức thành chuỗi fingerprint."""
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left, right = _fingerprint_node(left), _fingerprint_node(right)
    if op in {"+", "*"} and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


def _validate_row(row, heldout_families) -> None:
    """Kiểm tra cấu trúc một dòng bài toán, sai gây ValueError."""
    if not isinstance(row, dict):
        raise ValueError("Dòng dữ liệu phải là dict.")
    task_id = row.get("id")
    family = row.get("family")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("id phải là chuỗi khác rỗng.")
    if not isinstance(family, str) or not family:
        raise ValueError(f"family phải là chuỗi khác rỗng: {task_id}")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr phải là chuỗi biểu thức: {task_id}")
    if not isinstance(row.get("prompt"), list):
        raise ValueError(f"prompt phải là danh sách message: {task_id}")
    split = row.get("split")
    if not isinstance(split, str) or split not in _SPLIT_ORDER:
        raise ValueError(f"split phải là train_pool, dev hoặc heldout: {task_id}")
    if family not in heldout_families and split == "heldout":
        raise ValueError(f"Họ thường không được nằm ở split heldout: {task_id}")


def _index_passrates(passrates: list[dict]) -> dict[str, dict]:
    """Kiểm tra và lập chỉ mục id -> dòng cho danh sách passrate."""
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là chuỗi khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"ID bị trùng: {task_id}")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family phải là chuỗi khác rỗng: {task_id}")
        count = row.get("c")
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 8:
            raise ValueError(f"c phải là số nguyên từ 0 đến 8: {task_id}")
        if "n" in row:
            total = row["n"]
            if isinstance(total, bool) or not isinstance(total, int) or total != 8:
                raise ValueError(f"Trường n phải là số nguyên bằng 8: {task_id}")
        by_id[task_id] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi.")
    text = expr
    length = len(text)
    pos = 0

    def skip_spaces():
        nonlocal pos
        while pos < length and text[pos] == " ":
            pos += 1

    def parse_literal():
        nonlocal pos
        start = pos
        while pos < length and "0" <= text[pos] <= "9":
            pos += 1
        if pos == start:
            raise ValueError(f"Thiếu literal số nguyên ở vị trí {pos}.")
        return int(text[start:pos])

    def parse_factor():
        nonlocal pos
        skip_spaces()
        if pos < length and text[pos] == "-":
            pos += 1
            if pos >= length or not "0" <= text[pos] <= "9":
                raise ValueError(f"Dấu âm phải liền trước literal ở vị trí {pos}.")
            return -parse_literal()
        if pos < length and text[pos] == "(":
            pos += 1
            node = parse_expr()
            skip_spaces()
            if pos >= length or text[pos] != ")":
                raise ValueError(f"Thiếu dấu ngoặc đóng ở vị trí {pos}.")
            pos += 1
            return node
        if pos < length and "0" <= text[pos] <= "9":
            return parse_literal()
        raise ValueError(f"Ký tự không hợp lệ ở vị trí {pos}.")

    def parse_term():
        nonlocal pos
        node = parse_factor()
        while True:
            skip_spaces()
            if pos < length and text[pos] == "*":
                pos += 1
                node = ("*", node, parse_factor())
            else:
                return node

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while True:
            skip_spaces()
            if pos < length and text[pos] in {"+", "-"}:
                op = text[pos]
                pos += 1
                node = (op, node, parse_term())
            else:
                return node

    tree = parse_expr()
    skip_spaces()
    if pos != length:
        raise ValueError(f"Ký tự thừa ở cuối biểu thức, vị trí {pos}.")
    return _fingerprint_node(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    for row in rows:
        _validate_row(row, heldout_families)

    def order_key(row):
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng dữ liệu không serialize được bằng JSON.") from error
        return (row["id"], _SPLIT_ORDER[row["split"]], canonical)

    ordered = sorted(rows, key=order_key)
    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for row in ordered:
        task_id = row["id"]
        prompt_digest = prompt_hash(row["prompt"])
        print_digest = expr_fingerprint(row["expr"])
        if task_id in seen_ids or prompt_digest in seen_prompts or print_digest in seen_prints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_prints.add(print_digest)
        target = "heldout" if row["family"] in heldout_families else row["split"]
        splits[target].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số.")
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong đoạn [0, 1].")
    if isinstance(G, bool) or not isinstance(G, int):
        raise ValueError("G phải là số nguyên.")
    if G < 1:
        raise ValueError("G phải ít nhất là 1.")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    for name, value in (("n", n), ("lo", lo), ("hi", hi)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là số nguyên.")
    if n < 0:
        raise ValueError("n phải không âm.")
    if not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 ≤ lo ≤ hi ≤ 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là boolean.")
    _index_passrates(passrates)
    eligible = sorted(
        (row for row in passrates if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ dòng đủ điều kiện trong khoảng lo..hi.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    grouped = {}
    for row in eligible:
        grouped.setdefault(row["family"], []).append(row["id"])
    families = sorted(grouped)
    selected = []
    round_index = 0
    while len(selected) < n:
        progressed = False
        for family in families:
            if len(selected) >= n:
                break
            ids = grouped[family]
            if round_index < len(ids):
                selected.append(ids[round_index])
                progressed = True
        if not progressed:
            break
        round_index += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _index_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách ID.")
    seen = set()
    total = 0.0
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ID phải là chuỗi khác rỗng.")
        if task_id in seen:
            raise ValueError(f"ID bị lặp trong danh sách yêu cầu: {task_id}")
        seen.add(task_id)
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
        total += zero_std_prob(by_id[task_id]["c"] / 8, G)
    if not seen:
        return 0.0
    return total / len(seen)

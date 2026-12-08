"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Dòng dữ liệu phải là dict.")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải là boolean.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là chuỗi.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(
        1.0 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0
    ) / len(negatives)
    strict = sum(
        1.0 for row in negatives
        if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    ) / len(negatives)
    return {"weak": weak, "strict": strict}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    id_family = {}
    seen_samples = set()
    deltas = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Dòng dữ liệu phải là dict.")
        checkpoint = row.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("checkpoint phải là chuỗi khác rỗng.")
        if checkpoint != "dapo":
            continue
        greedy = row.get("greedy")
        if not isinstance(greedy, bool):
            raise ValueError("greedy phải là boolean ở dòng dapo.")
        if greedy:
            continue
        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        truncated = row.get("truncated")
        for name, value in (("family", family), ("id", task_id), ("text", text), ("answer", answer)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} phải là chuỗi khác rỗng.")
        if not isinstance(truncated, bool):
            raise ValueError("truncated phải là boolean.")
        sample_idx = row.get("sample_idx")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
            raise ValueError("sample_idx phải là số nguyên không âm.")
        if task_id in id_family and id_family[task_id] != family:
            raise ValueError(f"Một ID phải thuộc một họ: {task_id}")
        id_family[task_id] = family
        key = (task_id, sample_idx)
        if key in seen_samples:
            raise ValueError(f"Cặp ID và sample_idx bị lặp: {key}")
        seen_samples.add(key)
        delta = (1.0 if weak_verifier(text, answer) == 1.0 else 0.0) - (
            1.0 if verify_final_line(text, answer, truncated) == 1.0 else 0.0)
        deltas.setdefault(task_id, []).append(delta)
    by_family = {}
    for task_id, values in deltas.items():
        family = id_family[task_id]
        by_family.setdefault(family, []).append(
            sum(values) / len(values))
    result = {}
    for family in sorted(by_family):
        values = by_family[family]
        result[family] = sum(values) / len(values)
    return result

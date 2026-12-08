"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    for name, value in (("n", n), ("c", c), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là số nguyên.")
    if not 1 <= k <= n:
        raise ValueError("Cần 1 ≤ k ≤ n.")
    if not 0 <= c <= n:
        raise ValueError("Cần 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _finite(value, name) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số.")
    if not math.isfinite(value):
        raise ValueError(f"{name} phải là số hữu hạn.")
    return float(value)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    for name, value in (("iters", iters), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là số nguyên.")
    if iters < 1:
        raise ValueError("iters phải là số nguyên dương.")
    for name, data in (("a", a), ("b", b), ("families", families)):
        if not isinstance(data, dict) or not data:
            raise ValueError(f"{name} phải là dict khác rỗng.")
    ids = set(a)
    if set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID.")
    for key in ids:
        if not isinstance(key, str) or not key:
            raise ValueError("ID phải là chuỗi khác rỗng.")
        if not isinstance(families[key], str) or not families[key]:
            raise ValueError(f"Họ của {key} phải là chuỗi khác rỗng.")
        _finite(a[key], f"a[{key}]")
        _finite(b[key], f"b[{key}]")
    delta = {key: float(a[key]) - float(b[key]) for key in ids}
    by_family = {}
    for key in sorted(ids):
        by_family.setdefault(families[key], []).append(delta[key])
    grouped = [by_family[name] for name in sorted(by_family)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        total, count = 0.0, 0
        for deltas in grouped:
            size = len(deltas)
            for _ in range(size):
                total += deltas[rng.randrange(size)]
                count += 1
        means.append(total / count)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    estimate = math.fsum(delta.values()) / len(delta)
    return estimate, lo, hi


def _mean(values) -> float:
    return math.fsum(values) / len(values)


def _validate_row(row) -> None:
    """Kiểm tra schema và miền của một dòng completion đã chấm."""
    if not isinstance(row, dict):
        raise ValueError("Dòng dữ liệu phải là dict.")
    for name in ("checkpoint", "family", "id"):
        value = row.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} phải là chuỗi khác rỗng.")
    sample_idx = row.get("sample_idx")
    if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
        raise ValueError("sample_idx phải là số nguyên không âm.")
    for name in ("greedy", "formatted", "truncated"):
        if not isinstance(row.get(name), bool):
            raise ValueError(f"{name} phải là boolean.")
    correct = row.get("correct")
    if isinstance(correct, bool) or not isinstance(correct, int) or correct not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    length = row.get("length")
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("length phải là số nguyên không âm.")


def _score_pairs(rows) -> dict:
    """Gom theo cặp (checkpoint, id): kiểm tính nhất quán và đếm mẫu."""
    pairs = {}
    seen = set()
    for row in rows:
        _validate_row(row)
        pair = (row["checkpoint"], row["id"])
        entry = pairs.setdefault(pair, {"family": row["family"], "sampled": [], "greedy": []})
        if entry["family"] != row["family"]:
            raise ValueError(f"Một cặp checkpoint/id phải có một họ: {pair}")
        key = (pair, row["sample_idx"])
        if key in seen:
            raise ValueError(f"sample_idx bị trùng trong cặp: {pair}, {row['sample_idx']}")
        seen.add(key)
        entry["greedy" if row["greedy"] else "sampled"].append(row)
    for pair, entry in pairs.items():
        if not entry["sampled"] or len(entry["greedy"]) != 1:
            raise ValueError(f"Mỗi cặp cần ít nhất một mẫu thường và đúng một dòng greedy: {pair}")
    return pairs


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    ks = list(k_list)
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k_list phải gồm các số nguyên dương.")
    if len(set(ks)) != len(ks):
        raise ValueError("k_list không được chứa giá trị trùng.")
    if not rows:
        return {}
    pairs = _score_pairs(rows)

    def block(selected_pairs):
        for k in ks:
            if any(k > len(entry["sampled"]) for entry in selected_pairs.values()):
                raise ValueError("k phải không vượt số mẫu thường của mọi cặp.")
        per_id = {}
        greedy_rows, all_rows = [], []
        for pair, entry in selected_pairs.items():
            sampled = entry["sampled"]
            per_id[pair] = (len(sampled), sum(row["correct"] for row in sampled))
            greedy_rows.extend(entry["greedy"])
            all_rows.extend(sampled)
            all_rows.extend(entry["greedy"])
        scores = {}
        for k in ks:
            scores[f"pass_at_{k}"] = _mean(
                [pass_at_k(n, c, k) for n, c in per_id.values()])
        scores["greedy_accuracy"] = _mean([row["correct"] for row in greedy_rows])
        scores["format_rate"] = _mean([float(row["formatted"]) for row in all_rows])
        scores["truncation_rate"] = _mean([float(row["truncated"]) for row in all_rows])
        scores["mean_length"] = _mean([row["length"] for row in all_rows])
        return scores

    by_checkpoint = {}
    for (checkpoint, _), entry in pairs.items():
        by_checkpoint.setdefault(checkpoint, {})[entry["family"]] = None
    result = {}
    for checkpoint in sorted(by_checkpoint):
        selected = {pair: entry for pair, entry in pairs.items() if pair[0] == checkpoint}
        scores = block(selected)
        by_family = {}
        families = sorted({entry["family"] for entry in selected.values()})
        for family in families:
            family_pairs = {pair: entry for pair, entry in selected.items()
                            if entry["family"] == family}
            by_family[family] = block(family_pairs)
        scores["by_family"] = by_family
        result[checkpoint] = scores
    return result

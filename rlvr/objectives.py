"""Scalar exercises for grouped policy objectives."""

import math


def _finite_number(value, name) -> float:
    """Kiểm tra số hữu hạn (không nhận bool), trả float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số.")
    if not math.isfinite(value):
        raise ValueError(f"{name} phải là số hữu hạn.")
    return float(value)


def _sample_std(values) -> float:
    """Std mẫu (chia N - 1); mẫu một phần tử hoặc rỗng cho 0."""
    count = len(values)
    if count <= 1:
        return 0.0
    mean = math.fsum(values) / count
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (count - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("eps phải là số.")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")
    if scale not in {"group", "batch", "none"}:
        raise ValueError("scale phải là group, batch hoặc none.")
    if not isinstance(rewards, (list, tuple)):
        raise ValueError("rewards phải là danh sách.")
    values = [_finite_number(value, "reward") for value in rewards]
    if not values:
        return [], 0.0
    if len(values) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    batch_std = _sample_std(values)
    group_count = len(values) // G
    zero_std = 0
    advantages = []
    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean = math.fsum(group) / len(group)
        group_std = _sample_std(group)
        std_used = batch_std if scale == "batch" else group_std
        if std_used <= 1e-8:
            zero_std += 1
        if scale == "group":
            denominator = group_std + eps
        elif scale == "batch":
            denominator = batch_std + eps
        else:
            denominator = 1.0
        for value in group:
            advantages.append(0.0 if denominator == 0 else (value - mean) / denominator)
    return advantages, zero_std / group_count


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise ValueError("ratio phải là số.")
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if isinstance(adv, bool) or not isinstance(adv, (int, float)) or not math.isfinite(adv):
        raise ValueError("adv phải là số hữu hạn.")
    for name, value in (("eps_low", eps_low), ("eps_high", eps_high)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} phải là số.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} phải là số hữu hạn không âm.")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai danh sách cùng số hàng.")
    completions = []
    total = 0.0
    kept = 0
    for tokens, flags in zip(per_token, mask):
        if not isinstance(tokens, list) or not isinstance(flags, list) or len(tokens) != len(flags):
            raise ValueError("Hai list phải trùng kích thước theo từng hàng.")
        kept_tokens = []
        for value, flag in zip(tokens, flags):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Token loss phải là số hữu hạn.")
            if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("Mask chỉ nhận 0 hoặc 1.")
            if flag == 1:
                kept_tokens.append(float(value))
        completions.append(kept_tokens)
        total += math.fsum(kept_tokens)
        kept += len(kept_tokens)
    if loss_type == "grpo":
        if not completions:
            return 0.0
        return float(math.fsum(
            math.fsum(row) / len(row) if row else 0.0 for row in completions
        ) / len(completions))
    if kept == 0:
        return 0.0
    return float(total / kept)

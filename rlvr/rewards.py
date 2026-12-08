"""Conversational reward callbacks for TRL."""

from .verifiers import _check_token_list, parse_final_line, verify_final_line


def _extract_texts(completions) -> list[str]:
    """Kiểm tra cấu trúc completion hội thoại và trả list content."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là danh sách.")
    texts = []
    for completion in completions:
        if not isinstance(completion, list) or len(completion) != 1:
            raise ValueError("Mỗi completion phải là list gồm đúng một message.")
        message = completion[0]
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Message phải là dict có content kiểu chuỗi.")
        texts.append(message["content"])
    return texts


def _max_len(kwargs) -> int:
    max_len = kwargs.get("max_len", 128)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương.")
    return max_len


def _collect_eos(kwargs) -> set[int]:
    """Hợp các EOS cung cấp qua eos_token_id và eos_token_ids (bỏ None)."""
    eos = set()
    eos_token_id = kwargs.get("eos_token_id")
    if eos_token_id is not None:
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or eos_token_id < 0:
            raise ValueError("eos_token_id phải là số nguyên không âm.")
        eos.add(eos_token_id)
    eos_token_ids = kwargs.get("eos_token_ids")
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple, set)):
            raise ValueError("eos_token_ids phải là danh sách các EOS.")
        for token in eos_token_ids:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError("EOS trong eos_token_ids phải là số nguyên không âm.")
            eos.add(token)
    return eos


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _extract_texts(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer và completion_ids phải là danh sách.")
    if not (len(texts) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer và completion_ids phải cùng độ dài.")
    max_len = _max_len(kwargs)
    eos = _collect_eos(kwargs)
    scores = []
    for text, correct, ids in zip(texts, answer, completion_ids):
        _check_token_list(ids)
        truncated = len(ids) >= max_len and not eos.intersection(ids)
        scores.append(verify_final_line(text, correct, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    texts = _extract_texts(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in texts]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    for name, value in (("max_len", max_len), ("cache", cache)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là số nguyên.")
    if max_len < 1 or not 1 <= cache <= max_len:
        raise ValueError("Cần 1 ≤ cache ≤ max_len.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là danh sách các list token.")
    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        _check_token_list(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        else:
            penalties.append(max(-1.0, -(length - start) / cache))
    return penalties

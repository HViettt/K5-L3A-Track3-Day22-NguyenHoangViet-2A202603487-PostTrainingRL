"""Build default GRPO and DAPO trainer configuration."""

import json
from pathlib import Path

_PROFILE_FIELDS = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cp3" / "profile_fields.json"
_VALID_NAMES = ("grpo", "dapo")
_LOSS_TYPE = {"grpo": "grpo", "dapo": "dapo"}
_CLIP = {"grpo": (0.2, 0.2), "dapo": (0.2, 0.28)}
_MASK_TRUNCATED = {"grpo": False, "dapo": True}


def _shared_fields() -> dict:
    """Đọc các khóa hạ tầng chung từ fixture đặc tả."""
    with _PROFILE_FIELDS.open(encoding="utf-8") as stream:
        return json.load(stream)


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    if not isinstance(name, str) or name not in _VALID_NAMES:
        raise ValueError("name phải là grpo hoặc dapo.")
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là chuỗi khác rỗng.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed phải là số nguyên không âm.")
    config = dict(_shared_fields())
    total = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    if total % config["num_generations"] != 0:
        raise ValueError("Batch sinh mỗi bước phải chia hết cho num_generations.")
    epsilon, epsilon_high = _CLIP[name]
    config.update(
        output_dir=out_dir,
        seed=seed,
        fp16=False,
        bf16=False,
        loss_type=_LOSS_TYPE[name],
        epsilon=epsilon,
        epsilon_high=epsilon_high,
        mask_truncated_completions=_MASK_TRUNCATED[name],
    )
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    if not isinstance(name, str) or name not in _VALID_NAMES:
        raise ValueError("name phải là grpo hoặc dapo.")
    callbacks = ["correctness_reward", "format_reward"]
    if name == "dapo":
        callbacks.append("overlong_penalty")
    return callbacks, [1.0] * len(callbacks)

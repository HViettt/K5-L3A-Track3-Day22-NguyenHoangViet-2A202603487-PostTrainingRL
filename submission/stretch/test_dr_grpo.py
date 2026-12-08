"""Test bonus S4: DR-GRPO — các ví dụ tính tay và so với GRPO/DAPO chuẩn."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_token_objective

pytestmark = pytest.mark.stretch


def test_advantage_no_std_normalization():
    """Ví dụ tính tay [1,1,1,0]: GRPO phóng đại thế phạt, DR-GRPO giữ khoảng reward."""
    rewards = [1, 1, 1, 0]
    dr = dr_grpo_advantages(rewards)
    assert dr == [0.25, 0.25, 0.25, -0.75], "DR-GRPO chỉ trừ trung bình nhóm."
    grpo, _ = group_advantages(rewards, 4)
    assert max(grpo, key=abs) == pytest.approx(-1.4997000599, abs=1e-6), (
        "GRPO chia std mẫu 0,5 nên thế phạt vượt quá khoảng reward [0, 1].")
    assert abs(min(dr)) < abs(max(grpo, key=abs)), (
        "DR-GRPO không phóng đại thế phạt trên nhóm gần thuần đúng.")


def test_advantage_consistent_with_scale_none():
    """DR-GRPO trùng với group_advantages(scale='none') của bài chính."""
    rewards = [1, 0, 0, 1]
    assert dr_grpo_advantages(rewards) == [0.5, -0.5, -0.5, 0.5]
    expected, _ = group_advantages(rewards, 4, scale="none")
    assert dr_grpo_advantages(rewards) == pytest.approx(expected)


def test_token_objective_hand_computed_vs_grpo_dapo():
    """Ví dụ tính tay: per_token [[-1]x10, [0.5]x30], max_len=32."""
    per_token = [[-1.0] * 10, [0.5] * 30]
    mask = [[1] * 10, [1] * 30]
    assert dr_grpo_token_objective(per_token, mask, 32) == pytest.approx(5 / 32), (
        "Tổng loss token (-10 + 15 = 5) chia HẰNG SỐ max_len=32.")
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(-0.25), (
        "GRPO trung bình theo completion: completion dài bị pha loãng 1/|o|.")
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.125), (
        "DAPO trung bình theo mọi token: mẫu số là tổng 40 token thực tế.")


def test_dr_scale_linear_in_tokens_dapo_invariant():
    """DR-GRPO mất theo tổng token (mẫu số hằng); DAPO bất biến theo độ dài."""
    mask = [[1] * 10]
    short = dr_grpo_token_objective([[-1.0] * 10], mask, 32)
    double = dr_grpo_token_objective([[-1.0] * 20], [[1] * 20], 32)
    assert short == pytest.approx(-10 / 32) and double == pytest.approx(-20 / 32), (
        "DR-GRPO: gấp đôi token → gấp đôi loss (mẫu số 32 cố định).")
    assert aggregate_loss([[-1.0] * 10], mask, "dapo") == aggregate_loss(
        [[-1.0] * 20], [[1] * 20], "dapo") == -1.0, (
        "DAPO: trung bình token không đổi khi kéo dài completion cùng loss/token.")


def test_masked_tokens_excluded():
    """Token mask=0 không góp vào tổng."""
    per_token, mask = [[-1.0, 1.0, 0.5]], [[1, 0, 1]]
    assert dr_grpo_token_objective(per_token, mask, 4) == pytest.approx(-0.5 / 4), (
        "Chỉ hai token mask=1 (-1 và 0.5) được tính.")


@pytest.mark.parametrize("bad_rewards", ([True, False], [1, float("nan")], "10", 5))
def test_advantage_rejects_invalid(bad_rewards):
    with pytest.raises(ValueError):
        dr_grpo_advantages(bad_rewards)


@pytest.mark.parametrize("max_len", (0, -1, True, 2.0))
def test_objective_rejects_bad_max_len(max_len):
    with pytest.raises(ValueError):
        dr_grpo_token_objective([[1.0]], [[1]], max_len)


@pytest.mark.parametrize("per_token,mask", (
    ([[1.0], [1.0]], [[1]]),        # số hàng lệch nhau
    ([[1.0, 2.0]], [[1]]),          # độ dài hàng lệch nhau
    ([[1.0, 2.0]], [[1, 2]]),       # mask ngoài 0/1
    ([[float("inf"), 2.0]], [[1, 1]]),  # loss không hữu hạn
    ([[True, 2.0]], [[1, 1]]),      # loss là bool
))
def test_objective_rejects_bad_shapes(per_token, mask):
    with pytest.raises(ValueError):
        dr_grpo_token_objective(per_token, mask, 32)


def test_empty_rewards_valid():
    assert dr_grpo_advantages([]) == []

"""
tests/test_w8a16_plan.py — PURPOSE
==================================
CPU-only checks of the W8A16 kernel's launch planning (kernel/w8a16.py): every element of K is covered exactly once,
no split starts past K, and the grid matches the shapes. The GPU correctness check is `python -m kernel.check_w8a16`.
"""
import pytest

from kernel.w8a16 import BLOCK_M, plan_launch

QWEN3_4B = {"qkv": (2560, 6144), "o": (4096, 2560), "gate_up": (2560, 19456), "down": (9728, 2560)}  # (K, N)


def covered(lp, k):
    """K indices each split visits (masked past K), to check exact coverage."""
    seen = []
    for s in range(lp.split_k):
        start = s * lp.k_per_split
        seen += [i for i in range(start, min(start + lp.k_per_split, k))]
    return seen


@pytest.mark.parametrize("name", list(QWEN3_4B))
@pytest.mark.parametrize("m", [1, 4, 10, 16, 17, 33])
def test_real_shapes_cover_k_exactly_once(name, m):
    k, n = QWEN3_4B[name]
    lp = plan_launch(m, n, k)
    assert covered(lp, k) == list(range(k))
    assert lp.k_per_split % lp.block_k == 0
    assert (lp.split_k - 1) * lp.k_per_split < k            # no split starts past K
    assert lp.grid_n * lp.block_n >= n and (lp.grid_n - 1) * lp.block_n < n
    assert lp.grid_m == -(-m // BLOCK_M)


@pytest.mark.parametrize("k", [1, 100, 255, 256, 257, 1000, 9728])
@pytest.mark.parametrize("split_k", [None, 1, 3, 8, 64])
def test_odd_k_and_forced_splits(k, split_k):
    lp = plan_launch(4, 2560, k, split_k=split_k)
    assert covered(lp, k) == list(range(k))
    assert lp.split_k >= 1


def test_small_n_gets_split_k_for_occupancy():
    # o_proj / down_proj: N = 2560 -> 80 column blocks; split-K should add programs to fill 76 SMs several times
    lp = plan_launch(8, 2560, 9728)
    assert lp.split_k > 1 and lp.programs >= 76 * 2


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        plan_launch(0, 10, 10)
    with pytest.raises(ValueError):
        plan_launch(1, 10, 10, block_k=100)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 10])
def test_cuda_core_path_blocks_and_coverage(m):
    k, n = QWEN3_4B["down"]
    lp = plan_launch(m, n, k, path="cc", block_n=32, block_k=64)
    assert lp.path == "cc" and lp.block_m == min(8, 1 << (m - 1).bit_length())
    assert lp.grid_m * lp.block_m >= m
    assert covered(lp, k) == list(range(k))


def test_cuda_core_path_refuses_oversized_tiles_and_tc_needs_16_rows():
    with pytest.raises(ValueError):
        plan_launch(8, 2560, 2560, path="cc", block_n=128, block_k=256)
    with pytest.raises(ValueError):
        plan_launch(4, 2560, 2560, path="tc", block_m=4)

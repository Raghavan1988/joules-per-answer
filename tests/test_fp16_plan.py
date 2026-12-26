"""CPU-only checks for the FP16 weight path: bounds-check elision and block ordering."""
import pytest

from kernel.bench_fp16 import FULL, order
from kernel.w8a16 import plan_launch
from kernel.w8a16_fp16 import needs_mask


def test_full_blocks_need_no_mask():
    lp = plan_launch(8, 19456, 2560, block_n=64, block_k=128, split_k=1)
    assert needs_mask(19456, 2560, lp) == (False, False)


@pytest.mark.parametrize("n,k,want", [(528, 2560, (False, True)), (512, 2600, (True, False)), (528, 2600, (True, True))])
def test_partial_blocks_keep_masks(n, k, want):
    for sk in (1, 2):
        assert needs_mask(n, k, plan_launch(8, n, k, block_n=64, block_k=128, split_k=sk)) == want


def test_uneven_split_keeps_k_mask():
    lp = plan_launch(8, 512, 128 * 5, block_n=64, block_k=128, split_k=2)      # splits of 3 blocks run past K
    assert needs_mask(512, 128 * 5, lp)[0]


def test_every_round_runs_every_impl_once_in_a_new_order():
    rounds = [order(FULL, r) for r in range(4)]
    assert all(sorted(o) == sorted(FULL) for o in rounds)
    assert len({tuple(o) for o in rounds}) == 4

"""CPU-only checks of the Two-Pass Cauchy-Schwarz Filter's packing and error bound (kernel/head.py)."""
import pytest
torch = pytest.importorskip("torch")          # CI has no torch

from kernel.check_head_adversarial import at_midpoint, int4_exact_pair  # noqa: E402
from kernel.head import BOUND_UP, GROUP, ROUND, SUB, pack, slack, unpack  # noqa: E402


@pytest.fixture(scope="module")
def head():
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(208, 512, generator=g) * 0.03).to(torch.bfloat16)
    w[3] = 0
    w[5, 7] = 1.0                       # an outlier that dominates its group
    return pack(w)


def test_nibbles_round_trip_and_error_is_small(head):
    err = (unpack(head) - head.w.float()).norm() / head.w.float().norm()
    assert err < 0.12
    assert (unpack(head)[3] == 0).all()


def test_stored_norms_never_understate_the_error(head):
    n, k = head.w.shape
    true = (unpack(head) - head.w.float()).reshape(n, k // GROUP, GROUP).norm(dim=-1)
    assert (head.e.float() * head.e_unit)[:n, : k // GROUP].ge(true).all()


def test_bound_holds(head):
    n, k = head.w.shape
    x = torch.randn(64, k, generator=torch.Generator().manual_seed(1)) * 3
    norms = torch.zeros(64, 32)
    norms[:, : k // GROUP] = x.reshape(64, -1, GROUP).norm(dim=-1)
    norms[:, k // GROUP] = x.norm(dim=-1) * slack(k)
    bound = norms @ (head.e.float() * head.e_unit)[:n].t()
    assert ((x @ unpack(head).t() - x @ head.w.float().t()).abs() <= bound).all()


def test_stored_norms_also_cover_the_screen_rounding_allowance(head):
    n, k = head.w.shape
    g = k // GROUP
    true = (unpack(head) - head.w.float()).reshape(n, g, GROUP).norm(dim=-1)
    scale = head.s.float().transpose(1, 2).reshape(-1, g)[:n]
    assert (head.e.float() * head.e_unit)[:n, :g].ge(true + ROUND * scale).all()
    assert (head.e.float() * head.e_unit)[:n, g].ge(head.w.float().norm(dim=1)).all()


def survivors_and_winner(head, x):
    """The bound in plain PyTorch, as the five launches apply it: which 16-token blocks are rescored, and where the winner is."""
    n, k = head.w.shape
    g = k // GROUP
    f = x.float()
    x16 = f.clamp(-65504.0, 65504.0).to(torch.float16).float()
    norms = torch.zeros(len(x), 32)
    norms[:, :g] = x16.reshape(len(x), g, GROUP).norm(dim=-1) * 1.0001
    norms[:, g] = (f.square().sum(-1) + 1e-30).sqrt() * slack(k) + ((f - x16).square().sum(-1) + 1e-30).sqrt() * 1.0001
    acc = x16 @ unpack(head).t()
    e = (head.e.float() * head.e_unit)[:n]
    ub = (acc + norms @ e.t()).reshape(len(x), n // SUB, SUB).amax(-1)
    exact = (f.double() @ head.w.double().t()).float()
    r = exact.to(torch.bfloat16).float()
    lead = acc.argmax(1, keepdim=True)
    seed = (exact.gather(1, lead) - norms[:, g:g + 1] * e[:, g][lead]).to(torch.bfloat16).float()
    floor = seed - (seed.abs() / 256).clamp_min(1e-40)
    winner = torch.where(r == r.amax(1, keepdim=True), torch.arange(n), n).amin(1)
    return ~(ub < floor), winner


@pytest.mark.parametrize("scale", [2.0**-100, 2.0**-30, 2.0**-17, 1e-3, 1.0, 300.0, 2.0**12, 2.0**20, 2.0**100])
def test_the_winner_is_never_pruned(head, scale):
    n, k = head.w.shape
    gen = torch.Generator().manual_seed(2)
    err = (head.w.float() - unpack(head))[torch.randperm(n, generator=gen)[:64]]
    x = torch.cat([torch.randn(192, k, generator=gen) * 3, err * 4096, -err * 4096, head.w.float()[:32] * 64, torch.zeros(2, k)])
    x = (x * scale).to(torch.bfloat16)
    keep, winner = survivors_and_winner(head, x)
    assert keep.gather(1, (winner // SUB)[:, None]).all()


def test_a_bound_without_error_norms_does_prune_winners(head):
    """The mutant the test above must catch: with the error norms removed, some winner is ruled out."""
    n, k = head.w.shape
    broken = pack(head.w)
    broken.e[:, : k // GROUP] = 0
    gen = torch.Generator().manual_seed(2)
    err = (head.w.float() - unpack(head))[torch.randperm(n, generator=gen)[:64]]
    keep, winner = survivors_and_winner(broken, (err * 4096).to(torch.bfloat16))
    assert not keep.gather(1, (winner // SUB)[:, None]).all()


def test_the_tensor_core_factor_covers_what_tf32_drops(head):
    """The kernel sums the bound in TF32. Worst case: every norm truncated to 11 significant bits. BOUND_UP must make up for it."""
    gen = torch.Generator().manual_seed(3)
    norms = torch.rand(256, 32, generator=gen) * torch.logspace(-20, 6, 256)[:, None]
    tf32 = (norms.view(torch.int32) & ~0x1FFF).view(torch.float32)
    e = head.e.float()
    exact = norms.double() @ e.double().t()
    assert not ((tf32 @ e.t()).double() >= exact).all()               # without the factor the bound IS understated
    assert ((tf32 @ e.t()).double() * BOUND_UP >= exact).all()
    assert (1 - 2.0**-10) * (1 - 64 * 2.0**-24) * BOUND_UP > 1


def test_rejects_shapes_it_cannot_handle():
    with pytest.raises(ValueError):
        pack(torch.zeros(16, 100, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        pack(torch.zeros(17, 128, dtype=torch.bfloat16))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 1e6])
def test_weights_that_cannot_be_bounded_are_refused(bad):
    """Without the check one such weight turned the error norms of its whole group into zeros, for every token."""
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(4)) * 0.05
    w[5, 130] = bad
    with pytest.raises(ValueError, match="bounded"):
        pack(w.to(torch.bfloat16))


@pytest.mark.parametrize("k", [256, 2560, 3968])
def test_the_seed_floor_allows_for_another_summation_order(k):
    """
    The seed and the rescore add the same products in different orders. Near a BF16 rounding midpoint they round differently, so the
    seed's score is only safe as a floor after giving up slack(K) * ||x|| * ||w||.
    """
    gen = torch.Generator().manual_seed(5)
    w, sign = int4_exact_pair(k, gen, torch.device("cpu"))
    x = at_midpoint(w[40].float(), sign, 2048, gen)
    p = x.float() * w[40].float()                                     # exact: 8 + 8 bits fit in FP32
    in_order = torch.stack([p[:, i] for i in range(k)]).cumsum(0)[-1]
    in_steps = p.reshape(len(x), -1, 128).sum(-1).sum(-1)
    bf = lambda v: v.to(torch.bfloat16).float()                       # noqa: E731
    delta = slack(k) * x.float().norm(dim=1) * w[40].float().norm()
    for seed, rescore in ((in_order, in_steps), (in_steps, in_order)):
        assert (bf(seed - delta) <= bf(rescore)).all()
    assert (bf(in_order) > bf(in_steps)).any() or (bf(in_steps) > bf(in_order)).any()      # the hazard is real: without delta it fails

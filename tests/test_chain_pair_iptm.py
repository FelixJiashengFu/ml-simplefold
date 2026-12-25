"""``_chain_pair_iptm`` must return what ``calculate_iptm`` returns for the same pair of chains.

``compute_chain_pair_iptm_matrix`` used to call ``calculate_iptm`` once per pair of chains, which
built the whole (n, n, bins) slice of ``pae_prob`` for every pair. ``_chain_pair_iptm`` reads only
the two inter-chain blocks, the only entries the interface mask keeps. This file checks, on CPU,
that the two agree bit for bit on layouts chosen to break a careless rewrite: chains of very
different sizes, chains whose tokens are interleaved rather than contiguous, tokens without a
frame, a batch dimension, half-precision input, and non-default bin settings.

Bitwise equality is what is observed on CPU, not something PyTorch guarantees: on other backends
(MPS, CUDA) the bin sum may differ in the last float32 bits. The matrix only feeds the
``chain_pair_iptm`` and ``ligand_iptm`` entries of the confidence summary; the ranking score does
not use it.

Runs under pytest or on its own, from any directory and with torch as the only dependency::

    python tests/test_chain_pair_iptm.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simplefold2.confidence.metrics import (  # noqa: E402
    _chain_pair_iptm,
    calculate_iptm,
    compute_chain_pair_iptm_matrix,
    get_bin_centers,
)

MIN_BIN, MAX_BIN, NO_BINS = 0.0, 32.0, 64


def _random_case(n_tokens, asym_id, frame_prob, batch, seed, no_bins=NO_BINS, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    pae_prob = torch.softmax(torch.randn(batch + (n_tokens, n_tokens, no_bins), generator=g), dim=-1)
    has_frame = torch.rand(n_tokens, generator=g) < frame_prob
    return pae_prob.to(dtype), has_frame, asym_id


def _layouts():
    """(name, n_tokens, asym_id) covering contiguous, interleaved and lopsided chains."""
    yield "two contiguous chains", 24, torch.tensor([0] * 10 + [1] * 14)
    yield "three contiguous chains", 30, torch.tensor([0] * 12 + [1] * 9 + [2] * 9)
    yield "interleaved chains", 24, torch.arange(24) % 3
    yield "one token chain", 21, torch.tensor([0] * 20 + [1])
    yield "lopsided", 40, torch.tensor([0] * 37 + [1] * 2 + [2])
    yield "five chains", 35, torch.arange(35) // 7


def _reference_matrix(pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins, eps):
    """The matrix as it was computed before the rewrite: one ``calculate_iptm`` call per pair."""
    has_frame = has_frame.bool()
    chain_ids = torch.unique(asym_id[has_frame]).tolist()
    masks = [asym_id == cid for cid in chain_ids]
    n = len(chain_ids)
    matrix = torch.zeros(pae_prob.shape[:-3] + (n, n))
    for i in range(n):
        for j in range(i + 1, n):
            value = calculate_iptm(
                pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins,
                token_mask=masks[i] | masks[j], eps=eps,
            )
            matrix[..., i, j] = value
            matrix[..., j, i] = value
    return matrix, chain_ids


def test_matches_calculate_iptm():
    """Every pair of every layout, against the reference, bitwise. Seeds are the case index."""
    checked = 0
    cases = itertools.product(_layouts(), (1.0, 0.7, 0.35), ((), (1,), (3,)))
    bin_center = get_bin_centers(MIN_BIN, MAX_BIN, NO_BINS)
    for seed, ((name, n_tokens, asym_id), frame_prob, batch) in enumerate(cases):
        pae_prob, has_frame, asym_id = _random_case(n_tokens, asym_id, frame_prob, batch, seed)
        if not bool(has_frame.any()):
            continue
        for a, b in itertools.combinations(torch.unique(asym_id[has_frame]).tolist(), 2):
            mask_a, mask_b = asym_id == a, asym_id == b
            reference = calculate_iptm(
                pae_prob, has_frame, asym_id, MIN_BIN, MAX_BIN, NO_BINS,
                token_mask=mask_a | mask_b,
            )
            fast = _chain_pair_iptm(pae_prob, has_frame, mask_a, mask_b, bin_center)
            where = f"{name}, chains {a}/{b}, frame_prob={frame_prob}, batch={batch}, seed={seed}"
            assert fast.shape == reference.shape, (where, fast.shape, reference.shape)
            assert fast.dtype == reference.dtype, (where, fast.dtype, reference.dtype)
            assert torch.equal(fast, reference), (
                f"{where}: max abs diff {(fast - reference).abs().max().item():.3e}"
            )
            checked += 1
    assert checked > 50, f"only {checked} pairs checked"


def test_low_precision_and_double_input():
    """float16 and bfloat16 ``pae_prob`` give float32 results, float64 gives float64, as before."""
    asym_id = torch.tensor([0] * 12 + [1] * 9 + [2] * 9)
    bin_center = get_bin_centers(MIN_BIN, MAX_BIN, NO_BINS)
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        pae_prob, has_frame, _ = _random_case(30, asym_id, 0.8, (2,), seed=5, dtype=dtype)
        for a, b in itertools.combinations(range(3), 2):
            mask_a, mask_b = asym_id == a, asym_id == b
            reference = calculate_iptm(
                pae_prob, has_frame, asym_id, MIN_BIN, MAX_BIN, NO_BINS, token_mask=mask_a | mask_b
            )
            fast = _chain_pair_iptm(pae_prob, has_frame, mask_a, mask_b, bin_center)
            assert fast.dtype == reference.dtype, (dtype, fast.dtype, reference.dtype)
            assert torch.equal(fast, reference), (dtype, a, b)
        matrix = compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id)["matrix"]
        assert matrix.shape == (2, 3, 3), dtype


def test_matrix_matches_per_pair_reference():
    """The whole matrix, with bin settings and eps that differ from the defaults and chain ids
    that are neither contiguous nor start at zero, against the previous implementation."""
    asym_id = torch.tensor([7] * 11 + [0] * 6 + [3] * 8 + [12] * 5)
    for seed, (min_bin, max_bin, no_bins, eps) in enumerate(
        [(0.0, 32.0, 64, 1e-8), (0.0, 64.0, 32, 1e-8), (2.0, 30.0, 16, 1e-6)]
    ):
        pae_prob, has_frame, _ = _random_case(30, asym_id, 0.8, (2,), seed=100 + seed, no_bins=no_bins)
        reference, chain_ids = _reference_matrix(
            pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins, eps
        )
        out = compute_chain_pair_iptm_matrix(
            pae_prob, has_frame, asym_id, min_bin=min_bin, max_bin=max_bin, no_bins=no_bins, eps=eps
        )
        assert out["chain_ids"] == chain_ids
        assert torch.equal(out["matrix"], reference), (min_bin, max_bin, no_bins, eps)


def test_matrix_is_symmetric_with_zero_diagonal():
    pae_prob, has_frame, asym_id = _random_case(
        30, torch.tensor([0] * 12 + [1] * 9 + [2] * 9), 0.8, (2,), seed=7
    )
    out = compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id)
    matrix = out["matrix"]
    assert matrix.shape == (2, 3, 3)
    assert torch.equal(matrix, matrix.transpose(-1, -2))
    assert torch.equal(torch.diagonal(matrix, dim1=-2, dim2=-1), torch.zeros(2, 3))
    assert out["chain_ids"] == [0, 1, 2]


def test_chain_with_no_frame_is_dropped():
    asym_id = torch.tensor([0] * 10 + [1] * 10 + [2] * 10)
    has_frame = torch.ones(30, dtype=torch.bool)
    has_frame[20:] = False  # chain 2 has no frame at all
    g = torch.Generator().manual_seed(11)
    pae_prob = torch.softmax(torch.randn(1, 30, 30, NO_BINS, generator=g), dim=-1)
    out = compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id)
    assert out["chain_ids"] == [0, 1]
    assert out["matrix"].shape == (1, 2, 2)


def test_no_chain_has_a_frame():
    asym_id = torch.tensor([0] * 8 + [1] * 8)
    has_frame = torch.zeros(16, dtype=torch.bool)
    g = torch.Generator().manual_seed(13)
    pae_prob = torch.softmax(torch.randn(1, 16, 16, NO_BINS, generator=g), dim=-1)
    out = compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id)
    assert out["chain_ids"] == []
    assert out["matrix"].shape == (1, 0, 0)


def test_ligand_flags():
    asym_id = torch.tensor([0] * 20 + [1] * 4)
    is_ligand = torch.zeros(24, dtype=torch.bool)
    is_ligand[20:] = True
    has_frame = torch.ones(24, dtype=torch.bool)
    g = torch.Generator().manual_seed(17)
    pae_prob = torch.softmax(torch.randn(1, 24, 24, NO_BINS, generator=g), dim=-1)
    out = compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id, is_ligand=is_ligand)
    assert out["chain_is_ligand"] == [False, True]


def test_intra_chain_nan_is_never_read():
    """The one input on which the two differ, on purpose: ``calculate_iptm`` returns NaN when an
    intra-chain block holds NaN (``nan * 0``); ``_chain_pair_iptm`` never reads that block, so it
    returns what ``calculate_iptm`` returns for the same input with the NaN replaced."""
    asym_id = torch.tensor([0] * 12 + [1] * 9 + [2] * 9)
    pae_prob, has_frame, _ = _random_case(30, asym_id, 1.0, (1,), seed=3)
    dirty = pae_prob.clone()
    dirty[..., 2, 5, 7] = float("nan")  # tokens 2 and 5 are both in chain 0
    bin_center = get_bin_centers(MIN_BIN, MAX_BIN, NO_BINS)
    mask_a, mask_b = asym_id == 0, asym_id == 1
    reference_dirty = calculate_iptm(
        dirty, has_frame, asym_id, MIN_BIN, MAX_BIN, NO_BINS, token_mask=mask_a | mask_b
    )
    reference_clean = calculate_iptm(
        pae_prob, has_frame, asym_id, MIN_BIN, MAX_BIN, NO_BINS, token_mask=mask_a | mask_b
    )
    fast = _chain_pair_iptm(dirty, has_frame, mask_a, mask_b, bin_center)
    assert torch.isnan(reference_dirty).all()
    assert torch.equal(fast, reference_clean)


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"ok   {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {name}: {e}")
    raise SystemExit(1 if failures else 0)

"""A/B benchmark for the chain-pair ipTM rewrite.

Times the previous implementation (one ``calculate_iptm`` call per pair of chains, which
copies and weights the whole (n, n, bins) slice of ``pae_prob``) against the current one
(``_chain_pair_iptm``, which weights only the two inter-chain blocks), in a single process
and interleaved, so a loaded machine affects both the same way.

    python bench/bench_chain_pair_iptm.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing

from simplefold2.confidence.metrics import (  # noqa: E402
    _chain_pair_iptm,
    calculate_iptm,
    get_bin_centers,
)

MIN_BIN, MAX_BIN, NO_BINS = 0.0, 32.0, 64


def make_case(n_tokens: int, n_chains: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    pae_prob = torch.softmax(
        torch.randn(1, n_tokens, n_tokens, NO_BINS, generator=g), dim=-1
    )
    asym_id = torch.arange(n_tokens) * n_chains // n_tokens
    has_frame = torch.ones(n_tokens, dtype=torch.bool)
    return pae_prob, has_frame, asym_id


def old_matrix(pae_prob, has_frame, asym_id):
    chain_ids = torch.unique(asym_id[has_frame]).tolist()
    masks = [asym_id == cid for cid in chain_ids]
    out = []
    for i in range(len(chain_ids)):
        for j in range(i + 1, len(chain_ids)):
            out.append(
                calculate_iptm(
                    pae_prob, has_frame, asym_id, MIN_BIN, MAX_BIN, NO_BINS,
                    token_mask=masks[i] | masks[j],
                )
            )
    return torch.stack(out) if out else torch.zeros(0)


def new_matrix(pae_prob, has_frame, asym_id):
    chain_ids = torch.unique(asym_id[has_frame]).tolist()
    masks = [asym_id == cid for cid in chain_ids]
    bin_center = get_bin_centers(MIN_BIN, MAX_BIN, NO_BINS).to(pae_prob.device)
    out = []
    for i in range(len(chain_ids)):
        for j in range(i + 1, len(chain_ids)):
            out.append(_chain_pair_iptm(pae_prob, has_frame, masks[i], masks[j], bin_center))
    return torch.stack(out) if out else torch.zeros(0)


def best_of(fn, repeat):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    cases = [(330, 2), (1000, 8), (2000, 28), (3000, 28)]
    rows = []
    for n_tokens, n_chains in cases:
        pae_prob, has_frame, asym_id = make_case(n_tokens, n_chains)

        # one untimed run each, and an identical-results check before timing
        a = old_matrix(pae_prob, has_frame, asym_id)
        b = new_matrix(pae_prob, has_frame, asym_id)
        identical = bool(torch.equal(a, b))

        # interleaved, so drift in machine load hits both
        t_old = t_new = float("inf")
        for _ in range(args.repeat):
            t_old = min(t_old, best_of(lambda: old_matrix(pae_prob, has_frame, asym_id), 1))
            t_new = min(t_new, best_of(lambda: new_matrix(pae_prob, has_frame, asym_id), 1))

        row = {
            "tokens": n_tokens,
            "chains": n_chains,
            "pairs": n_chains * (n_chains - 1) // 2,
            "old_s": round(t_old, 4),
            "new_s": round(t_new, 4),
            "speedup": round(t_old / t_new, 2) if t_new else None,
            "identical": identical,
        }
        rows.append(row)
        print(json.dumps(row))

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"torch": torch.__version__, "repeat": args.repeat, "rows": rows}, f, indent=2)
        print(f"wrote {args.json}")

    if not all(r["identical"] for r in rows):
        raise SystemExit("results differ between the two implementations")


if __name__ == "__main__":
    main()

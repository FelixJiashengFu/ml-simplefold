"""Where the CPU time of a SimpleFold2 run goes, measured without model weights.

Three things are timed, all on inputs whose shapes match a real run:

1. ``denoiser``   one forward pass of the flow transformer, built from a bundled config with
                  randomly initialised weights (weights do not change the runtime). Multiplied
                  by the sampler's step count this is the cost the rest has to beat.
2. ``laplacian``  ``GraphLaplacian``, the bond-graph eigendecomposition of the featurization
                  pipeline, on synthetic token-bond graphs.
3. ``metrics``    the confidence metrics with Python-level loops over tokens or chain pairs:
                  ``build_ref_conformer_frames``, ``compute_chain_pair_iptm_matrix`` and
                  ``compute_has_clash``.

No weights are needed. ``metrics`` needs only torch; ``denoiser`` also einops and PyYAML;
``laplacian`` imports ``simplefold2.data.transforms``, which needs atomworks (with biotite and
rdkit) and scipy.

    python bench/profile_cpu_paths.py --device cpu --what all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench(fn, device, repeat=3, warmup=1):
    """Best of ``repeat`` wall-clock seconds, after ``warmup`` untimed runs."""
    for _ in range(warmup):
        fn()
    _sync(device)
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        best = min(best, time.perf_counter() - t0)
    return best


# ---------------------------------------------------------------- denoiser


def make_feats(n_tokens, atoms_per_token, device, bond_dim=256, n_chains=2):
    """A feature dict of the right shapes for ``BioMoleculeFlowTransformer.forward``.

    The values are not a real molecule; they only have to be well formed, because the cost of
    the forward pass depends on the shapes alone.
    """
    n_atoms = n_tokens * atoms_per_token
    g = torch.Generator().manual_seed(0)
    atom_to_token_map = torch.arange(n_atoms) // atoms_per_token
    chain = torch.arange(n_tokens) * n_chains // n_tokens

    feats = {
        "is_protein": torch.ones(1, n_tokens, dtype=torch.bool),
        "is_rna": torch.zeros(1, n_tokens, dtype=torch.bool),
        "is_dna": torch.zeros(1, n_tokens, dtype=torch.bool),
        "is_ligand": torch.zeros(1, n_tokens, dtype=torch.bool),
        "is_atomized": torch.zeros(1, n_tokens, dtype=torch.bool),
        "restype": torch.nn.functional.one_hot(
            torch.randint(0, 32, (n_tokens,), generator=g), num_classes=32
        ).unsqueeze(0),
        "token_bonds_laplacian": torch.zeros(1, n_tokens, bond_dim),
        "token_chiral_feats": torch.nn.functional.one_hot(
            torch.zeros(n_tokens, dtype=torch.long), num_classes=4
        ).float().unsqueeze(0),
        "residue_index": torch.arange(n_tokens).unsqueeze(0),
        "entity_id": chain.unsqueeze(0),
        "asym_id": chain.unsqueeze(0),
        "sym_id": torch.zeros(1, n_tokens, dtype=torch.long),
        "atom_to_token_map": atom_to_token_map.unsqueeze(0),
        "atom_to_token": torch.nn.functional.one_hot(
            atom_to_token_map, num_classes=n_tokens
        ).unsqueeze(0),
        "ref_pos": torch.randn(1, n_atoms, 3, generator=g) * 0.5,
        "ref_charge": torch.zeros(1, n_atoms),
        "ref_mask": torch.ones(1, n_atoms),
        "resolved_atom_mask": torch.ones(1, n_atoms),
        "is_atomized_atom_level": torch.zeros(1, n_atoms),
        "ref_element": torch.nn.functional.one_hot(
            torch.full((n_atoms,), 6), num_classes=128
        ).unsqueeze(0).float(),
        "ref_atom_name_chars": torch.nn.functional.one_hot(
            torch.randint(0, 64, (n_atoms, 4), generator=g), num_classes=64
        ).unsqueeze(0).float(),
        "ref_space_uid": atom_to_token_map.unsqueeze(0),
        "token_rep_atom_idxs": (torch.arange(n_tokens) * atoms_per_token).unsqueeze(0),
        "max_num_tokens": torch.tensor([n_tokens]),
        "atom_pad_mask": torch.ones(1, n_atoms, dtype=torch.bool),
    }
    return {k: v.to(device) for k, v in feats.items()}, n_atoms


def denoiser_bench(config_name, n_tokens, atoms_per_token, device, repeat, steps):
    from simplefold2.model.build import build_architecture, load_config
    from simplefold2.model.plm.dims import PLM_DIMS, parse_protein_lm

    config = load_config(config_name)
    arch = build_architecture(config).to(device).eval()
    for trunk in (arch.atom_encoder, arch.atom_decoder):
        # "flex" needs torch.compile and a C compiler; "sdpa" is the portable path
        trunk.local_attn_impl = "sdpa"

    feats, n_atoms = make_feats(
        n_tokens, atoms_per_token, device, bond_dim=config["architecture"].get("bond_dim", 256)
    )
    # the PLM states the architecture would mix: one raw (1, T, layers, dim) tensor per PLM
    dims = [PLM_DIMS[n] for n in parse_protein_lm(config["architecture"]["protein_lm"])]
    feats["esm_layers"] = [
        torch.randn(1, n_tokens, d["esm_num_layers"], d["esm_s_dim"], device=device) * 0.1
        for d in dims
    ]

    noised = torch.randn(1, n_atoms, 3, device=device)
    t = torch.full((1,), 0.5, device=device)

    latent = None

    def once():
        nonlocal latent
        with torch.no_grad():
            out = arch(noised_pos=noised, t=t, feats=feats, latent=latent)
        return out

    # first call fills the encoding-trunk latent, as the sampler's first step does
    with torch.no_grad():
        first = arch(noised_pos=noised, t=t, feats=feats, latent=None)
    latent = first["latent"]

    per_step = bench(once, device, repeat=repeat, warmup=1)
    n_params = sum(p.numel() for p in arch.parameters())
    return {
        "config": config_name,
        "params_M": round(n_params / 1e6, 1),
        "tokens": n_tokens,
        "atoms": n_atoms,
        "per_step_s": round(per_step, 4),
        "sampler_steps": steps,
        "one_sample_s": round(per_step * steps, 2),
    }


# ---------------------------------------------------------------- graph Laplacian


def synthetic_token_bonds(n_tokens, n_entities, ligand_size):
    """Token-bond adjacency of ``n_entities`` chain-like ligands of ``ligand_size`` tokens."""
    adj = torch.zeros(n_tokens, n_tokens, dtype=torch.bool)
    entity = torch.zeros(n_tokens, dtype=torch.long)
    pos = 0
    eid = 0
    while pos + ligand_size <= n_tokens and eid < n_entities:
        for i in range(pos, pos + ligand_size - 1):
            adj[i, i + 1] = True
            adj[i + 1, i] = True
        entity[pos : pos + ligand_size] = eid
        pos += ligand_size
        eid += 1
    entity[pos:] = eid
    return adj, entity


def laplacian_bench(cases, repeat):
    from simplefold2.data.transforms import GraphLaplacian

    tf = GraphLaplacian(n_eigenfuncs=256)
    rows = []
    for n_tokens, n_entities, ligand_size in cases:
        adj, entity = synthetic_token_bonds(n_tokens, n_entities, ligand_size)
        data = {"feats": {"token_bonds": adj, "entity_id": entity}}

        def once():
            tf.forward({"feats": dict(data["feats"])})

        dt = bench(once, torch.device("cpu"), repeat=repeat, warmup=1)
        rows.append(
            {
                "tokens": n_tokens,
                "entities": n_entities,
                "ligand_tokens": ligand_size,
                "edges": int(adj.sum()),
                "seconds": round(dt, 4),
            }
        )
    return rows


# ---------------------------------------------------------------- confidence metrics


def metrics_bench(n_tokens, n_chains, n_atomized, repeat, device):
    from simplefold2.confidence.metrics import (
        build_ref_conformer_frames,
        compute_chain_pair_iptm_matrix,
        compute_has_clash,
    )

    g = torch.Generator().manual_seed(0)
    asym_id = (torch.arange(n_tokens) * n_chains // n_tokens).to(device)
    atoms_per_token = 5
    n_atoms = n_tokens * atoms_per_token
    atom_to_token_map = (torch.arange(n_atoms) // atoms_per_token).to(device)
    ref_pos = (torch.randn(n_atoms, 3, generator=g) * 5).to(device)
    ref_space_uid = atom_to_token_map.clone()
    frame_atom_index = torch.stack(
        [
            torch.arange(n_tokens) * atoms_per_token,
            torch.arange(n_tokens) * atoms_per_token + 1,
            torch.arange(n_tokens) * atoms_per_token + 2,
        ],
        dim=-1,
    ).to(device)
    # mark the last n_atomized tokens as ligand/atomized: frame first == last
    frame_atom_index[-n_atomized:, 0] = frame_atom_index[-n_atomized:, 2]

    rows = {}
    rows["build_ref_conformer_frames_s"] = round(
        bench(
            lambda: build_ref_conformer_frames(
                ref_pos, ref_space_uid, frame_atom_index, atom_to_token_map, asym_id
            ),
            device,
            repeat=repeat,
        ),
        4,
    )

    pae_prob = torch.softmax(torch.randn(1, n_tokens, n_tokens, 64, generator=g), dim=-1).to(device)
    has_frame = torch.ones(n_tokens, dtype=torch.bool, device=device)
    is_ligand = torch.zeros(n_tokens, dtype=torch.bool, device=device)
    rows["chain_pair_iptm_s"] = round(
        bench(
            lambda: compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id, is_ligand=is_ligand),
            device,
            repeat=repeat,
        ),
        4,
    )

    coords = (torch.randn(1, n_atoms, 3, generator=g) * 20).to(device)
    atom_asym_id = asym_id[atom_to_token_map]
    atom_is_polymer = torch.ones(n_atoms, dtype=torch.bool, device=device)
    rows["has_clash_s"] = round(
        bench(
            lambda: compute_has_clash(coords, atom_asym_id, atom_is_polymer),
            device,
            repeat=repeat,
        ),
        4,
    )
    rows["tokens"] = n_tokens
    rows["chains"] = n_chains
    rows["atomized_tokens"] = n_atomized
    return rows


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--what", default="all", choices=("all", "denoiser", "laplacian", "metrics"))
    ap.add_argument("--config", default="sf2_155m")
    ap.add_argument("--tokens", type=int, default=330)
    ap.add_argument("--atoms-per-token", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    out = {
        "torch": torch.__version__,
        "device": str(device),
        "threads": torch.get_num_threads(),
    }

    if args.what in ("all", "denoiser"):
        out["denoiser"] = denoiser_bench(
            args.config, args.tokens, args.atoms_per_token, device, args.repeat, args.steps
        )
        print("denoiser:", json.dumps(out["denoiser"]))

    if args.what in ("all", "laplacian"):
        out["laplacian"] = laplacian_bench(
            [
                (330, 1, 31),        # kinase + ATP-sized ligand
                (1000, 4, 60),       # a few glycans
                (2000, 8, 120),      # ligand-heavy complex
                (4000, 16, 200),     # large assembly with many atomized entities
            ],
            args.repeat,
        )
        for row in out["laplacian"]:
            print("laplacian:", json.dumps(row))

    if args.what in ("all", "metrics"):
        out["metrics"] = [
            metrics_bench(330, 2, 30, args.repeat, device),
            metrics_bench(1000, 8, 100, args.repeat, device),
            metrics_bench(2000, 28, 200, args.repeat, device),
        ]
        for row in out["metrics"]:
            print("metrics:", json.dumps(row))

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()

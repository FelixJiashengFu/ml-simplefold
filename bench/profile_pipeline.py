"""Profile the CPU-side work of a SimpleFold2 prediction, without model weights.

Runs query parsing -> structure building -> featurization on the bundled examples and
reports the wall-clock time of the build and featurize stages of every query, plus a cProfile
breakdown of the hot functions. No network and no weights are needed: the denoiser never runs here.

    python bench/profile_pipeline.py [--input examples] [--repeat 1] [--top 25]
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing


def timed(label, fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0), label


def run_one(path, timings):
    from simplefold2.data.build import build_structure
    from simplefold2.data.featurize import featurize, model_inputs
    from simplefold2.data.query import load_queries, validate

    queries, dt, _ = timed("load", load_queries, path)
    timings.setdefault("load_queries", 0.0)
    timings["load_queries"] += dt

    rows = []
    for query in queries:
        t0 = time.perf_counter()
        validate(query)
        t_validate = time.perf_counter() - t0

        t0 = time.perf_counter()
        built = build_structure(query, smiles_to_ccd=True)
        t_build = time.perf_counter() - t0

        t0 = time.perf_counter()
        data = featurize(
            {"atom_array": built["atom_array"], "extra_info": built["extra_info"]}
        )
        t_feat = time.perf_counter() - t0

        t0 = time.perf_counter()
        base = model_inputs(data)
        t_inputs = time.perf_counter() - t0

        n_tokens = int(base["restype"].shape[0])
        n_atoms = int(base["ref_pos"].shape[0])
        rows.append(
            {
                "query": query.name,
                "tokens": n_tokens,
                "atoms": n_atoms,
                "validate_s": t_validate,
                "build_s": t_build,
                "featurize_s": t_feat,
                "model_inputs_s": t_inputs,
                "total_s": t_validate + t_build + t_feat + t_inputs,
            }
        )
    return rows


def stage_profile(path, top):
    """cProfile of build+featurize over every query of ``path``."""
    from simplefold2.data.build import build_structure
    from simplefold2.data.featurize import featurize, model_inputs
    from simplefold2.data.query import load_queries, validate

    queries = load_queries(path)

    def work():
        for query in queries:
            validate(query)
            built = build_structure(query, smiles_to_ccd=True)
            data = featurize(
                {"atom_array": built["atom_array"], "extra_info": built["extra_info"]}
            )
            model_inputs(data)

    pr = cProfile.Profile()
    pr.enable()
    work()
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(top)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=["examples"], nargs="+",
                    help="query files or directories (several may be given)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--no-profile", action="store_true")
    args = ap.parse_args()

    import logging

    logging.disable(logging.WARNING)

    paths = [Path(p) for p in args.input]
    timings = {}
    all_rows = []
    for _ in range(args.repeat):
        all_rows = [row for path in paths for row in run_one(path, timings)]

    width = max(len(r["query"]) for r in all_rows)
    print(f"{'query':<{width}}  {'tokens':>6} {'atoms':>6} {'build':>8} {'featurize':>10} {'total':>8}")
    for r in sorted(all_rows, key=lambda r: -r["total_s"]):
        print(
            f"{r['query']:<{width}}  {r['tokens']:>6} {r['atoms']:>6} "
            f"{r['build_s']:>7.2f}s {r['featurize_s']:>9.2f}s {r['total_s']:>7.2f}s"
        )
    total = sum(r["total_s"] for r in all_rows)
    print(f"\n{len(all_rows)} queries, {total:.2f}s of CPU-side preparation in total")

    if not args.no_profile:
        print("\n=== cProfile (cumulative) ===")
        for path in paths:
            print(stage_profile(path, args.top))


if __name__ == "__main__":
    sys.exit(main())

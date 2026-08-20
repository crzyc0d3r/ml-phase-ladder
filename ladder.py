"""Run the four-phase modeling ladder end to end.

The discipline: each phase's best model becomes the baseline the next phase
must beat, measured by the shared test-set HitRate@10. A phase that fails to
clear its baseline is reported as NOT JUSTIFIED -- its extra complexity has
not earned its keep, and the previous champion remains the model of record.

Usage:
    python ladder.py --seed 0
    python ladder.py --seed 3 --phases 1,2,4
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import data
import phase1_heuristic
import phase2_simple
import phase3_tuned
import phase4_complex
from evaluate import PhaseOutcome

K = 10
RUNNERS = {
    1: phase1_heuristic.run,
    2: phase2_simple.run,
    3: phase3_tuned.run,
    4: phase4_complex.run,
}
TITLES = {
    1: "Phase 1 - before ML: a non-ML heuristic (popularity)",
    2: "Phase 2 - simplest ML model: logistic regression, basic features",
    3: "Phase 3 - optimize the simple model: features + tuning + more data",
    4: "Phase 4 - complex model, only if it pays: matrix factorization",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI: --seed for the data generator, --phases for a subset like 1,2,3."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="data-generation seed (default 0)")
    parser.add_argument("--phases", type=str, default="1,2,3,4",
                        help="comma-separated subset of phases to run, e.g. 1,2,3")
    args = parser.parse_args(argv)
    try:
        phases = sorted({int(tok) for tok in args.phases.split(",") if tok.strip()})
    except ValueError:
        parser.error(f"--phases must be comma-separated integers, got {args.phases!r}")
    if not phases or any(p not in RUNNERS for p in phases):
        parser.error(f"--phases entries must be in {sorted(RUNNERS)}, got {args.phases!r}")
    args.phase_list = phases
    return args


def verdict_text(outcome: PhaseOutcome, champion: PhaseOutcome | None) -> tuple[str, float | None, str]:
    """Return (verdict, delta_hit_rate, printable line) vs the current champion."""
    if champion is None:
        return ("BASELINE", None,
                f"BASELINE ESTABLISHED - test HitRate@{K}={outcome.test.hit_rate:.4f} is the floor")
    delta = outcome.test.hit_rate - champion.test.hit_rate
    pct = 100.0 * delta / max(champion.test.hit_rate, 1e-9)
    if delta > 0:
        return ("JUSTIFIED", delta,
                f"JUSTIFIED - beat baseline '{champion.name}' by {delta:+.4f} "
                f"HitRate@{K} ({pct:+.1f}%)")
    return ("NOT JUSTIFIED", delta,
            f"NOT JUSTIFIED - did not beat baseline '{champion.name}' "
            f"({delta:+.4f} HitRate@{K}); keep the previous model")


def print_summary(rows: list[dict[str, Any]], champion: PhaseOutcome, intact: bool) -> None:
    """Render the final ladder table on stdout."""
    print()
    print("=" * 100)
    print("LADDER SUMMARY (test split)")
    print("=" * 100)
    header = (f"{'Phase':<6}{'Model':<40}{'HR@10':>8}{'P@10':>8}{'Cov@10':>8}"
              f"  {'vs baseline':<20}{'Verdict':<14}")
    print(header)
    print("-" * len(header))
    for row in rows:
        o: PhaseOutcome = row["outcome"]
        if row["delta"] is None:
            vs = "(floor)"
        else:
            pct = 100.0 * row["delta"] / max(row["baseline_hr"], 1e-9)
            vs = f"{row['delta']:+.4f} ({pct:+.1f}%)"
        print(f"{o.phase:<6}{o.name:<40}{o.test.hit_rate:>8.4f}{o.test.precision:>8.4f}"
              f"{o.test.coverage:>8.3f}  {vs:<20}{row['verdict']:<14}")
    print("-" * len(header))
    print(f"champion: phase {champion.phase} - {champion.name} "
          f"(test HitRate@{K}={champion.test.hit_rate:.4f})")
    print(f"ladder intact (every phase after the first beat its baseline): {intact}")


def write_reports(seed: int, rows: list[dict[str, Any]], champion: PhaseOutcome,
                  intact: bool, ds: data.Dataset) -> Path:
    """Write results/ladder_report.json and results/ladder_report.md."""
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    payload = {
        "seed": seed,
        "k": K,
        "dataset": ds.summary(),
        "ladder_intact": intact,
        "champion": {"phase": champion.phase, "name": champion.name,
                     "test_hit_rate": champion.test.hit_rate},
        "phases": [
            {
                "phase": row["outcome"].phase,
                "name": row["outcome"].name,
                "approach": row["outcome"].approach,
                "baseline": row["baseline_name"],
                "delta_hit_rate_vs_baseline": row["delta"],
                "verdict": row["verdict"],
                "val": asdict(row["outcome"].val),
                "test": asdict(row["outcome"].test),
                "details": row["outcome"].details,
            }
            for row in rows
        ],
    }
    (out_dir / "ladder_report.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                encoding="utf-8")

    md = [
        "# ML phase ladder report", "",
        f"- seed: {seed}",
        f"- dataset: {ds.summary()}",
        f"- champion: phase {champion.phase} - {champion.name} "
        f"(test HitRate@{K} = {champion.test.hit_rate:.4f})",
        f"- ladder intact: {intact}", "",
        f"| Phase | Model | HitRate@{K} | Precision@{K} | Coverage@{K} | vs baseline | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        o = row["outcome"]
        vs = "(floor)" if row["delta"] is None else f"{row['delta']:+.4f}"
        md.append(f"| {o.phase} | {o.name} | {o.test.hit_rate:.4f} | {o.test.precision:.4f} "
                  f"| {o.test.coverage:.3f} | {vs} | {row['verdict']} |")
    (out_dir / "ladder_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    """Run the requested phases in order, applying the baseline-ladder rule."""
    args = parse_args(argv)
    ds = data.generate(seed=args.seed)

    print("=" * 100)
    print(f"ML PHASE LADDER  (seed={args.seed}, K={K})")
    print(f"dataset: {ds.summary()}")
    print("rule: each phase must beat the best model so far on test "
          f"HitRate@{K}, or it is NOT JUSTIFIED")
    print("=" * 100)

    rows: list[dict[str, Any]] = []
    champion: PhaseOutcome | None = None
    for p in args.phase_list:
        print()
        print(f"--- {TITLES[p]} ---")
        outcome = RUNNERS[p](ds, seed=args.seed, verbose=True, k=K)
        verdict, delta, line = verdict_text(outcome, champion)
        print(f"  verdict: {line}")
        rows.append({
            "outcome": outcome,
            "delta": delta,
            "verdict": verdict,
            "baseline_name": champion.name if champion else None,
            "baseline_hr": champion.test.hit_rate if champion else None,
        })
        if champion is None or outcome.test.hit_rate > champion.test.hit_rate:
            champion = outcome

    assert champion is not None
    intact = all(row["verdict"] == "JUSTIFIED" for row in rows[1:])
    print_summary(rows, champion, intact)
    out_dir = write_reports(args.seed, rows, champion, intact, ds)
    print(f"reports written: {out_dir / 'ladder_report.json'} and {out_dir / 'ladder_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

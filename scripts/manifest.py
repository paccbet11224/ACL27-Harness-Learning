"""Maintainer utility. Rebuild after intentional input changes, not during replay."""

from pathlib import Path
import hashlib

base = Path(__file__).resolve().parents[1]
patterns = {
    "pilot_1214": ["out/*.jsonl"],
    "profile_1214": [
        "*replies.json",
        "raw/results*/*.jsonl",
        "raw/analysis_phase1/phase1_summary.json",
        "alfout/*.jsonl",
    ],
    "environment_1215/oracle_1216/h3": [
        "choices.json",
        "dev.csv",
        "dev.jsonl",
        "confirm.jsonl",
        "confirm[123]*.csv",
        "holdout_matrix.csv",
    ],
    "environment_1215/profile_1217": ["features.csv", "PLAN.md"],
    "environment_1215/a1_1217": ["PLAN.md"],
    "environment_1215/oracle_1216/public": ["panel.npz", "policies.json", "split.csv"],
}
paths = [
    p
    for d, pats in patterns.items()
    for pat in pats
    for p in (base / "experiments" / d).glob(pat)
]
if __name__ == "__main__":
    (base / "inputs.sha256").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(base)}\n"
            for p in sorted(set(paths))
        )
    )

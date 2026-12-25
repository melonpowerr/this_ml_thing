"""Join prediction logs and feedback logs into a labeled CSV for retraining."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from mi_mortality.reference import build_reference_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-log", default=str(ROOT / "data/logs/predictions.jsonl"))
    parser.add_argument("--feedback-log", default=str(ROOT / "data/logs/feedback.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data/feedback/retrain_feedback.csv"))
    parser.add_argument("--reference-stats", default=str(ROOT / "artifacts/reference_stats.json"))
    args = parser.parse_args()

    ref_stats = json.loads(Path(args.reference_stats).read_text(encoding="utf-8"))
    features_order = ref_stats["features"]

    preds: dict[str, dict] = {}
    pred_path = Path(args.predictions_log)
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("event") == "prediction" and rec.get("request_id"):
                preds[rec["request_id"]] = rec

    rows = []
    fb_path = Path(args.feedback_log)
    if fb_path.exists():
        for line in fb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            fb = json.loads(line)
            if fb.get("event") != "feedback":
                continue
            req_id = fb.get("request_id")
            pred = preds.get(req_id)
            if pred is None or "features" not in pred:
                continue
            label = fb.get("true_label")
            if label not in (0, 1):
                continue
            row = {c: pred["features"].get(c) for c in features_order}
            row["death"] = label
            rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        df = pd.DataFrame(rows, columns=features_order + ["death"])
        df.to_csv(out, index=False)
        print(f"Wrote {len(df)} labeled feedback rows to {out}")
    else:
        pd.DataFrame(columns=features_order + ["death"]).to_csv(out, index=False)
        print(f"No matched feedback rows; wrote empty file with schema: {out}")


if __name__ == "__main__":
    main()

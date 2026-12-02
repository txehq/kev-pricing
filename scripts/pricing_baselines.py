"""Baselines for per-candidate cost prediction on train_final.jsonl, same session split as scripts/pricing_to_kev.py.

    python scripts/pricing_baselines.py --src .../train_final.jsonl --split data/pricing/split.json --out runs/pricing-baselines

client_median  log cost = median log cost of the query's client in train (same value for every candidate)
gbdt           sklearn HistGradientBoostingRegressor on the structured query + candidate fields (no text content, only its
               length), trained on the chosen candidate of each train query, predicting every candidate
"""
import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regress_metrics import report  # noqa: E402

CATS = ("client", "model", "reasoning_effort")


def features(inp, c, vocab):
    s = inp["seconds_since_last_activity"]; mo = inp["max_output_tokens"]
    return [*(vocab[k].get(inp[k] or "", -1) for k in CATS),
            math.log(mo) if mo else np.nan, float(mo is None),
            math.log1p(inp["context_input_tokens_at_start"] or 0),
            math.log1p(s) if s is not None else np.nan, float(s is None), float(s is not None and s > 300), float(s == 0),
            math.log1p(len(inp["user_text"] or "")),
            c["price_prompt_usd_per_M"], c["price_cache_read_usd_per_M"], c["price_cache_write_usd_per_M"], c["price_completion_usd_per_M"],
            np.nan if c["cache_hit_rate"] is None else c["cache_hit_rate"], c["success_rate"], float(c["session_preferred"])]


def pred_rows(rows, fn):
    return [{"query_id": r["query_id"], "client": r["input"]["client"], "chosen_slot": r["label"]["chosen_slot"],
             "preferred_slot": next((i + 1 for i, c in enumerate(r["input"]["candidates"]) if c["session_preferred"]), None),
             "cost": r["label"]["total_cost_usd"], "pred_log": fn(r)} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    split = json.load(open(a.split))["split"]
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["label"]["total_cost_usd"] > 0]
    part = {s: [r for r in rows if split[r["query_id"]] == s] for s in ("train", "dev", "test")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    by_client = defaultdict(list)
    for r in part["train"]: by_client[r["input"]["client"]].append(math.log(r["label"]["total_cost_usd"]))
    glob = st.median(x for v in by_client.values() for x in v)
    med = {k: st.median(v) for k, v in by_client.items()}
    client_median = lambda r: [med.get(r["input"]["client"], glob)] * len(r["input"]["candidates"])

    vocab = {k: {v: i for i, v in enumerate(sorted({r["input"][k] or "" for r in part["train"]}))} for k in CATS}
    X = np.array([features(r["input"], r["input"]["candidates"][r["label"]["chosen_slot"] - 1], vocab) for r in part["train"]])
    y = np.array([math.log(r["label"]["total_cost_usd"]) for r in part["train"]])
    gb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                       categorical_features=[0, 1, 2], random_state=0)
    unseen_nan = lambda M: np.column_stack([np.where(M[:, :3] < 0, np.nan, M[:, :3]), M[:, 3:]]).astype(np.float64)   # unseen category -> missing
    gb.fit(unseen_nan(X), y)
    gbdt = lambda r: [float(v) for v in gb.predict(unseen_nan(np.array([features(r["input"], c, vocab) for c in r["input"]["candidates"]])))]

    summary = {}
    for name, fn in (("client_median", client_median), ("gbdt", gbdt)):
        for s in ("dev", "test"):
            preds = pred_rows(part[s], fn)
            (out / name).mkdir(exist_ok=True)
            with open(out / name / f"{s}_preds.jsonl", "w") as f:
                for p in preds: f.write(json.dumps(p) + "\n")
            rep = report(preds); (out / name / f"{s}_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
            summary[f"{name}/{s}"] = {**rep["chosen"], **{k: rep["diagnostics"].get(k) for k in ("chosen_predicted_cheapest", "median_pred_spread_log")}}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

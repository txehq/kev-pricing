"""Score a `kev.train --head regress` (or `--head tokens`) checkpoint on converted pricing records (scripts/pricing_to_kev.py).

    python scripts/regress_eval.py --run runs/pricing-options --data data/pricing/options/dev.jsonl --out runs/pricing-options/dev

Writes <out>/preds.jsonl (predicted log cost for every candidate) and <out>/report.json (scripts/regress_metrics.py).
Both layouts are read back to one prediction per candidate slot: `options` from the one question's K outputs (criteria
c1..cK in slot order), `questions` from question cI's single output.
--head tokens: each slot's 4 outputs are log1p token counts; its cost = sum(tokens x that candidate's prices) from
`_meta.prices` (data from pricing_to_kev.py --target tokens; --head tokratio: kev.model.ratio_tokens of its 5 outputs), so pred_log is still a log cost and the same report applies;
preds also keep pred_tokens, and report.json gains `tokens` (chosen-slot error per part, log1p units).
"""
import math
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regress_metrics import report  # noqa: E402

PARTS = ("prompt", "cache_read", "cache_write", "completion")


def token_metrics(rows):
    out = {}
    for j, k in enumerate(PARTS):
        e = [abs(math.log1p(r["pred_tokens"][r["chosen_slot"] - 1][j]) - math.log1p(r["true_tokens"][j])) for r in rows]
        out[k] = {"mae_log1p": round(sum(e) / len(e), 4), "median_ae_log1p": round(sorted(e)[len(e) // 2], 4),
                  "sum_true": sum(r["true_tokens"][j] for r in rows), "sum_pred": round(sum(r["pred_tokens"][r["chosen_slot"] - 1][j] for r in rows))}
    return out

from kev.checkpoint import Checkpoint  # noqa: E402
from kev.data import load_records, materialize  # noqa: E402
from kev.device import select  # noqa: E402
from kev.model import ratio_tokens, training_context  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_state", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = select(a.device)
    ck = Checkpoint(a.run)
    if ck.meta.head_type not in ("regress", "tokens", "tokratio", "tokshared"): raise SystemExit(f"{a.run}: head_type is {ck.meta.head_type!r}, not regress/tokens/tokratio/tokshared")
    tokens = ck.meta.head_type in ("tokens", "tokratio", "tokshared")
    tok, model = ck.load(dev)
    c = training_context(a.max_state)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad(), open(out / "preds.jsonl", "w") as f:
        for n, req in enumerate(load_records(a.data)):
            rec = materialize(req)
            enc = model.encode(tok, rec, strict=True, max_state=c["max_state"], max_branch=c["max_branch"])
            zs = model.forward_batch([enc], shared_prefix=True)[0]   # questions layout: the state once, each candidate row from it
            m = req["_meta"]
            if rec["questions"][0]["qid"] == "cost":   # options layout: one question, option cI is slot I
                q = rec["questions"][0]
                pred = [zs[0][q["keys"].index(f"c{i}")] for i in range(1, m["n_candidates"] + 1)]
            else:                                      # questions layout: question cI is slot I
                by_qid = {q["qid"]: z[0] for q, z in zip(rec["questions"], zs)}
                pred = [by_qid[f"c{i}"] for i in range(1, m["n_candidates"] + 1)]
            cost = next(q["cost"] for q in rec["questions"] if q.get("cost") is not None)
            row = {"query_id": m["query_id"], "client": m["client"], "chosen_slot": m["chosen_slot"], "preferred_slot": m["preferred_slot"], "cost": cost}
            if tokens:
                if ck.meta.head_type in ("tokratio", "tokshared"): toks = [[float(x) for x in ratio_tokens(p.float())] for p in pred]
                else: toks = [[max(math.expm1(float(x)), 0.0) for x in p] for p in pred]
                costs = [sum(t * pr for t, pr in zip(tk, prices)) / 1e6 for tk, prices in zip(toks, m["prices"])]
                row.update(pred_log=[math.log(max(c, 1e-12)) for c in costs], pred_tokens=[[round(t) for t in tk] for tk in toks],
                           true_tokens=next(q["tokens"] for q in rec["questions"] if q.get("tokens") is not None))
            else:
                row["pred_log"] = [float(p) for p in pred]
            rows.append(row); f.write(json.dumps(row) + "\n")
            if (n + 1) % 100 == 0: print(f"{n + 1} records", flush=True)
    rep = report(rows)
    if tokens: rep["tokens"] = token_metrics(rows)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: rep[k] for k in ("chosen", "diagnostics", "tokens") if k in rep}, indent=1))


if __name__ == "__main__":
    main()

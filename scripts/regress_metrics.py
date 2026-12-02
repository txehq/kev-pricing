"""Metrics for per-candidate cost predictions (shared by regress_eval.py and pricing_baselines.py).

A prediction file has one JSON object per query: {"query_id", "client", "chosen_slot", "preferred_slot", "cost",
"pred_log": [log cost predicted for slot 1..K]}. Only the chosen slot has a true cost, so accuracy is measured there;
the other slots are summarised as diagnostics (how the model ranks unobserved candidates), not scored.
"""
import json
import math
import statistics as st
import sys
from collections import defaultdict


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=v.__getitem__); r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]: j += 1
            for k in range(i, j + 1): r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y); mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def chosen_metrics(rows):
    y = [math.log(r["cost"]) for r in rows]; p = [r["pred_log"][r["chosen_slot"] - 1] for r in rows]
    err = [abs(a - b) for a, b in zip(p, y)]
    return {"n": len(rows), "mae_log": round(st.mean(err), 4), "median_ae_log": round(st.median(err), 4),
            "rmse_log": round(math.sqrt(st.mean(e * e for e in err)), 4), "spearman": round(spearman(p, y), 4),
            "within_2x": round(sum(e <= math.log(2) for e in err) / len(err), 4),
            "sum_true_usd": round(sum(r["cost"] for r in rows), 3), "sum_pred_usd": round(sum(math.exp(x) for x in p), 3)}


def diagnostics(rows):
    """How the unobserved candidates are predicted relative to the chosen one (log units, >0 = predicted dearer)."""
    multi = [r for r in rows if len(r["pred_log"]) > 1]
    if not multi: return {}
    gap = [st.mean(x for i, x in enumerate(r["pred_log"]) if i != r["chosen_slot"] - 1) - r["pred_log"][r["chosen_slot"] - 1] for r in multi]
    cheapest_is_chosen = sum(min(range(len(r["pred_log"])), key=r["pred_log"].__getitem__) == r["chosen_slot"] - 1 for r in multi)
    spread = [max(r["pred_log"]) - min(r["pred_log"]) for r in multi]
    pref = [r for r in multi if r.get("preferred_slot")]
    pref_gap = [st.mean(x for i, x in enumerate(r["pred_log"]) if i != r["preferred_slot"] - 1) - r["pred_log"][r["preferred_slot"] - 1] for r in pref]
    return {"multi_candidate_queries": len(multi), "mean_gap_others_minus_chosen": round(st.mean(gap), 4),
            "chosen_predicted_cheapest": round(cheapest_is_chosen / len(multi), 4), "median_pred_spread_log": round(st.median(spread), 4),
            "mean_gap_others_minus_preferred": round(st.mean(pref_gap), 4) if pref_gap else None, "queries_with_preferred": len(pref)}


def report(rows):
    out = {"chosen": chosen_metrics(rows), "diagnostics": diagnostics(rows)}
    by = defaultdict(list)
    for r in rows: by["slot1" if r["chosen_slot"] == 1 else "slot>1"].append(r)
    for r in rows: by["preferred_chosen" if r.get("preferred_slot") == r["chosen_slot"] else "preferred_not_chosen" if r.get("preferred_slot") else "no_preferred"].append(r)
    out["slices"] = {k: chosen_metrics(v) for k, v in sorted(by.items()) if len(v) >= 5}
    top = defaultdict(list)
    for r in rows: top[r["client"]].append(r)
    out["by_client"] = {k: chosen_metrics(v) for k, v in sorted(top.items(), key=lambda kv: -len(kv[1])) if len(v) >= 20}
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    print(json.dumps(report(rows), indent=1, ensure_ascii=False))

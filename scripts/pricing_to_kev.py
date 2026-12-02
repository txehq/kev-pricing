"""Convert train_final.jsonl (query total-cost data, one query + up to 8 candidate providers per line) into Kev labelled
requests for `kev.train --head regress`.

    python scripts/pricing_to_kev.py --src .../train_data/train_final.jsonl --out data/pricing

Writes <out>/split.json (session-level 80/10/10 split) and, for each layout, <out>/<layout>/{train,dev,test}.jsonl:

  options    the standard Kev form: one choice question, one option per candidate; label = chosen slot, `cost` = its
             total cost. On a hybrid base (Qwen3.5) options in one question run causally, so a later candidate sees the
             earlier ones; option order is shuffled every epoch by kev.train.
  questions  one single-option question per candidate. Questions never see each other, so each candidate's output depends
             only on the query and itself. train.jsonl keeps only the chosen candidate's question (the others carry no
             target, and dropping them gives the same gradients); dev/test keep every candidate, cost only on the chosen.

--target tokens (for `kev.train --head tokens`): the labelled question also carries `tokens` = the chosen candidate's
billed [prompt, cache_read, cache_write, completion] (label.tokens of train_final.jsonl) and asks for token counts;
`_meta.prices` keeps every candidate's 4 prices so an evaluation can turn predicted tokens into each candidate's cost.

Every record keeps `_meta.query_id`, `_meta.session_id`, `_meta.chosen_slot` and `_meta.n_candidates` for evaluation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

INSTR = "If this provider serves the query, how much will the user pay in total (USD)?"
INSTR_TOKENS = "If this provider serves the query, how many prompt, cache-read, cache-write and completion tokens will it bill?"
PARTS = ("prompt", "cache_read", "cache_write", "completion")


def fmt(x, nd=4):
    return "unknown" if x is None else f"{x:.{nd}g}"


def split_of(session_id, seed):
    h = int.from_bytes(hashlib.sha256(f"{seed}:{session_id}".encode()).digest()[:8], "big") / 2**64
    return "train" if h < 0.8 else "dev" if h < 0.9 else "test"


def state_of(inp, tok, max_user_tokens):
    s = inp["seconds_since_last_activity"]
    activity = ("no earlier activity in this session" if s is None else
                "a request in this session is still running" if s == 0 else
                f"{s:.0f} s since the last finished request ({'over' if s > 300 else 'within'} the 300 s cache window)")
    text = inp["user_text"] or ""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > max_user_tokens:   # keep the start and the end of very long inputs
        head, tail = max_user_tokens * 2 // 3, max_user_tokens - max_user_tokens * 2 // 3
        text = tok.decode(ids[:head]) + "\n[... truncated ...]\n" + tok.decode(ids[-tail:])
    return {"client": inp["client"], "model": inp["model"] or "unknown",
            "reasoning_effort": inp["reasoning_effort"] or "not set",
            "max_output_tokens": "not set" if inp["max_output_tokens"] is None else inp["max_output_tokens"],
            "context_tokens_at_start": inp["context_input_tokens_at_start"],
            "session_activity": activity,
            "user_text": text}


def option_of(c, preferred=True, knn=False):
    """preferred=False (--drop_preferred): the option text leaves out the session-preferred flag (ablation).
    knn=True (--knn): adds the candidate's knn_cache_hit_rate (expected cache hit rate for this query, train_final v2 field)."""
    return (f"price per 1M tokens (USD): prompt {fmt(c['price_prompt_usd_per_M'])}, cache read {fmt(c['price_cache_read_usd_per_M'])}, "
            f"cache write {fmt(c['price_cache_write_usd_per_M'])}, completion {fmt(c['price_completion_usd_per_M'])}; "
            f"recent cache hit rate {fmt(c['cache_hit_rate'], 2)}; "
            + (f"expected cache hit rate for this query {fmt(c['knn_cache_hit_rate'], 2)}; " if knn else "")
            + f"recent success rate {fmt(c['success_rate'], 2)}"
            + (f"; session preferred channel: {'yes' if c['session_preferred'] else 'no'}" if preferred else ""))


def convert(row, layout, split, tok, max_user_tokens, target="cost", preferred=True, knn=False):
    inp, lab = row["input"], row["label"]
    cands, chosen = inp["candidates"], lab["chosen_slot"]
    cost = lab["total_cost_usd"]
    if not (cost > 0 and math.isfinite(cost)): return None
    meta = {"query_id": row["query_id"], "session_id": row["session_id"], "chosen_slot": chosen, "n_candidates": len(cands), "client": inp["client"],
            "preferred_slot": next((i + 1 for i, c in enumerate(cands) if c["session_preferred"]), None)}
    instr, extra = INSTR, {}
    if target == "tokens":
        instr = INSTR_TOKENS
        extra = {"tokens": [lab["tokens"][k] for k in PARTS]}
        meta["prices"] = [[c[f"price_{k}_usd_per_M"] for k in PARTS] for c in cands]
    state = state_of(inp, tok, max_user_tokens)
    if layout == "options":
        q = {"type": "choice", "instructions": instr, "criteria": {f"c{i + 1}": option_of(c, preferred, knn) for i, c in enumerate(cands)},
             "label": f"c{chosen}", "cost": cost, **extra, "src": "pricing"}
        return {"state": state, "questions": {"cost": q}, "_meta": meta}
    slots = [chosen] if split == "train" else range(1, len(cands) + 1)
    qs = {f"c{i}": {"type": "choice", "instructions": instr, "criteria": {"c": option_of(cands[i - 1], preferred, knn)}, "label": "c",
                    "cost": cost if i == chosen else None, **(extra if i == chosen else {}), "src": "pricing"} for i in slots}
    return {"state": state, "questions": qs, "_meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--knn", action="store_true", help="add each candidate's knn_cache_hit_rate to the option text")
    ap.add_argument("--drop_preferred", action="store_true", help="ablation: leave the session-preferred flag out of the option text")
    ap.add_argument("--target", choices=("cost", "tokens"), default="cost", help="tokens: also write the chosen candidate's 4 token counts (needs label.tokens)")
    ap.add_argument("--max_user_tokens", type=int, default=7168, help="user_text longer than this keeps its first 2/3 and last 1/3")
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--base_revision", default="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base, revision=a.base_revision)
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    split = {r["query_id"]: split_of(r["session_id"], a.seed) for r in rows}
    sessions = {s: {r["session_id"] for r in rows if split[r["query_id"]] == s} for s in ("train", "dev", "test")}
    assert not (sessions["train"] & sessions["dev"]) and not (sessions["train"] & sessions["test"])
    (out / "split.json").write_text(json.dumps({"seed": a.seed, "src": str(Path(a.src).resolve()), "split": split}, indent=0))
    for layout in ("options", "questions"):
        (out / layout).mkdir(exist_ok=True)
        for s in ("train", "dev", "test"):
            recs = [x for r in rows if split[r["query_id"]] == s and (x := convert(r, layout, s, tok, a.max_user_tokens, a.target, not a.drop_preferred, a.knn))]
            with open(out / layout / f"{s}.jsonl", "w", encoding="utf-8") as f:
                for x in recs: f.write(json.dumps(x, ensure_ascii=False) + "\n")
            print(f"{layout}/{s}: {len(recs)} records, {len(sessions[s])} sessions")


if __name__ == "__main__":
    main()

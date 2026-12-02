"""Predict every candidate's billed tokens and cost for raw queries with a `--head tokshared` / `tokratio` checkpoint.

    python scripts/pricing_predict.py --run runs/pricing-toks-options-ep4 --queries q.jsonl [--out answers.jsonl]

Each input line is a query in train_final.jsonl's form: {"query_id": ..., "input": {...query fields, "candidates": [...]}}
(a "label", if present, is ignored). Each output line:

    {"query_id", "input_tokens", "output_tokens",                    # the query's predicted totals (shared by all candidates)
     "candidates": [{"slot", "shares": {prompt, cache_read, cache_write}, "tokens": {...4 parts}, "cost_usd"}, ...],
     "cheapest_slot"}                                                  # argmin predicted cost (ties -> lowest slot)

The record is built exactly as scripts/pricing_to_kev.py --target tokens builds it (same state, option text and
instruction), so the model sees what it was trained on. The option text must match the training data's: it is read
from <run>/pricing_format.json ({"drop_preferred": bool, "knn": bool}, i.e. the pricing_to_kev.py flags the training data
was built with) and can be overridden with --drop_preferred / --keep_preferred / --knn / --no_knn.
`--device cpu` works without a GPU (much slower).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1:][:1] == ["cpu"]:
    # causal_conv1d / flash-linear-attention (setup_env.sh) are CUDA-only and transformers calls them even on CPU; hiding
    # them makes it use its (slower, equivalent) PyTorch reference implementation instead
    for _m in ("causal_conv1d", "fla"): sys.modules[_m] = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pricing_to_kev import INSTR_TOKENS, PARTS, option_of, state_of  # noqa: E402

from kev.checkpoint import Checkpoint  # noqa: E402
from kev.data import materialize  # noqa: E402
from kev.device import select  # noqa: E402
from kev.model import ratio_tokens, training_context  # noqa: E402


def ensure_weights(run):
    """The repo stores adapter_model.safetensors as adapter_model.safetensors.part-NN (small pushes); join them on first use
    and check the sha256 recorded in adapter_model.safetensors.sha256. No-op when the file already exists."""
    import hashlib
    run = Path(run); target = run / "adapter_model.safetensors"
    parts = sorted(run.glob("adapter_model.safetensors.part-*"))
    if target.exists() or not parts: return
    tmp = target.with_suffix(".safetensors.tmp"); h = hashlib.sha256()
    with open(tmp, "wb") as out:
        for p in parts:
            b = p.read_bytes(); h.update(b); out.write(b)
    want = (run / "adapter_model.safetensors.sha256").read_text().split()[0] if (run / "adapter_model.safetensors.sha256").exists() else None
    if want and h.hexdigest() != want:
        tmp.unlink(); raise SystemExit(f"{target}: joined {len(parts)} parts but sha256 {h.hexdigest()} != {want} (incomplete clone?)")
    tmp.rename(target); print(f"joined {len(parts)} parts -> {target}", file=sys.stderr)


def request_of(row, tok, max_user_tokens, preferred=True, knn=False):
    inp = row["input"]; cands = inp["candidates"]
    q = {"type": "choice", "instructions": INSTR_TOKENS, "criteria": {f"c{i + 1}": option_of(c, preferred, knn) for i, c in enumerate(cands)},
         "label": "c1", "src": "predict"}   # materialize needs a label; it is never used here
    return {"state": state_of(inp, tok, max_user_tokens), "questions": {"cost": q}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--queries", required=True, help="jsonl of queries in train_final.jsonl's form")
    ap.add_argument("--out", default="-")
    ap.add_argument("--max_state", type=int, default=8192)
    ap.add_argument("--max_user_tokens", type=int, default=7168)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--drop_preferred", dest="drop_preferred", action="store_true", default=None, help="option text without the session-preferred flag")
    ap.add_argument("--keep_preferred", dest="drop_preferred", action="store_false")
    ap.add_argument("--knn", dest="knn", action="store_true", default=None, help="option text with knn_cache_hit_rate")
    ap.add_argument("--no_knn", dest="knn", action="store_false")
    a = ap.parse_args()
    fmt_file = Path(a.run) / "pricing_format.json"
    fmt = json.loads(fmt_file.read_text()) if fmt_file.exists() else {}
    if a.drop_preferred is None: a.drop_preferred = bool(fmt.get("drop_preferred", False))
    if a.knn is None: a.knn = bool(fmt.get("knn", False))
    if not fmt_file.exists(): print(f"warning: {fmt_file} not found; option text: drop_preferred={a.drop_preferred} knn={a.knn}", file=sys.stderr)
    ensure_weights(a.run)
    ck = Checkpoint(a.run)
    if ck.meta.head_type not in ("tokratio", "tokshared"): raise SystemExit(f"{a.run}: head_type {ck.meta.head_type!r} is not tokratio/tokshared")
    tok, model = ck.load(select(a.device)); model.eval()
    c = training_context(a.max_state)
    if a.out != "-": Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out = sys.stdout if a.out == "-" else open(a.out, "w")
    with torch.no_grad():
        for line in open(a.queries, encoding="utf-8"):
            if not line.strip(): continue
            row = json.loads(line); cands = row["input"]["candidates"]
            rec = materialize(request_of(row, tok, a.max_user_tokens, preferred=not a.drop_preferred, knn=a.knn)); q = rec["questions"][0]
            enc = model.encode(tok, rec, strict=True, max_state=c["max_state"], max_branch=c["max_branch"])
            z = model.forward_batch([enc], shared_prefix=True)[0][0].float()
            res = []
            for i, cand in enumerate(cands, start=1):
                zi = z[q["keys"].index(f"c{i}")]; toks = [float(x) for x in ratio_tokens(zi)]; share = torch.softmax(zi[1:4], -1)
                cost = sum(t * cand[f"price_{k}_usd_per_M"] for t, k in zip(toks, PARTS)) / 1e6
                res.append({"slot": i, "shares": {k: round(float(s), 3) for k, s in zip(PARTS[:3], share)},
                            "tokens": {k: round(t) for k, t in zip(PARTS, toks)}, "cost_usd": round(cost, 6)})
            first = res[0]["tokens"]
            out.write(json.dumps({"query_id": row.get("query_id"), "input_tokens": sum(first[k] for k in PARTS[:3]),
                                  "output_tokens": first["completion"], "candidates": res,
                                  "cheapest_slot": min(res, key=lambda r: (r["cost_usd"], r["slot"]))["slot"]}, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()

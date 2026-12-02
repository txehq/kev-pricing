#!/usr/bin/env bash
# Train + dev-eval one layout. Usage: bash scripts/pricing_run.sh <layout: options|questions> <gpu> [extra kev.train args]
# env: HEAD=regress|tokens|tokratio|tokshared (default regress), DATA_DIR (default data/pricing; tokens: data/pricing_tokens),
#      RUN_PREFIX (default pricing; tokens: pricing-tok), RUN_SUFFIX (e.g. -ep4)
set -euo pipefail
cd "$(dirname "$0")/.."; [ -f env.sh ] && source env.sh >/dev/null   # optional local env (proxy, caches)
layout=$1; gpu=$2; shift 2
head=${HEAD:-regress}
if [ "$head" = tokens ]; then data=${DATA_DIR:-data/pricing_tokens}; prefix=${RUN_PREFIX:-pricing-tok};
elif [ "$head" = tokratio ]; then data=${DATA_DIR:-data/pricing_tokens}; prefix=${RUN_PREFIX:-pricing-tokr};
elif [ "$head" = tokshared ]; then data=${DATA_DIR:-data/pricing_tokens}; prefix=${RUN_PREFIX:-pricing-toks}; else data=${DATA_DIR:-data/pricing}; prefix=${RUN_PREFIX:-pricing}; fi
out=runs/$prefix-$layout${RUN_SUFFIX:-}
export CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1
python -m kev.train --head $head --data $data/$layout/train.jsonl \
  --base Qwen/Qwen3.5-0.8B-Base --base_revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --init_from jaredpalmer/kev-0.8b@9a45d25eb2ab761841196625383fa1dff0e56c1e \
  --max_state 8192 --lr 1e-4 --head_lr 1e-3 --epochs 2 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda \
  --out $out "$@"
python scripts/regress_eval.py --run $out --data $data/$layout/dev.jsonl --out $out/dev

#!/bin/bash
# Round 3 (release-clean): train eng->pap, then pap->eng, then evaluate v0 vs round 3 (dev-best and end-of-epoch).
cd /home/manny/GitHub/Papiamento-ML
PY=.venv/bin/python
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RESUME_EN=${RESUME_EN:-}
set -o pipefail

mkdir -p checkpoints/round3_en2pap checkpoints/round3_pap2en checkpoints/hyps
echo "[$(date +%T)] train en2pap"
$PY nmt/train.py --model checkpoints/release_en2pap/final_epoch1 --train data/processed/round3_en2pap.tsv \
  --dev data/splits/dev_r3.tsv --out checkpoints/round3_en2pap --epochs 1 --lr 3e-5 --eval_steps 500 \
  --batch 8 --accum 4 --freeze_embed --eng2pap_only bt ${RESUME_EN:+--resume $RESUME_EN} >> checkpoints/round3_en2pap/train.log 2>&1 || { echo "en2pap FAILED"; exit 1; }

echo "[$(date +%T)] train pap2en"
$PY nmt/train.py --model checkpoints/release_pap2en/final --train data/processed/round3_pap2en.tsv \
  --dev data/splits/dev_r3.tsv --out checkpoints/round3_pap2en --epochs 1 --lr 3e-5 --eval_steps 300 \
  --batch 8 --accum 4 --freeze_embed > checkpoints/round3_pap2en/train.log 2>&1 || { echo "pap2en FAILED"; exit 1; }

last() { ls -d "$1"/checkpoint-* | sort -t- -k2 -n | tail -1; }
EN_LAST=$(last checkpoints/round3_en2pap); PE_LAST=$(last checkpoints/round3_pap2en)
cp checkpoints/round3_en2pap/final/tokenizer* "$EN_LAST"/ 2>/dev/null; cp checkpoints/round3_pap2en/final/tokenizer* "$PE_LAST"/ 2>/dev/null
echo "[$(date +%T)] eval (en last=$EN_LAST, pap last=$PE_LAST)"

J=checkpoints/round3_eval.jsonl
for pair in "v0_en2pap:checkpoints/release_en2pap/final_epoch1" "r3_en2pap_best:checkpoints/round3_en2pap/final" "r3_en2pap_last:$EN_LAST"; do
  name=${pair%%:*}; model=${pair#*:}
  for set in flores_devtest everyday_test native_en2pap; do
    echo "== $name $set"
    $PY nmt/evaluate.py --model $model --data data/splits/$set.tsv --show 0 --directions eng2pap --json $J --name $name.$set \
      --hyps_out checkpoints/hyps/$name.$set 2>&1 | grep -E "BLEU|chrF"
  done
  echo "== $name calnum"
  $PY nmt/evaluate.py --model $model --data data/processed/round2/calnum_check2.tsv --show 0 --directions eng2pap --json $J \
    --name $name.calnum --hyps_out checkpoints/hyps/$name.calnum 2>&1 | grep -E "BLEU"
  echo "== $name probes"
  $PY nmt/probe_r3.py --model $model --name $name --json checkpoints/round3_probes.jsonl 2>&1 | grep -v Warning
done
for pair in "v0_pap2en:checkpoints/release_pap2en/final" "r3_pap2en_best:checkpoints/round3_pap2en/final" "r3_pap2en_last:$PE_LAST"; do
  name=${pair%%:*}; model=${pair#*:}
  for set in flores_devtest everyday_test native_pap2en; do
    echo "== $name $set"
    $PY nmt/evaluate.py --model $model --data data/splits/$set.tsv --show 0 --directions pap2eng --json $J --name $name.$set \
      --hyps_out checkpoints/hyps/$name.$set 2>&1 | grep -E "BLEU|chrF"
  done
done
echo "== aruban rate"
CUDA_VISIBLE_DEVICES="" $PY nmt/aruban_rate.py checkpoints/hyps/{v0_en2pap,r3_en2pap_best,r3_en2pap_last}.{flores_devtest,everyday_test}.eng2pap.tsv 2>&1 | grep -v Warning
echo "== native corrections (hyps)"
for f in checkpoints/hyps/*native*; do echo "-- $f"; cut -f1,3 "$f"; done
echo "[$(date +%T)] ROUND3 DONE"

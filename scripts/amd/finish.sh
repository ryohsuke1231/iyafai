# Runs next to main_pkm: (1) at step >= SWITCH, stop it (SIGTERM saves) and resume with 16k windows, 30% long documents
# (same tokens per step); (2) when it is done: long-context eval of the final model and of the step-9k snapshot -> all.done
# (K6 guard.sh then pulls everything and asks for the droplet to be destroyed by hand).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai
R=$WS/runs; SWITCH=${SWITCH:-69000}
step() { grep -o "'step': [0-9]*" $R/main_pkm.out | tail -n 1 | grep -o "[0-9]*"; }
if [ ! -f $R/long_stage.started ]; then
  while [ "$(step)" -lt $SWITCH ] 2>/dev/null; do [ -f $R/main_pkm.done ] && break; sleep 60; done
  P=$(pgrep -f "m iyafai.v4.lm --out $R/main_pkm")
  if [ -n "$P" ]; then
    kill -TERM $P; while pgrep -f "m iyafai.v4.lm --out $R/main_pkm" >/dev/null; do sleep 5; done
    echo "long stage from step $(step) at $(date -u)" > $R/long_stage.started
    SEQ=16384 BATCH=2 ACCUM=2 LONG=0.3 nohup bash scripts/amd/pretrain_pkm.sh > /dev/null 2>&1 &
  fi
fi
while [ ! -f $R/main_pkm.done ]; do sleep 120; done
export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 TORCH_BLAS_PREFER_HIPBLASLT=0
for c in $R/main_pkm/ckpt.pt $R/main_lm_s9k.pt; do
  python3 scripts/v4_longeval.py --ckpt $c --T 32768 --n 24 --chunk 4096 --out $R/main_longeval.jsonl >> $R/main_longeval.out 2>&1
done
touch $R/all.done

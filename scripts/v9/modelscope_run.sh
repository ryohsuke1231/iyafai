#!/bin/bash
# iyafai experiments on a ModelScope free notebook (paste one line into the notebook terminal).
#   GPU instance:  bash <(curl -sL https://raw.githubusercontent.com/ryohsuke1231/iyafai/main/scripts/v9/modelscope_run.sh) gpu
#   CPU instance:  bash <(curl -sL https://raw.githubusercontent.com/ryohsuke1231/iyafai/main/scripts/v9/modelscope_run.sh) cpu
# Runs in the background (nohup), so closing the browser tab does not stop it. Every step is skipped
# once it has finished, so running the same line again after a stop continues the list.
# Limits seen in reports: one session ends after 10 h, an idle instance stops after 1 h; steps are sized to fit.
# Results: /mnt/workspace/iyafai_runs (summary.txt is the short version). Only synthetic data is used.
MODE=${1:-gpu}
W=/mnt/workspace; [ -d $W ] || W=$HOME
R=$W/iyafai_runs; mkdir -p $R
if [ "$2" != "--inner" ]; then
  cd $W
  if [ -d iyafai/.git ]; then git -C iyafai pull -q; else git clone -q --depth 1 https://github.com/ryohsuke1231/iyafai.git; fi
  nohup bash $W/iyafai/scripts/v9/modelscope_run.sh $MODE --inner > $R/run_$MODE.log 2>&1 &
  echo "started (pid $!). progress: tail -f $R/run_$MODE.log   summary: cat $R/summary.txt"
  exit 0
fi
set -x
cd $W/iyafai
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q "transformers==5.27.1" accelerate bitsandbytes 2>&1 | tail -n 2
[ $MODE = gpu ] && { pip install -q fla-core==0.6.1 --no-deps 2>&1 | tail -n 2; python -c "import fla" || echo "fla not available: slow path"; }
getm() {  # $1 = repo id (same name on ModelScope and Hugging Face)
  d=$W/models/$(basename $1)
  [ -f $d/config.json ] || modelscope download --model $1 --local_dir $d || huggingface-cli download $1 --local-dir $d
  echo $d
}
step() {  # $1 = name, rest = command; skipped when done
  n=$1; shift
  [ -f $R/$n/DONE ] && { echo "skip $n"; return; }
  mkdir -p $R/$n; echo "== $(date) $n"; "$@" --out $R/$n > $R/$n/log.txt 2>&1; rc=$?
  [ $rc = 0 ] && touch $R/$n/DONE
  echo "$n rc=$rc $(tail -n 1 $R/$n/log.txt | cut -c1-400)" >> $R/summary.txt
}
X=scripts/v9/x_trace.py
if [ $MODE = gpu ]; then
  M4=$(getm Qwen/Qwen3.5-4B-Base | tail -n 1)
  # 4B body in bf16 with full batch (the 8 GB GPU elsewhere only fits 4-bit, batch 12)
  step x4b_wb_rn_bf16   python $X --model $M4 --layers 11,21 --device cuda --batch 32 --arm wb --steps 10000 --eval-every 2500 --rand-names
  step x4b_probe_bf16   python $X --model $M4 --layers 11,21 --device cuda --batch 32 --arm probe --steps 8000 --eval-every 4000 --rand-names
  M9=$(getm Qwen/Qwen3.5-9B-Base | tail -n 1)
  # does a bigger body help the workbench? (4-bit 9B)
  step x9b_wb_rn        python $X --model $M9 --layers 11,21 --device cuda --load4bit --batch 24 --eval-batch 8 --arm wb --steps 10000 --eval-every 2500 --rand-names
  step x9b_probe        python $X --model $M9 --layers 11,21 --device cuda --load4bit --batch 24 --eval-batch 8 --arm probe --steps 8000 --eval-every 4000 --rand-names
else
  export OMP_NUM_THREADS=8
  step xchar_rf05_s1    python $X --arm wbchar --device cpu --steps 60000 --batch 32 --eval-every 5000 --rand-names --rand-frac 0.5 --seed 1
  step xwgm_wgl_s1      python scripts/v9/x_wgm.py --model wgl --steps 8000 --eval-every 500 --threads 8 --seed 1
fi
echo "all done $(date)" >> $R/summary.txt

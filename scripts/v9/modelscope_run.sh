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
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q "transformers==5.27.1" accelerate bitsandbytes 2>&1 | tail -n 2
[ $MODE = gpu ] && { pip install -q fla-core==0.6.1 --no-deps 2>&1 | tail -n 2; python -c "import fla" || echo "fla not available: slow path"; }
getm() {  # $1 = repo id; anonymous file-by-file download (the notebook's own ModelScope login gave 401)
  d=$W/models/$(basename $1); mkdir -p $d
  [ -f $d/.complete ] || python - $1 $d <<'PY' && touch $d/.complete
import json, os, sys, urllib.request
repo, d = sys.argv[1], sys.argv[2]
base = "https://www.modelscope.cn/api/v1/models/%s/repo/files?Revision=master&Recursive=True" % repo
files = json.load(urllib.request.urlopen(base))["Data"]["Files"]
for f in files:
    p = os.path.join(d, f["Path"])
    if f.get("Type") == "tree" or (os.path.exists(p) and os.path.getsize(p) == f["Size"]):
        continue
    os.makedirs(os.path.dirname(p), exist_ok=True)
    url = "https://www.modelscope.cn/models/%s/resolve/master/%s" % (repo, f["Path"])
    print("get", f["Path"], f["Size"], flush=True)
    urllib.request.urlretrieve(url, p + ".part"); os.replace(p + ".part", p)
PY
  [ -f $d/.complete ] || { echo "download failed: $1" >> $R/summary.txt; exit 1; }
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
  M4=$(getm Qwen/Qwen3.5-4B-Base | tail -n 1); [ -f $M4/config.json ] || exit 1
  # 4B body in bf16 with full batch (the 8 GB GPU elsewhere only fits 4-bit, batch 12)
  step x4b_wb_rn_lr5    python $X --model $M4 --layers 11,21 --device cuda --batch 32 --arm wb --lr 5e-4 --steps 10000 --eval-every 2500 --rand-names
  step x4b_probe_bf16   python $X --model $M4 --layers 11,21 --device cuda --batch 32 --arm probe --steps 8000 --eval-every 4000 --rand-names
  M9=$(getm Qwen/Qwen3.5-9B-Base | tail -n 1); [ -f $M9/config.json ] || exit 1
  # does a bigger body help the workbench? (4-bit 9B)
  step x9b_wb_rn_lr5    python $X --model $M9 --layers 11,21 --device cuda --load4bit --batch 24 --eval-batch 8 --arm wb --lr 5e-4 --steps 10000 --eval-every 2500 --rand-names
  step x9b_probe        python $X --model $M9 --layers 11,21 --device cuda --load4bit --batch 24 --eval-batch 8 --arm probe --steps 8000 --eval-every 4000 --rand-names
else
  export OMP_NUM_THREADS=8
  step xchar_rf05_s1    python $X --arm wbchar --device cpu --steps 60000 --batch 32 --eval-every 5000 --rand-names --rand-frac 0.5 --seed 1
  step xwgm_wgl_s1      python scripts/v9/x_wgm.py --model wgl --steps 8000 --eval-every 500 --threads 8 --seed 1
  # (lr 2e-3 made the 4B workbench diverge; 5e-4 learns)
  step xwgm_wgl_s2      python scripts/v9/x_wgm.py --model wgl --steps 8000 --eval-every 1000 --threads 8 --seed 2
  step xchar_l16_s4     python $X --arm wbchar --device cpu --steps 30000 --lmax 16 --batch 32 --eval-every 5000 --rand-names --rand-frac 0.5 --seed 4
fi
echo "all done $(date)" >> $R/summary.txt

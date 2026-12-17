# Long-context A/B (owner request 2), small: continue ab_none (H8 d768, trained at 1k) for 60M tokens with 1k windows
# (control) or 8k windows with half of the rows inside one long document; then loss by position up to 16k (v4_longeval).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs
while [ ! -f $R/ab_pkm4k/done ]; do sleep 60; done          # HBM: wait for the PKM A/B to finish
C="--init-from $R/ab_none/ckpt.pt --preset H8 --d 768 --heads 12 --tokens 3.6e8 --opt muon --lr 3e-4 --sched wsd --warmup 500
   --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
run lc_short --seq 1024 --batch 32 &
sleep 90; run lc_long --seq 8192 --batch 4 --long-frac 0.5 &
wait
for n in ab_none lc_short lc_long; do
  python3 scripts/v4_longeval.py --ckpt $R/$n/ckpt.pt --T 16384 --n 24 --out $R/lc_eval.jsonl >> $R/lc_eval.out 2>&1
done
touch $R/lc_ab.done

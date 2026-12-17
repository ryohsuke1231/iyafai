# Waste 3 (docs/EFFICIENCY_PLAN.md): forward-only reading. Continue ab_none like lc_long (8k windows, half inside long
# docs, wsd 3e-4) but read the first 75% of each window without gradient (state carried) and learn on the last 25%.
# Per window: 2N*6k + 6N*2k = 24k N vs 48k N  -> ng_eqflop sees 2x the windows of lc_long for the same FLOPs.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs
C="--init-from $R/ab_none/ckpt.pt --preset H8 --d 768 --heads 12 --opt muon --lr 3e-4 --sched wsd --warmup 500
   --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda --seq 8192 --batch 4 --long-frac 0.5"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
run ng_eqflop --tokens 4.2e8 --nograd-frac 0.75 &
sleep 90; run ng_eqtok --tokens 3.6e8 --nograd-frac 0.75 &
wait
for n in ng_eqflop ng_eqtok; do
  python3 scripts/v4_longeval.py --ckpt $R/$n/ckpt.pt --T 16384 --n 24 --out $R/lc_eval.jsonl >> $R/lc_eval.out 2>&1
done
touch $R/w3_ab.done

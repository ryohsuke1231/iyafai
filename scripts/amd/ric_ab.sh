# RIC A/B (docs/EFFICIENCY_PLAN.md §3): continue H8em (d768, 0.5B tokens) with retrieval-in-context windows (ric_*)
# or plain random windows of the same length (base_*), then ric_eval (plain / ric / shuf / prev) on 2000 val windows.
# ECM: tokens base needs to reach ric's loss / ric's tokens (base at 100M, 200M, 400M).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; D=$WS/ric
while [ ! -f $D/train_info.json ] || [ ! -f $D/val_info.json ]; do sleep 60; done
C="--init-from $R/lm_H8em/ckpt.pt --fresh --preset H8 --d 768 --heads 12 --opt muon --lr 3e-4 --sched wsd --warmup 300
   --seq 1540 --batch 16 --accum 2 --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
ev() { python3 scripts/ric_eval.py --ckpt $1 --ric $D --n 2000 --tag $2 >> $R/ric_eval.jsonl 2>> $R/ric_eval.err; }
ev $R/lm_H8em/ckpt.pt H8em &
run ric_100M --tokens 1e8 --ric $D &
sleep 90; run base_100M --tokens 1e8 &
wait
ev $R/ric_100M/ckpt.pt ric_100M; ev $R/base_100M/ckpt.pt base_100M
run base_200M --tokens 2e8 &
sleep 90; run ric_200M --tokens 2e8 --ric $D &
wait
ev $R/base_200M/ckpt.pt base_200M; ev $R/ric_200M/ckpt.pt ric_200M
run base_400M --tokens 4e8
ev $R/base_400M/ckpt.pt base_400M
touch $R/ric_ab.done

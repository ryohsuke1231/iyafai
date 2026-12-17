# Engram A/B (DeepSeek conditional memory, src/iyafai/v4/engram.py): continue H8em like base_* in ric_ab.sh
# (same data, schedule, seq 1540) with hashed 2/3-gram tables after blocks p1 and p4 (2 x 8 x 2^19 rows x 64 = 537M
# table params, zero-init output = identical to H8em at step 0). Eval: ric_eval on the same val windows.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; D=$WS/ric
C="--init-from $R/lm_H8em/ckpt.pt --fresh --preset H8 --d 768 --heads 12 --opt muon --lr 3e-4 --sched wsd --warmup 300
   --seq 1540 --batch 16 --accum 2 --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda
   --eng-blocks p1,p4"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
ev() { python3 scripts/ric_eval.py --ckpt $1 --ric $D --n 2000 --tag $2 >> $R/ric_eval.jsonl 2>> $R/ric_eval.err; }
run eng_100M --tokens 1e8 && ev $R/eng_100M/ckpt.pt eng_100M
run eng_200M --tokens 2e8 && ev $R/eng_200M/ckpt.pt eng_200M
touch $R/eng_ab.done

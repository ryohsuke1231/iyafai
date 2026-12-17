# Waste 1 (Rho-1 token selection): continue H8em like base_100M (ric_ab.sh) but learn only the 60% of tokens with the
# highest excess loss vs a reference (base_400M = "previous generation"). ECM vs base_100/200/400M; extra cost = ref fwd.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; D=$WS/ric
C="--init-from $R/lm_H8em/ckpt.pt --fresh --preset H8 --d 768 --heads 12 --opt muon --lr 3e-4 --sched wsd --warmup 300
   --seq 1540 --batch 16 --accum 2 --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda"
n=rho_100M; mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C --tokens 1e8 --rho-ref $R/base_400M/ckpt.pt --rho-keep 0.6 >> $R/$n.out 2>&1 && touch $R/$n/done
python3 scripts/ric_eval.py --ckpt $R/$n/ckpt.pt --ric $D --n 2000 --tag $n >> $R/ric_eval.jsonl 2>> $R/ric_eval.err
touch $R/w1_rho.done

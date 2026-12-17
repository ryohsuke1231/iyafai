# MI300X main pretraining (stage 1 of scripts/vast/v4_main.sh only; later stages are decided after the fix runs).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=${V4_FUSED:-1}
R=$WS/runs
[ -f $R/main_lm.done ] && exit 0
python3 -m iyafai.v4.lm --out $R/main_lm --preset M500 --d 1536 --heads 12 --tokens 5e9 --seq 2048 --batch 16 --accum 2 \
  --eval-every 5000 --eval-n 200 --opt muon --ternary-from 0.8 --sched wsd --emb-init $WS/data/mix_v1_k64/qwen4b_emb64.npy \
  --lr 6e-4 --warmup 2000 --mem-frac 0.25 --save-min 10 --threads 8 --compile --device cuda >> $R/main_lm.out 2>&1 && touch $R/main_lm.done

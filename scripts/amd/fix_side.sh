# MI300X side job next to the main pretraining: the four fix runs one after another (one extra GPU process).
# rocBLAS everywhere: with hipBLASLt GEMMs, 4+ processes sharing the GPU deadlocked (2026-12-16 analysis).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0
R=$WS/runs; LM=$R/lm_H8em/ckpt.pt
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 "$@" --out $R/$n --device cuda >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
run fix_cart_lm -m iyafai.v4.cart --lm $LM --modes incontext,snapshot,memnet --mn-kd 1 --gate --gate-aux 0.1 \
  --unk-frac 0.3 --q-w 0.1 --k-train 1,2,4 --k-eval 1,2,4 --batch 16 --lr 3e-4 --minutes 90 --eval-every 3000 --eval-n 300 --eval-bs 10 --threads 4
run fix_cart_named -m iyafai.v4.cart --data biosn --d 512 --heads 8 --modes incontext,snapshot --k-train 1,2,4 \
  --k-eval 1,2,4 --batch 16 --lr 5e-4 --minutes 150 --eval-every 3000 --eval-n 300 --eval-bs 10 --threads 4
run fix_think_codi -m iyafai.v4.think --lm $LM --mode codi --rand-k --K 6 --teacher-min 30 --kd-ok --cur-teacher \
  --batch 32 --lr 3e-4 --minutes 100 --max-steps 12000 --eval-every 3000 --threads 4
run fix_think_nocot -m iyafai.v4.think --lm $LM --mode nocot --batch 32 --lr 3e-4 --minutes 100 --max-steps 12000 --eval-every 3000 --threads 4
touch $R/fix.done

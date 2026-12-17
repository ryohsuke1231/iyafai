# Memory-layer A/B (owner request 1): same small hybrid core (H8 d768, like lm_H8em) without memory, with a 1M-row and a
# 16.7M-row product-key table (memlayer.py, layers p2,p5). Three processes in parallel next to the main run.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0
R=$WS/runs; TOK=${TOK:-3e8}
C="--preset H8 --d 768 --heads 12 --tokens $TOK --seq 1024 --batch 32 --opt muon --lr 1e-3 --warmup 500 --eval-every 2500 --eval-n 100
   --emb-init $WS/data/mix_v1_k64/qwen4b_emb64.npy --save-min 10 --threads 3 --compile --device cuda"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
run ab_none --mem-cap 0.10 &
sleep 60; run ab_pkm1k --mem-cap 0.11 --mem-keys 1024 --mem-blocks p2,p5 &
sleep 60; run ab_pkm4k --mem-cap 0.25 --mem-keys 4096 --mem-blocks p2,p5 &
wait; touch $R/pkm_ab.done

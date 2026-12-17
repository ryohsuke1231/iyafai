# Engram from scratch (the paper's setting) vs ab_none / ab_pkm4k (pkm_ab.sh): same args, + hashed n-gram tables p1,p4.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0
R=$WS/runs
C="--preset H8 --d 768 --heads 12 --tokens 3e8 --seq 1024 --batch 32 --opt muon --lr 1e-3 --warmup 500 --eval-every 2500 --eval-n 100
   --emb-init $WS/data/mix_v1_k64/qwen4b_emb64.npy --save-min 10 --threads 3 --compile --device cuda"
n=ab_engs2; mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C --eng-blocks p1,p4 --eng-sparse --eng-opt rmsprop --eng-lr 5e-3 >> $R/$n.out 2>&1 && touch $R/$n/done

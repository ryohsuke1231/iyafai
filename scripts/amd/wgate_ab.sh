# Erase/write decoupling (V4_WGATE=1, layers.py) vs ab_none, same args (pkm_ab.sh). Runs after the Engram RMSprop A/B
# (keep main + 1 side job on the MI300X).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0
R=$WS/runs
while [ ! -f $R/ab_engs2/done ]; do sleep 60; done
C="--preset H8 --d 768 --heads 12 --tokens 3e8 --seq 1024 --batch 32 --opt muon --lr 1e-3 --warmup 500 --eval-every 2500 --eval-n 100
   --emb-init $WS/data/mix_v1_k64/qwen4b_emb64.npy --save-min 10 --threads 3 --compile --device cuda"
n=ab_wgate; mkdir -p $R/$n && V4_WGATE=1 python3 -m iyafai.v4.lm --out $R/$n $C --mem-cap 0.10 >> $R/$n.out 2>&1 && touch $R/$n/done

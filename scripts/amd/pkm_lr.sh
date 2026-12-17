# PKM table learning-rate sweep (the A/B gain at lr 1e-2 was small; row-wise AdaGrad decays the step quickly), one run at a
# time next to the main run. Same setup as ab_pkm4k (H8 d768, 3e8 tokens, 16.7M rows, p2,p5). Compare with ab_none / ab_pkm4k.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0
R=$WS/runs
C="--preset H8 --d 768 --heads 12 --tokens 3e8 --seq 1024 --batch 32 --opt muon --lr 1e-3 --warmup 500 --eval-every 2500 --eval-n 100
   --emb-init $WS/data/mix_v1_k64/qwen4b_emb64.npy --save-min 10 --mem-save-min 60 --threads 3 --compile --device cuda --mem-keys 4096 --mem-blocks p2,p5"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
run ab_pkm4k_lr3e2 --mem-lr 3e-2
run ab_pkm4k_lr1e1 --mem-lr 1e-1
touch $R/pkm_lr.done

# Waste 2: latent chunk reading (patchlm.py, K=8, H8 d768 core on chunk latents) at the same training FLOPs as ab_none
# (3e8 tokens of the plain H8 d768: fwd 224 MFLOP/token vs 96 -> 7e8 tokens). Same val windows as lm.py val_loss.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs
while [ ! -f $R/w1_rho.done ]; do sleep 60; done
n=patch_k8; mkdir -p $R/$n && python3 -m iyafai.v4.patchlm --out $R/$n --K 8 --tokens 7e8 --seq 1024 --batch 32 --lr 1e-3 --eval-every 2500 --compile >> $R/$n.out 2>&1 && touch $R/$n/done
touch $R/w2_patch.done

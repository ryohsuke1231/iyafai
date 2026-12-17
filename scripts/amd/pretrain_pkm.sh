# Main pretraining continued WITH the large product-key memory (owner request 1): weights/step from main_lm's checkpoint
# (non-strict: memory layers start as a no-op, Wo = 0), fresh optimizer, one shared 4096^2 x 1536 bf16 table (52 GB HBM)
# read by blocks p3 and c3. Fused DeltaNet path. Resumable (own checkpoint + mem/ table in main_pkm).
# Long-context stage: SEQ=16384 BATCH=2 ACCUM=2 LONG=0.5 bash scripts/amd/pretrain_pkm.sh   (same tokens per step)
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=${V4_FUSED:-1}
R=$WS/runs
[ -f $R/main_pkm.done ] && exit 0
SEQ=${SEQ:-2048}; BATCH=${BATCH:-16}; ACCUM=${ACCUM:-2}; LONG=${LONG:-0}
python3 -m iyafai.v4.lm --out $R/main_pkm --init-from $R/main_lm/ckpt.pt --preset M500 --d 1536 --heads 12 --tokens ${TOK:-5e9} \
  --seq $SEQ --batch $BATCH --accum $ACCUM --long-frac $LONG \
  --eval-every 5000 --eval-n 200 --opt muon --ternary-from 0.8 --sched wsd --emb-init $WS/data/mix_v1_k64/qwen4b_emb64.npy \
  --lr 6e-4 --warmup 2000 --mem-frac 0.25 --save-min 10 --threads 8 --compile --device cuda \
  --mem-keys ${MEMK:-4096} --mem-blocks ${MEMB:-p3,c3} --mem-lr ${MEMLR:-1e-2} --mem-save-min 30 >> $R/main_pkm.out 2>&1 && touch $R/main_pkm.done

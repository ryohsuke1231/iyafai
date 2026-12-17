# E-NOTE (2026-12-17, owner idea "Think = internal state + word notepad"): one model learns to write every m-th step
# (m in 1,2,3,4 and 0 = no notes) on the procedural tasks, from H8em; compare with fix_think_codi / fix_think_nocot (same LM,
# batch, lr, 12k steps). Side job next to main_pkm (one extra GPU process at most).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0
R=$WS/runs; LM=$R/lm_H8em/ckpt.pt
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 "$@" --out $R/$n --device cuda >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
run note_h8 -m iyafai.v4.think --lm $LM --mode note --note-ms 1,2,3,4,0 --track-start --dmax 12 \
  --batch 32 --lr 3e-4 --minutes 150 --max-steps 12000 --eval-every 3000 --threads 4
touch $R/note.done

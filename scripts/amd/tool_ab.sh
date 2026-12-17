# Self-decided retrieval (docs/EFFICIENCY_PLAN.md §6). base_400M has never seen the call format, so:
# 1 label: retrieve docs for 60k text windows + 30k QA train pairs (scores with base are only for reference)
# 2 warm_400M: forced calls everywhere (results masked, 20% distractors) so the model learns to read results
# 3 score with warm_400M -> gain per sample;  4 pack (call where gain >= tau) -> tool_400M from warm_400M
# ctrl_400M: base_400M + the same number of plain tokens (fair free-text comparison). Evals: tool_eval.py.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; W=$WS; TAU=${TAU:-0.1}
C="--fresh --preset H8 --d 768 --heads 12 --opt muon --lr 3e-4 --sched wsd --warmup 200
   --seq 1024 --batch 16 --accum 2 --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
TB="python3 scripts/tool_build.py"
[ -f $W/tool_lab/samples.pkl ] || $TB label --ckpt $R/base_400M/ckpt.pt --ric $W/ric_wiki --dense $W/dense_wiki --out $W/tool_lab --n-lm 60000 --n-qa 30000 >> $R/tool_ab.err 2>&1
[ -f $W/tool_warm/train_tok.npy ] || $TB pack --lab $W/tool_lab --out $W/tool_warm --force >> $R/tool_ab.err 2>&1
run warm_400M --init-from $R/base_400M/ckpt.pt --ric $W/tool_warm --ric-frac 0.7 --tokens 5e7
[ -f $W/tool_lab2/samples.pkl ] || $TB score --lab $W/tool_lab --ckpt $R/warm_400M/ckpt.pt --out $W/tool_lab2 >> $R/tool_ab.err 2>&1
[ -f $W/tool_data/train_tok.npy ] || $TB pack --lab $W/tool_lab2 --out $W/tool_data --tau $TAU --tau-qa $TAU >> $R/tool_ab.err 2>&1
run tool_400M --init-from $R/warm_400M/ckpt.pt --ric $W/tool_data --ric-frac 0.5 --tokens 1e8
run ctrl_400M --init-from $R/base_400M/ckpt.pt --tokens 1.5e8
for t in base_400M ctrl_400M warm_400M tool_400M; do
  python3 scripts/tool_eval.py --ckpt $R/$t/ckpt.pt --ric $W/ric_wiki --dense $W/dense_wiki --tag $t --out $R/tool_eval.jsonl \
    --samples $R/tool_gen_$t.json >> $R/tool_ab.err 2>&1
done
touch $R/tool_ab.done

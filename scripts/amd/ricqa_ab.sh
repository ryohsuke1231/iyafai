# Open-book vs closed-book QA training at equal compute (40M tokens, half QA windows, half normal text), from base_100M.
# Eval on held-out JA wiki QA: no retrieval / BM25 retrieval / oracle retrieval (ja_wikiqa chunks never retrieved).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; O=$R/ricqa.jsonl
C="--init-from $R/base_100M/ckpt.pt --fresh --preset H8 --d 768 --heads 12 --opt muon --lr 3e-4 --sched wsd --warmup 200
   --seq 1540 --batch 16 --accum 2 --tokens 4e7 --ric-frac 0.5 --eval-every 100000 --eval-n 100 --save-min 10 --threads 4 --compile --device cuda"
run() { n=$1; shift; [ -f $R/$n/done ] || { mkdir -p $R/$n && python3 -m iyafai.v4.lm --out $R/$n $C "$@" >> $R/$n.out 2>&1 && touch $R/$n/done; }; }
q() { python3 scripts/ric_qa.py --ckpt $1 --ric $WS/ric_wiki --n 500 --exclude ja_wikiqa --tag $2 --out $O "${@:3}" >> $R/ricqa.err 2>&1; }
run qa_open --ric $WS/ricqa_open &
sleep 90; run qa_closed --ric $WS/ricqa_closed &
wait
for t in qa_open qa_closed base_100M; do q $R/$t/ckpt.pt $t; q $R/$t/ckpt.pt $t:oracle --oracle; done
touch $R/ricqa.done

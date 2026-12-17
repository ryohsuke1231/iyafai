# JA wiki QA with the dense retriever (multilingual-e5-small over 26.5M Wikipedia chunks) vs BM25 (ricqa.jsonl).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; O=$R/ricqa.jsonl
q() { python3 scripts/ric_qa.py --ckpt $1 --ric $WS/ric_wiki --dense $WS/dense_wiki --n 500 --tag $2 --out $O "${@:3}" >> $R/ricqa.err 2>&1; }
for t in qa_open base_400M base_100M; do q $R/$t/ckpt.pt dense:$t; done
q $R/qa_open/ckpt.pt dense_oracle:qa_open --oracle
touch $R/dense_qa.done

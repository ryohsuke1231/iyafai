# QA follow-up: training curve of the answer loss (base 100/200/400M) for ECM, oracle retrieval upper bound, M500.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; O=$R/ric_diag.jsonl
q() { python3 scripts/ric_qa.py --ckpt $1 --ric $WS/ric_wiki --n 500 --tag $2 --out $O "${@:3}" >> $R/ric_diag.err 2>&1; }
q $R/base_200M/ckpt.pt qa_wiki:base_200M
q $R/eng_100M/ckpt.pt qa_wiki:eng_100M
for t in H8em base_100M ric_100M; do
  ck=$R/$t/ckpt.pt; [ $t = H8em ] && ck=$R/lm_H8em/ckpt.pt
  q $ck qa_oracle:$t --oracle
done
q $R/main_lm/ckpt.pt qa_wiki:M500
q $R/main_lm/ckpt.pt qa_oracle:M500 --oracle
while [ ! -f $R/base_400M/done ]; do sleep 60; done
q $R/base_400M/ckpt.pt qa_wiki:base_400M
q $R/base_400M/ckpt.pt qa_oracle:base_400M --oracle
touch $R/ric_qa_more.done

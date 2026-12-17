# RIC diagnostics (eval only): can the cores copy from near-duplicates (dup filter off)? does a bigger core (M500)
# read retrieved text zero-shot? Wikipedia store for val loss and JA wiki QA.
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai && export PYTHONPATH=src V4_DATA=$WS/data/mix_v1_k64 TORCH_BLAS_PREFER_HIPBLASLT=0 V4_FUSED=1
R=$WS/runs; O=$R/ric_diag.jsonl
[ -f $WS/ric/val_nodup_info.json ] || python3 scripts/ric_build.py windows --out $WS/ric --split val --n 2000 --workers 8 --dup-thr 1.01 --suffix _nodup
declare -A CK=([H8em]=$R/lm_H8em/ckpt.pt [base_100M]=$R/base_100M/ckpt.pt [ric_100M]=$R/ric_100M/ckpt.pt [M500]=$R/main_lm/ckpt.pt)
for t in H8em base_100M ric_100M M500; do
  python3 scripts/ric_eval.py --ckpt ${CK[$t]} --ric $WS/ric --split val_nodup --n 1000 --tag nodup:$t >> $O 2>> $R/ric_diag.err
  python3 scripts/ric_eval.py --ckpt ${CK[$t]} --ric $WS/ric_wiki --n 1000 --tag wiki:$t >> $O 2>> $R/ric_diag.err
  python3 scripts/ric_qa.py --ckpt ${CK[$t]} --ric $WS/ric_wiki --n 500 --tag qa_wiki:$t --out $O >> $R/ric_diag.err 2>&1
done
python3 scripts/ric_eval.py --ckpt $R/main_lm/ckpt.pt --ric $WS/ric --n 1000 --tag val:M500 >> $O 2>> $R/ric_diag.err
touch $R/ric_diag.done

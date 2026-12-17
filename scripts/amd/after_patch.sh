# Run the RMSprop sparse-Engram A/B only after patch_k8 (keep main + 1 side job: 3 processes froze the GPU 3 times).
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
cd $WS/iyafai
while [ ! -f $WS/runs/patch_k8/done ]; do sleep 60; done
rm -rf $WS/runs/ab_engs2
bash scripts/amd/eng_scratch_sparse2.sh > $WS/runs/eng_scratch_sparse2.log 2>&1

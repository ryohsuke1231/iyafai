# AMD Developer Cloud (MI300X, ROCm PyTorch image) setup for iyafai v4. Run on the VM: bash scripts/amd/setup.sh
# Then: python scripts/amd/check.py  (fla Triton kernel == PyTorch chunk form? speed?)  -> sets V4_FLA=0 if not OK
WS=${WS:-/workspace}   # work dir (repo in $WS/iyafai, data in $WS/data, runs in $WS/runs)
set -e
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
pip install -q numpy tokenizers einops
pip install -q --no-deps flash-linear-attention==0.6.1 || echo "fla install failed -> PyTorch path"
touch $WS/setup.done 2>/dev/null || touch setup.done

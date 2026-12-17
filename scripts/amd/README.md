# AMD Developer Cloud (MI300X) — iyafai v4 main run

Credit: $100 (≈ 38 h at $2.59/h, or ≈ 50 h at $1.99/h), expires 30 days after deposit. Powered-off droplets still bill;
when credit runs out the VM is deleted with its data. A payment method on file is charged after the credit.

1. Create a 1×MI300X droplet with the ROCm + PyTorch image; add the K6 ssh key; ssh alias `amd` (user root).
2. Upload code + data from K6 (data ≈ 6 GB; scratch disk is large):
   `rsync -az --exclude __pycache__ src scripts tests amd:work/iyafai/`
   `rsync -az data/mix_v1_k64 amd:data/` and `.../mix_v1_tok/math_steps.jsonl amd:data/`
3. On the VM: `cd work/iyafai && bash scripts/amd/setup.sh && PYTHONPATH=src python scripts/amd/check.py`
   (fla kernel vs PyTorch form, tokens/s for M500 / M1B). If fla is wrong: `export V4_FLA=0`.
4. Pick the size from the measured tok/s so pretraining ends in ≈ 25 h, then:
   `SETUP= V4_FLA=? PRESET=M500 D=1536 H=12 TOK=... nohup bash scripts/vast/v4_main.sh > work/main.log 2>&1 &`
5. On K6 immediately: `scripts/amd/guard.sh <droplet_id>` in the background (needs `doctl auth init` for the destroy;
   otherwise it tells you to destroy by hand). Also keep the watchdog running.

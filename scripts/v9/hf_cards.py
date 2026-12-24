import sys, re
from huggingface_hub import HfApi, DatasetCard
api=HfApi()
for rid in sys.argv[1:]:
    try:
        info=api.dataset_info(rid, files_metadata=False)
        cd=info.card_data.to_dict() if info.card_data else {}
        txt=DatasetCard.load(rid).text
        lic_lines=[l.strip() for l in txt.splitlines() if re.search(r'licen|ライセンス|利用規約|terms', l, re.I)][:6]
        size=sum((s.size or 0) for s in (api.dataset_info(rid, files_metadata=True).siblings or []))
        print(f"### {rid}  lic={cd.get('license')} gated={info.gated} size={size/1e9:.1f}GB")
        print("  desc:", re.sub(r'\s+',' ',txt[:500]))
        for l in lic_lines: print("  >", l[:300])
    except Exception as e:
        print("###", rid, "ERR", str(e)[:200])

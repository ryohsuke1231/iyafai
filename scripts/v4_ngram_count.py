import numpy as np, sys
D="data/mix_v1_tok/"
srcs=["fineweb_edu","fineweb2_ja","openthoughts","smoltalk"]
def take(n):
    per=n//len(srcs); out=[]
    for s in srcs:
        a=np.memmap(D+s+".tok.u32",np.uint32,"r"); out.append(np.array(a[:per],np.uint64))
    return out
P=np.uint64(1000003)
for N in [10_000_000, 40_000_000, 120_000_000]:
    parts=take(N); res=[]
    for n in (2,3,4,5):
        hs=[]
        for a in parts:
            h=np.zeros(len(a)-n+1,np.uint64)
            for i in range(n): h=h*P+a[i:len(a)-n+1+i]
            hs.append(h)
        h=np.concatenate(hs); u,c=np.unique(h,return_counts=True)
        res.append(f"n{n}: distinct {len(u)/1e6:.1f}M, count>=2 {np.sum(c>=2)/1e6:.1f}M, cover(c>=2) {c[c>=2].sum()/len(h):.2f}")
        del h,u,c,hs
    print(f"N={N/1e6:.0f}M", " | ".join(res), flush=True)

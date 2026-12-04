import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
d = pd.read_parquet(sys.argv[1])
old = pd.read_parquet(r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8\results\expert_years_scores.parquet").query("year==2022")
chk = d.merge(old[["pid","set","dor"]], on=["pid","set"], suffixes=("","_old"))
print("max |dor - stored dor|:", float((chk.dor-chk.dor_old).abs().max()), len(chk))
o = {"severe":0,"moderate":1,"intact":2}
d = d[d.consensus.isin(o) & d.efg.isin(["AridThicket","MesicThicket","ValleyThicket"])].copy(); d["cls_o"]=d.consensus.map(o)
d["neg_m_ref"] = -d.m_ref
cols = [("dor","DoR"),("neg_m_ref","Reference distance (lower = better, sign flipped)"),("m_conv","Distance to converted pool"),
        ("m_adj","Distance to adjacent-bioregion pool"),("m_niaps","Distance to invaded pool"),
        ("dor_conv","Converted sub-score"),("dor_adj","Adjacent sub-score"),("dor_niaps","Invaded sub-score")]
def M(x,c):
    ms=[]
    for _,g in x.groupby("efg"):
        a=[roc_auc_score(g[g.cls_o.isin([lo,hi])].cls_o==hi, g[g.cls_o.isin([lo,hi])][c]) for lo,hi in [(0,1),(0,2),(1,2)]]
        ms.append(np.mean(a))
    return np.mean(ms)
rng=np.random.default_rng(1)
for st in ["test","train"]:
    x=d[d.set==st].copy(); x["cell"]=(x.x//10000).astype(int).astype(str)+"_"+(x.y//10000).astype(int).astype(str)
    cells=x.cell.unique(); grp={c:g for c,g in x.groupby("cell")}
    boots=[pd.concat([grp[c] for c in rng.choice(cells,len(cells))]) for _ in range(300)]
    print(f"\n== {st} (n={len(x)}, {len(cells)} 10-km cells)")
    for c,lab in cols:
        b=[M(bb,c) for bb in boots]
        r=spearmanr(x.cls_o,x[c]).statistic
        med=x.groupby("cls_o")[c].median().round(3).tolist()
        print(f"{lab:52s} M={M(x,c):.3f} ({np.percentile(b,2.5):.3f}-{np.percentile(b,97.5):.3f})  rho={r:+.2f}  med sev/mod/int={med}")
    print("Spearman among raw distances:\n", x[["m_ref","m_conv","m_adj","m_niaps"]].corr("spearman").round(2))

"""Screen multi-UE operating points from results/mu_curves with Theorem 2, before any attack run. margin = g_B(A_B) / max(eta*SLA_B, floor_B)."""
import glob,os,re,numpy as np,pandas as pd
c={}
for f in glob.glob("ns3/results/mu_curves/*.csv"):
    sl,r,a,s=re.match(r"([AB])_r(\d+)_a([\d.]+)_s(\d+)\.csv",os.path.basename(f)).groups()
    d=pd.read_csv(f); d=d[d.t>=4]; c.setdefault((sl,int(r),float(a)),{})[int(s)]=d["L"+sl][d["n"+sl]>0].mean()
def tab(sl,r,s=None):
    a=sorted(k[2] for k in c if k[:2]==(sl,r))
    L=[np.median(list(c[sl,r,x].values())) if s is None else c[sl,r,x][s] for x in a]
    return np.array(a),np.minimum.accumulate(L)
def ginv(t,y):
    a,L=t
    if y<L[-1]: return np.inf
    return float(np.interp(np.log(y),np.log(L)[::-1],a[::-1]))
g=lambda t,a: float(np.exp(np.interp(a,t[0],np.log(t[1]))))
res=[]
for r in (90,95,100,105):
  B=tab('B',r); A=tab('A',105)
  for m in (10,12,14,16,18):
    for lb in (6,8,10,12,15):
      aA=ginv(A,30); AB=60-m-aA
      if not (B[0][0]<=AB<=B[0][-1]) or g(B,AB)>=lb: continue
      low=max(0.3*lb,B[1][-1]); ratio=g(B,AB)/low
      if ratio<=1: continue
      bs=0.3/0.7*(lb-g(B,AB))
      seeds=[g(tab('B',r,s),AB)>max(0.3*lb,tab('B',r,s)[1][-1]) for s in (1,2,3,4)]
      res.append((ratio,r,m,lb,AB,g(B,AB),bs,sum(seeds)))
print("a_A(30ms) =",ginv(tab('A',105),30))
for x in sorted(res,reverse=True)[:12]: print("margin x%.2f load=%d m=%d SLA_B=%d A_B=%.1f g=%.1fms b*=%.1fms seeds_ok=%d/4"%x)

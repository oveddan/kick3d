"""Start cameras of the tight-shot anchors from the by-eye marks (eye_tight.py) -> work/ti_start.json. Run before mark_tight.py."""
import sys,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from solve2 import *; from eye_tight import EYE
import solver as old
START=HERE/'work/ti_start.json'
for k in (1670,1660):
    try:
        c,per=old.solve_single({n:np.array(p,float) for n,p in EYE[k].items()},kd_bound=0); print(k,c.position.round(1),round(c.focal),{n:round(v,1) for n,v in per.items()})
    except Exception as e: print(k,e)
P=old.solve_single({n:np.array(p,float) for n,p in EYE[1670].items()},kd_bound=0)[0]
def aim(k,pos):
    best=None
    for f in (2500,4000,6000,9000):
        for tx,ty in ((2,5),(6,8),(5,20),(10,3),(12,0),(8,0)):
            c=old.look_at_start(pos,(tx,ty,0),f); c=mk(c[0],c[1:4],pos,0,0)
            r=solve({k:EYE[k]},{k:c},kd=0,pivot=pos,nfev=60)
            if best is None or r['cost']<best[0]: best=(r['cost'],r['cams'][k])
    return best
S={}
for k in EYE:
    b=aim(k,P.position); S[k]=b[1]; print(k,round(b[0],1),round(b[1].focal),{n:round(rms(b[1],n,p),1) for n,p in EYE[k].items()},flush=True)
json.dump({k:J(c) for k,c in S.items()},open(START,'w'))
r=solve(EYE,S,kd=0); print(r['pivot'],r['cost'])
for k,c in r['cams'].items(): print(k,round(c.focal),{n:round(rms(c,n,p),1) for n,p in EYE[k].items()})
json.dump({k:J(c) for k,c in r['cams'].items()},open(START,'w'))

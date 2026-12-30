import sys, json, numpy as np, cv2
from pathlib import Path
root=Path.cwd(); sys.path.insert(0,str(root/'experiments/body/baseline/sam3d'))
import common as C, compare as K
vid=sys.argv[1]; outdir=root/'experiments/body/baseline/sam3d'/sys.argv[2]; dest=sys.argv[3]
idx=json.loads((outdir/'index.json').read_text()); e=[x for x in idx['entries'] if x['id']==vid][0]
z=float(e.get('zoom',1) or 1)
ref=C.load_reference(); views=C.load_views()
cam=views[e['view']][str(e['offset'])]['camera']
J=np.array([ref[e['offset']][n] for n in C.OURS]); ref2=np.array([C.project(cam,x) for x in J])
raw=json.loads((outdir/'raw'/f'{vid}.json').read_text())
x0,y0,x1,y1=e['crop']
cen=(ref2.mean(0)-np.array([x0,y0]))*z
m,why=K.read_person(raw,cen,e['offset'])
(k2,),used=C.map_model(m['names'],[m['kp2']]); mod2=k2/z+np.array([x0,y0])
cap=cv2.VideoCapture(str(root/'video/pulisic-bicycle-kick.mp4')); cap.set(1,e['frame']); ok,fr=cap.read()
lo=np.minimum(ref2.min(0),mod2.min(0))-25; hi=np.maximum(ref2.max(0),mod2.max(0))+25
lo=lo.astype(int); hi=hi.astype(int); s=6
crop=cv2.resize(fr[lo[1]:hi[1],lo[0]:hi[0]],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
panels=[]
for name,P,col in (('ours (6 cameras)',ref2,(80,220,60)),('SAM 3D Body',mod2,(60,60,235)),('picture only',None,None)):
    im=crop.copy()
    if P is not None:
        q=(P-lo)*s
        for a,b in C.SKEL:
            cv2.line(im,tuple(q[C.IDX[a]].astype(int)),tuple(q[C.IDX[b]].astype(int)),col,2,cv2.LINE_AA)
        for i,n in enumerate(C.OURS):
            c=(255,160,0) if n.startswith('left') else ((0,200,255) if n.startswith('right') else (255,255,255))
            cv2.circle(im,tuple(q[i].astype(int)),5,c,-1,cv2.LINE_AA)
    cv2.putText(im,name,(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2,cv2.LINE_AA)
    panels.append(im)
cv2.imwrite(dest,np.hstack(panels),[cv2.IMWRITE_JPEG_QUALITY,88])
d=np.linalg.norm(ref2-mod2,axis=1)
for n,v in zip(C.OURS,d): print(f'{n:15s} {v:5.1f} px')
print('people',m['n_people'],'height px',np.linalg.norm(ref2[C.IDX["head"]]-(ref2[C.IDX["left_ankle"]]+ref2[C.IDX["right_ankle"]])/2).round(1))

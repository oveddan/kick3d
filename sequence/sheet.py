import cv2, numpy as np
from seqcommon import *
CR={"live":(395,465,240),"side":(900,395,220),"front":(400,510,300),"low":(760,300,600)}
T=240; rows=[]
for v in VIEWS:
    ox,oy,s=CR[v]; cx,cy=ox+s/2,oy+s/2; w=int(max(s*2.6,500))
    row=[]
    for k in OFFSETS:
        im=cv2.imread(str(frame_png(v,k)))
        x0=int(np.clip(cx-w/2,0,1920-w)); y0=int(np.clip(cy-w/2,0,1080-w))
        t=cv2.resize(im[y0:y0+w,x0:x0+w],(T,T)); cv2.putText(t,f"{v}{k:+d}",(4,16),0,0.5,(0,255,255),1); row.append(t)
    rows.append(np.hstack(row))
cv2.imwrite("sheet.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,80])

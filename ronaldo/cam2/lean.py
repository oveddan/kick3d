"""How far do the goalposts lean against the ground plane? Measured in every shot from post pixels and that shot's own camera. Live and high wide agree on about 1.1 deg away from the pitch."""
import json
from solve2 import *  # noqa: F401,F403


if __name__ == "__main__":
    for shot in ('live','high_wide','behind','pitch'):
        if shot=='pitch':
            M=json.load(open(HERE / 'work/marks_pitch.json'))['frames']; fr={int(k):(UJ(v['camera']),v['features']) for k,v in M.items() if int(k)>3105}
        else:
            c=json.load(open(HERE.parent / 'cameras.json'))['views'][shot]['frames']; t=json.load(open(HERE.parent / f'work/{shot}_track.json'))['frames']
            fr={e['frame']:(UJ(e['camera']),t[str(e['frame'])]['features']) for e in c.values() if e['camera'] and str(e['frame']) in t}
        for n in ('post_right','post_left'):
            out=[];dirs=[]
            for k,(cam,f) in fr.items():
                if n not in f: continue
                p=np.array(f[n]); 
                if len(p)<15: continue
                # height of each px on post: nearest z along post; horizontal px offset -> metres
                a=np.array(T.lines[n][0]); Z=np.linspace(0,2.5,200); q=cam.project(a+np.c_[0*Z,0*Z,Z]); i=np.linalg.norm(p[:,None]-q[None],axis=2).argmin(1)
                dep=(a-cam.position)@cam.rotation[2]; dx=(p[:,0]-q[i,0])*dep/cam.focal
                s,b=np.polyfit(Z[i],dx,1); out.append((np.degrees(s),b*100)); dirs.append(cam.rotation[0])
            if out: print(shot,n,len(out),'lean deg toward image right: med %.2f  p10 %.2f p90 %.2f'%(np.median([o[0] for o in out]),*np.percentile([o[0] for o in out],[10,90])),'base offset cm %.1f'%np.median([o[1] for o in out]),'image right in world',np.mean(dirs,0).round(2))

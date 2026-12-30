import sys
from html import escape
H,L,P='hosted','laptop','plain'
G=48; widths=dict(cuts=182,labels=190,contact=242,camera=212,joints=242,a=252,b=232)
x={}; at=30
for k,w in widths.items(): x[k]=at; at+=w+G
print('right edge of last column',at-G,file=sys.stderr)
row=lambda r:228+(r-1)*156
# name: column, row, kind, plain words, model lines, per shot
N={
'video file':('cuts',1,P,['one highlight clip'],[],0),
'video-to-shots':('cuts',2,L,['cuts it into shots'],[],0),
'sheet-frames':('labels',2,L,['small pictures','of the shot'],[],1),
'kick3d-sheets':('labels',3,H,['draws them as','two sheets'],[],1),
'kick3d-pick':('labels',4,H,['picks the shots','of the kick'],['Gemini 4 Argon,','Gemini block'],0),
'kick3d-contact':('contact',2,H,['rough contact frame'],['Gemini 4 Argon,','Gemini block'],1),
'contact-frames':('contact',3,L,['every picture around it'],[],1),
'kick3d-contact-exact':('contact',4,H,['foot meets ball'],['Gemini 4 Argon,','Gemini block'],1),
'contact-to-camera':('camera',3,L,['solves the camera','from the pitch lines'],[],1),
'follow-camera':('camera',4,L,['camera of every','picture around it'],[],1),
'kick3d-picture':('joints',1,H,['joints at contact'],['RF-DETR Pose, fine-tuned'],1),
'contact-toes':('joints',2,L,['adds the toes'],[],1),
'kicker-crops':('joints',4,L,['cuts out the kicker'],[],1),
'kick3d-motion-joints':('joints',5,H,['joints in every picture'],['RF-DETR Pose, fine-tuned'],1),
'kick3d-body':('a',2,H,['one 3D body at contact'],[],0),
'view-to-numbers':('a',3,L,['joints, toes, cameras','as numbers'],[],1),
'kick3d-motion-further':('a',4,H,['3D motion, and where','to look for the ball'],[],0),
'ball-crops':('a',5,L,['cuts out those places'],[],0),
'3D scene':('b',1,P,['kicker, ball, cameras'],[],0),
'kick3d-combine':('b',2,H,['puts it on one clock'],[],0),
'kick3d-ball':('b',3,H,['ball in 3D, its speed'],[],0),
'kick3d-ball-streaks':('b',4,H,['blurred ball in flight'],[],0),
'kick3d-ball-looks':('b',5,H,['finds the ball'],[],0),
}
def box(n):
    c,r,k,d,m,s=N[n]; h=46+21*(len(d)+len(m)); return x[c],row(r)-h/2,widths[c],h
E=[]
def side(a,b,pa=.5,pb=.5):
    ax,ay,aw,ah=box(a); bx,by,bw,bh=box(b); x1,y1,x2,y2=ax+aw,ay+ah*pa,bx-3,by+bh*pb
    m=(x2-x1)*.62; E.append(f'M{x1:.0f} {y1:.0f}C{x1+m:.0f} {y1:.0f} {x2-m:.0f} {y2:.0f} {x2:.0f} {y2:.0f}')
def down(a,b,dx=44):
    ax,ay,aw,ah=box(a); bx,by,bw,bh=box(b)
    if by>ay: E.append(f'M{ax+dx} {ay+ah:.0f}V{by-3:.0f}')
    else: E.append(f'M{ax+dx} {ay:.0f}V{by+bh+3:.0f}')
down('video file','video-to-shots'); side('video-to-shots','sheet-frames')
down('sheet-frames','kick3d-sheets'); down('kick3d-sheets','kick3d-pick')
side('kick3d-sheets','kick3d-contact'); down('kick3d-contact','contact-frames'); down('contact-frames','kick3d-contact-exact')
side('kick3d-pick','kick3d-contact-exact'); side('kick3d-contact-exact','contact-to-camera')
side('contact-to-camera','kick3d-picture'); down('contact-to-camera','follow-camera')
down('kick3d-picture','contact-toes'); side('contact-toes','kick3d-body')
side('follow-camera','kicker-crops'); down('kicker-crops','kick3d-motion-joints'); down('kick3d-motion-joints','kicker-crops',70)
side('kick3d-motion-joints','view-to-numbers'); down('view-to-numbers','kick3d-motion-further')
down('kick3d-motion-further','ball-crops')
side('kick3d-motion-further','kick3d-ball',.3); side('kick3d-motion-further','kick3d-combine',.3,.75)
side('ball-crops','kick3d-ball-looks'); side('ball-crops','kick3d-ball-streaks',.5)
down('kick3d-ball','kick3d-ball-streaks'); down('kick3d-ball-streaks','kick3d-ball',70)
bx,by,bw,bh=box('kick3d-ball-looks'); cx,cy,cw,ch=box('kick3d-ball'); r=bx+bw
E.append(f'M{r} {by+bh/2:.0f}C{r+34} {by+bh/2:.0f} {r+26} {by-20:.0f} {r+26} {row(4)}S{r+34} {cy+ch/2:.0f} {r+3} {cy+ch/2:.0f}')
side('kick3d-body','kick3d-combine',.5,.4); down('kick3d-ball','kick3d-combine'); down('kick3d-combine','3D scene')
o=[]
T=lambda X,Y,c,t:o.append(f'<text x="{X:.0f}" y="{Y:.0f}" class="{c}">{escape(t)}</text>')
bands=[('1 Cuts','cuts','cuts'),('2 Labels','labels','labels'),('3 Contact','contact','contact'),('4 Camera','camera','camera'),('5 Joints','joints','joints'),('6 3D + ball','a','b')]
for t,a,b in bands:
    X=x[a]-16; W=x[b]+widths[b]+16-X+(16 if b=='b' else 0)
    o.append(f'<rect x="{X}" y="104" width="{W}" height="822" rx="8" class="band"/>'); T(X+16,144,'stage',t)
T(30,66,'title','One kick, video to 3D: what runs where')
def card(X,Y,W,Hh,k):
    o.append(f'<rect x="{X:.0f}" y="{Y:.0f}" width="{W:.0f}" height="{Hh:.0f}" rx="9" class="{k}"/>')
    if k!=P:o.append(f'<rect x="{X+10:.0f}" y="{Y+13:.0f}" width="13" height="13" rx="2" class="mark-{k}"/>')
card(1000,34,330,46,H);T(1034,64,'legend','Roboflow: hosted Workflow')
card(1350,34,530,46,L);T(1384,64,'legend','This laptop: local Workflow, reads the video file')
for d in E:o.append(f'<path d="{d}" class="edge"/>')
for n,(c,r,k,d,m,s) in N.items():
    X,Y,W,h=box(n); card(X,Y,W,h,k); t=X+(31 if k!=P else 14)
    T(t,Y+26,'name' if k!=P else 'end',n)
    for i,l in enumerate(d):T(t,Y+48+21*i,'words',l)
    for i,l in enumerate(m):T(t,Y+48+21*(len(d)+i),'model',l)
    if s:
        o.append(f'<rect x="{X+W-108:.0f}" y="{Y-17:.0f}" width="104" height="23" rx="11.5" class="pill"/>');T(X+W-100,Y,'per','× each shot')
X,Y,W,h=box('kick3d-motion-joints');T(X+84,Y-26,'loop','↻ ring by ring')
X,Y,W,h=box('kick3d-ball-streaks');T(X+84,Y-26,'loop','↻ up to twice')
def line(Y,b,t):o.append(f'<text x="30" y="{Y}" class="foot"><tspan class="strong">{b}</tspan> {t}</text>')
line(962,'Why some run on the laptop:','a hosted Workflow takes pictures, about 20 MB a request, and keeps nothing between requests; the camera networks (2 × 265 MB) are not a type Roboflow hosts.')
line(996,'Taken further offline today:','the whole move, with the ball from the pass to the net, the passer, the keeper and defenders.')
o.append('<text x="30" y="1042" class="total">12 hosted + 9 local Workflows, about 3 minutes, about 75 hosted calls</text>')
css='''
/* the palette and type of the demo page's new look (app/explorer/show.css); the drawing scales as one picture, 1920 by 1080 */
:root { --bg: #131517; --line: #5a6268; --ink: #f7f6f2; --dim: #cfd3d5; --accent: #8033eb; --accent-soft: #bd97ff;
  --display: "Barlow Condensed", "Arial Narrow", "Roboto Condensed", "Helvetica Neue", Arial, sans-serif;
  --text: Barlow, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
html, body { margin: 0; height: 100%; overflow: hidden; background: var(--bg); }
svg { display: block; width: 100vw; height: 100vh; }
text { fill: var(--ink); font: 400 16.5px var(--text); }
.title { font: 700 50px var(--display); text-transform: uppercase; }
.stage { fill: #a4abaf; font: 700 32px var(--display); text-transform: uppercase; }
.band { fill: #1e2225; }
.hosted { fill: #40216e; stroke: var(--accent-soft); stroke-width: 2; }
.laptop { fill: #15181a; stroke: var(--dim); stroke-width: 2; stroke-dasharray: 6 4; }
.plain { fill: var(--ink); }
.mark-hosted { fill: var(--accent-soft); }
.mark-laptop { fill: none; stroke: var(--dim); stroke-width: 2; }
.name { font: 600 17px var(--mono); letter-spacing: -.2px; }
.words { fill: #e3e5e6; }
.model { fill: #dcc8ff; font-weight: 650; }
.end { fill: var(--bg); font: 700 25px var(--display); text-transform: uppercase; }
.end + .words { fill: #33383b; }
.legend { font-size: 20px; font-weight: 600; }
.pill { fill: #474e53; }
.per { font-size: 16px; font-weight: 600; }
.loop { fill: #f5c518; font-size: 17px; font-weight: 600; }
.edge { fill: none; stroke: #aab1b5; stroke-width: 2.5; marker-end: url(#arrow); }
.foot { fill: var(--dim); font-size: 19px; }
.strong { font-weight: 700; }
.total { font-size: 24px; font-weight: 650; }
'''
print(f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>One kick, video to 3D: the Workflows as a graph</title>
<style>{css}</style>
</head>
<body>
<svg viewBox="0 0 1920 1080" role="img" aria-label="The 21 Workflows from the video file to the 3D scene, hosted and local, as a graph">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#aab1b5"/></marker></defs>
'''+'\n'.join(o)+'\n</svg>\n</body>\n</html>')

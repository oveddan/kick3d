"""Adds the by-eye kick labels to a copy of the test-set file. Reads pipeline/step1/, writes only here."""
import json
src='../../../../pipeline/step1/testset/4ow3pfN9g88.json'
d=json.load(open(src))
PB,AR,SY,G,T,C="penalty box","arc","six-yard box","goal","touchline","centre circle"
# shot: contact, +/-, foot, ball, angle, markings, markings note, height px, contact note
K={
0:(282,1,True,True,"live high side, wide",[PB,AR,SY,G,T],"",77,"Foot meets the ball at 282; ball streaks away at 283."),
2:(1497,1,True,True,"high side, wide",[PB,AR,SY,T],"Only the edge of the goal area is in frame, not the goal.",98,"Foot on the back of the ball at 1497; ball blurred and moving at 1498."),
3:(1791,1,True,True,"high behind the goal",[PB,AR,SY,G],"",82,"Foot reaches the ball at 1791; long ball streak at 1792."),
4:(2029,1,True,True,"low, from behind the goalkeeper",[PB,SY],"Lines are clear; which line is which is a guess.",590,"Ball sharp with foot behind it at 2029, blurred and heading down at 2030. The low point at 2032 is the ball hitting the ground after the strike, not the strike."),
5:(2301,1,True,True,"low side, close, from behind the kicker",[G],"Two thin pitch lines also visible, not identified.",705,"Foot is between camera and ball from 2299, so touch cannot be seen. Ball still rising at 2301, pushed down at 2302."),
6:(2793,1,True,True,"high behind the goal",[PB,AR,SY,G],"",82,"Same picture as shot 3: foot reaches the ball at 2793, streak at 2794."),
7:(3147,1,False,True,"ground-level side, close",[],"None visible.",810,"Kicking foot hidden by a blurred team-mate; only an edge of the ball shows at 3147. Ball streaks away at 3148. Contact inferred."),
8:(3602,1,True,True,"high side, wide",[PB,AR,SY,T],"Same view as shot 2.",95,"Foot on the back of the ball at 3602; ball blurred and moving at 3603."),
9:(4310,1,True,True,"very wide, high side",[PB,AR,SY,G,T,C],"",42,"Kicker about 42 px tall. Foot, ball and standing foot merge at 4310; ball moving at 4311."),
10:(4541,1,True,True,"high, close, from behind the defender",[SY],"One line behind the goalkeeper, taken to be the six-yard box from later frames that show the goal.",640,"Heel edge overlaps the ball at 4540, foot across it at 4541; defender's leg partly hides the ball from 4542."),
11:(4881,1,True,True,"ground-level side, wide",[PB,SY],"Only pieces of both boxes.",226,"Foot behind the ball at 4881; ball streaks at 4882."),
12:(5555,0,True,True,"high side, close",[PB],"One line in the background, taken to be the box.",508,"Clear gap at 5554, ball already a streak off the foot at 5555, so the touch falls inside that frame."),
13:(5947,2,False,True,"low, from beside the goal",[PB,SY],"Nearest corner taken to be the six-yard box; the goal in the picture is the far one.",370,"Kicking foot hidden behind the standing leg. Ball blur starts 5946-5948; foot reappears behind the ball at 5949. Contact inferred."),
}
shots=d['shots']; rows=[]
for i,s in enumerate(shots):
    old=s.get('contact_frame'); s['old_contact_frame']=old; k=K.get(i)
    s['shows_kick']=k is not None
    v=k or (None,)*9
    s.update(contact_frame=v[0],contact_uncertainty=v[1],contact_note=v[8],foot_visible=v[2],ball_visible=v[3],angle=v[4],
             markings_visible=bool(v[5]) if k else None,markings=v[5],markings_note=v[6],kicker_height_px=v[7])
    if k:
        assert s['start']<=v[0]<=s['end']
        rows.append((i,v[0],v[1],old,v[0]-old if old is not None else None,v[4],v[2],v[7]))
    elif old is not None: print('OLD CONTACT ON NON-KICK',i,old)
json.dump(d,open('4ow3pfN9g88.json','w'),indent=1,ensure_ascii=False)
for r in rows: print('| '+' | '.join(map(str,r))+' |')

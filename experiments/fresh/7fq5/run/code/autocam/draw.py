import cv2, numpy as np
from common import T, sample_feature
NEAR = ["goal_line","six_front","six_left","six_right","box_front","box_left","box_right","post_left","post_right","crossbar","touch_left","touch_right","halfway","arc","centre_circle"]
def draw(im, cam, col, th=2):
    for n in NEAR:
        q, ok = sample_feature(cam, n, 1500)
        if n == "arc": q, ok = q, ok
        for i in range(len(q)-1):
            if ok[i] and ok[i+1]: cv2.line(im, tuple(np.round(q[i]*8).astype(int).tolist()), tuple(np.round(q[i+1]*8).astype(int).tolist()), col, th, cv2.LINE_AA, 3)
    q, ok = sample_feature(cam, "penalty_spot")
    if ok[0] and np.abs(q[0]).max()<4000: cv2.circle(im, tuple(np.round(q[0]).astype(int).tolist()), 9, col, th, cv2.LINE_AA)
    return im

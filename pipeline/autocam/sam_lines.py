"""Ask hosted SAM 3 (through the key helper only) for "white pitch line" on the contact frames. Answers cached in work/sam/. 10 frames x 1 prompt."""
import base64, json, os, sys
import cv2, numpy as np
from shots import CONTACT, HERE, ROOT, frame
sys.path.insert(1, str(ROOT.parent / "tools/keyhelper"))
import client  # noqa: E402
sys.path.insert(1, str(ROOT.parent / "experiments/body/baseline/sam3d"))
if __name__ == "__main__":
    assert client.available("roboflow"), "helper not up; this script never asks for a key itself"
    D = HERE / "work/sam"; D.mkdir(exist_ok=True)
    for prompt in ["white pitch line"]:
        for (c, s), n in CONTACT.items():
            f = D / f"{c}_{n}.json"
            if f.exists(): continue
            jpg = cv2.imencode(".jpg", frame(c, n), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            body = {"image": {"type": "base64", "value": base64.b64encode(jpg).decode()}, "model_id": "sam3/sam3_final", "prompts": [{"type": "text", "text": prompt}], "output_prob_thresh": .3, "format": "polygon"}
            st, _, b = client.request("POST", "https://serverless.roboflow.com/sam3/concept_segment", {"Content-Type": "application/json"}, json.dumps(body).encode(), 120)
            print(c, s, st, len(b))
            if st >= 300: print(b[:200]); break
            f.write_bytes(b)

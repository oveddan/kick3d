"""Run C on this laptop, with covariance. NOT RUN: loading its weights needs one call that the key helper refuses (README.md, "What is missing").
Reads a model that is already on disk; it never fetches anything.

    from ours import asker;  cov.ASKER = asker(FOLDER)          FOLDER: work/runC with detector/ and keypoint-head/ (inference-models packages)
"""
import cv2
import numpy as np


def asker(folder):
    from inference_models import AutoModel
    from inference_models.models.rfdetr_two_stage.rfdetr_two_stage_key_points_onnx import RFDetrTwoStageKeyPointsONNX
    parts = [AutoModel.from_pretrained(str(folder / n)) for n in ("detector", "keypoint-head")]
    model = RFDetrTwoStageKeyPointsONNX(*parts)

    def ask(picture, score):
        im = cv2.imdecode(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1)
        points, boxes = model(im, confidence=score, key_points_threshold=0.0)
        k, b, out = points[0], boxes[0], []
        for i in range(len(k.xy)):
            x0, y0, x1, y1 = (float(v) for v in b.xyxy[i])
            names = model.key_points_classes[int(k.class_id[i])]
            out.append(dict(x=(x0 + x1) / 2, y=(y0 + y1) / 2, width=x1 - x0, height=y1 - y0, confidence=float(k.detection_confidence[i]),
                            keypoints=[{"class": n, "x": float(q[0]), "y": float(q[1]), "confidence": float(c), "cov": np.asarray(s, float).tolist()} for n, q, c, s in zip(names, k.xy[i], k.confidence[i], k.covariance[i])]))
        return dict(predictions=out, size=[im.shape[1], im.shape[0]])
    return ask

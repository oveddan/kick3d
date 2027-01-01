"""The 17 joints and the tips of the boots of one person in one look, from ViTPose's whole-body head.

    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/pose_server.py

kit.py starts one for each run and stops it. It is not the page's own service on port 8782, which
stays free. It takes a free port and prints "ready on port N on DEVICE". It ends when the program
that started it does.

Asked and answered as pipeline/live/vitpose_server.py (POST /), and each person has `toes` and `toe_conf`
too, left first. As in pipeline/whole_move/pose_server.py, whose parts it uses, all questions that wait are
answered together, and a crop is turned upside down only if the model is not sure of the man in it.
"""
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "whole_move")]
import vitpose_server as service  # noqa: E402
from pose_server import PoseTogether  # noqa: E402
from vitpose_server import DEVICE, WANTED, WHOLE_BODY, np, torch  # noqa: E402

JOINT_COUNT = 17  # of WANTED: the joints come first, then the left and the right big toe
FIRST_BODY_JOINT = 5  # the five before it are the face
SECONDS_BETWEEN_LOOKS_AT_PARENT = 1.0
WARM_UP_PICTURE, WARM_UP_BOX = np.zeros((256, 192, 3), np.uint8), [40, 40, 150, 220]


class WholeBodyTogether(PoseTogether):
    """The joints come from the whole-body head once it is loaded."""

    load_toes = service.Pose.load_toes  # which PoseTogether leaves out

    def __init__(self) -> None:
        """Loads backbone and head, and answers a few made-up questions: the first are slow."""
        self.is_ready = False
        super().__init__()
        if self.toe_head is None:
            raise RuntimeError(self.no_toes)
        self.toe_head.half()
        self.is_ready = True
        for count in (1, 2, 4, 8, service.BATCH):
            self.people([(WARM_UP_PICTURE, WARM_UP_BOX, 0)] * count)

    def people(self, crops: list[tuple]) -> list[dict]:
        """One person for each crop: (picture, box, turn)."""
        if not self.is_ready:
            return super().people(crops)
        pictures, boxes = [], []
        for rgb, (left, top, right, bottom), turn in crops:
            height, width = rgb.shape[:2]
            pictures.append(np.ascontiguousarray(rgb[::-1, ::-1]) if turn else rgb)
            corner = (width - right, height - bottom) if turn else (left, top)
            boxes.append([[*corner, right - left, bottom - top]])
        heatmaps = SimpleNamespace(heatmaps=self.heatmaps(pictures, boxes))
        found = self.proc.post_process_pose_estimation(heatmaps, boxes=boxes)
        return [self.person(rgb, turn, result) for (rgb, _, turn), (result,) in zip(crops, found)]

    def heatmaps(self, pictures: list[np.ndarray], boxes: list) -> torch.Tensor:
        """The maps of the points in WANTED, one row a crop."""
        shape = self.model.config.backbone_config
        rows, columns = (shape.image_size[axis] // shape.patch_size[axis] for axis in (0, 1))
        with torch.no_grad():
            asked = self.proc(pictures, boxes=boxes, return_tensors="pt")["pixel_values"]
            head_number = torch.tensor([WHOLE_BODY] * len(pictures), device=DEVICE)
            features = self.model.backbone.forward_with_filtered_kwargs(
                asked.to(DEVICE, self.model.dtype), dataset_index=head_number).feature_maps[-1]
            as_picture = features.permute(0, 2, 1).reshape(len(pictures), -1, rows, columns)
            return self.toe_head(as_picture.contiguous())[:, WANTED].float().cpu()

    @staticmethod
    def person(rgb: np.ndarray, turn: int, result: dict) -> dict:
        """The model's answer in the crop's own pixels."""
        order = np.argsort(result["labels"].numpy())
        points = result["keypoints"].numpy()[order].astype(float)
        sureness = result["scores"].numpy()[order].astype(float)
        if len(order) not in (JOINT_COUNT, len(WANTED)):  # the first while warming up
            raise ValueError("%d points, not %d" % (len(order), len(WANTED)))
        height, width = rgb.shape[:2]
        if turn:
            points = np.array([width - 1, height - 1]) - points
        return dict(xy=points[:JOINT_COUNT], conf=sureness[:JOINT_COUNT],
                    score=float(sureness[FIRST_BODY_JOINT:JOINT_COUNT].mean()), turn=turn,
                    toes=points[JOINT_COUNT:].round(2).tolist(),
                    toe_conf=sureness[JOINT_COUNT:].round(4).tolist())


def end_with_parent(parent: int) -> None:
    """Ends this program once the one that started it is gone."""
    while os.getppid() == parent:
        time.sleep(SECONDS_BETWEEN_LOOKS_AT_PARENT)
    os._exit(0)


def main() -> None:
    """Serves until it is stopped."""
    threading.Thread(target=end_with_parent, args=(os.getppid(),), daemon=True).start()
    service.Handler.pose = WholeBodyTogether()
    server = ThreadingHTTPServer(("127.0.0.1", 0), service.Handler)
    print("ready on port %d on %s" % (server.server_port, DEVICE), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

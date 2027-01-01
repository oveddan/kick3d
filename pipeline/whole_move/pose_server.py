"""The ViTPose service of pipeline/live/vitpose_server.py for many questions at once. run.py starts and stops it.

    pipeline/workflow/.venv/bin/python -B pipeline/whole_move/pose_server.py --port 8783

Same model, weights, questions and answers (POST / only). Two differences make it faster:
- Questions that wait at the same time are answered together, up to MOST_TOGETHER crops.
- A crop is turned upside down only if the model is not sure of the man the right way up. There, every
  crop is looked at both ways.
"""
import argparse
import sys
import threading
import time
from concurrent.futures import Future
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live"))
import vitpose_server as service  # noqa: E402
from vitpose_server import COCO, DEVICE, DIFFERENT, np, torch  # noqa: E402

MOST_TOGETHER = 16  # crops
WAIT_FOR_MORE = 0.004  # seconds
SURE_UPRIGHT = 0.7  # middle confidence of the body's joints: below this he may be upside down


class PoseTogether(service.Pose):
    """Answers the questions of all threads in one go."""

    def __init__(self) -> None:
        self.waiting: Queue = Queue()
        threading.Thread(target=self.answer_all, daemon=True).start()
        super().__init__()
        self.model.half()

    def load_toes(self, path: str) -> None:
        """Not needed here."""
        raise ValueError("not in this service")

    def look(self, rgb: np.ndarray, box: list[float]) -> list[dict]:
        """As in the service."""
        upright = self.ask(rgb, box, 0)
        if upright["score"] >= SURE_UPRIGHT:
            return [upright]
        people = sorted([upright, self.ask(rgb, box, 180)], key=lambda person: -person["score"])
        left, top, right, bottom = box
        apart = np.linalg.norm(people[0]["xy"][5:] - people[1]["xy"][5:], axis=1).max()
        return people if apart / max(right - left, bottom - top) > DIFFERENT else people[:1]

    def ask(self, rgb: np.ndarray, box: list[float], turn: int) -> dict:
        """Puts one crop in the queue and waits for its answer."""
        answer: Future = Future()
        self.waiting.put((rgb, box, turn, answer))
        return answer.result()

    def answer_all(self) -> None:
        """The one thread that asks the model."""
        while True:
            jobs = [self.waiting.get()]
            until = time.perf_counter() + WAIT_FOR_MORE
            while len(jobs) < MOST_TOGETHER:
                try:
                    jobs.append(self.waiting.get(timeout=max(0.0, until - time.perf_counter())))
                except Empty:
                    break
            try:
                for (*_, answer), person in zip(jobs, self.people([job[:3] for job in jobs])):
                    answer.set_result(person)
            except Exception as error:  # noqa: BLE001  whoever asked gets it
                for *_, answer in jobs:
                    if not answer.done():
                        answer.set_exception(error)

    def people(self, crops: list[tuple]) -> list[dict]:
        """One person for each crop."""
        pictures, boxes = [], []
        for rgb, (left, top, right, bottom), turn in crops:
            height, width = rgb.shape[:2]
            pictures.append(np.ascontiguousarray(rgb[::-1, ::-1]) if turn else rgb)
            corner = (width - right, height - bottom) if turn else (left, top)
            boxes.append([[*corner, right - left, bottom - top]])
        with torch.no_grad():
            asked = self.proc(pictures, boxes=boxes, return_tensors="pt").to(DEVICE)
            asked["pixel_values"] = asked["pixel_values"].to(self.model.dtype)
            out = self.model(**asked, dataset_index=torch.tensor([COCO] * len(crops), device=DEVICE))
            out.heatmaps = out.heatmaps.float().cpu()
        found = self.proc.post_process_pose_estimation(out, boxes=boxes)
        return [self.person(rgb, turn, result) for (rgb, _, turn), (result,) in zip(crops, found)]

    @staticmethod
    def person(rgb: np.ndarray, turn: int, result: dict) -> dict:
        """The model's answer in the crop's own pixels."""
        order = np.argsort(result["labels"].numpy())
        joints = result["keypoints"].numpy()[order].astype(float)
        sureness = result["scores"].numpy()[order].astype(float)
        if len(order) != 17:
            raise ValueError("%d joints, not 17" % len(order))
        height, width = rgb.shape[:2]
        return dict(xy=np.array([width - 1, height - 1]) - joints if turn else joints, conf=sureness,
                    score=float(sureness[5:].mean()), turn=turn)


def main() -> None:
    """Serves until it is stopped."""
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--port", type=int, default=8783)
    port = options.parse_args().port
    server = ThreadingHTTPServer(("127.0.0.1", port), service.BaseHTTPRequestHandler)
    service.Handler.pose = PoseTogether()
    server.RequestHandlerClass = service.Handler
    print("ready on port %d on %s, loaded in %.1f s" % (port, DEVICE, service.Handler.pose.load_seconds), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

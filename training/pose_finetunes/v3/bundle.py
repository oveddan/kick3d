"""Build the upload bundle: the stock pose weights inside our 20-joint skeleton, no training (the "E0" model of training/pose_finetunes/local). Inference only.

    training/pose_finetunes/local/.venv/bin/python -B training/pose_finetunes/v3/bundle.py      -> work/upload/{weights.pt,class_names.txt}, work/local_check.json
"""
import sys
from copy import copy
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[2] / "training/pose_finetunes/local"))
from common import *                                      # noqa: E402,F403
from rfdetr import RFDETRKeypointPreview                  # noqa: E402
from rfdetr.training import RFDETRModelModule             # noqa: E402
HERE = Path(__file__).resolve().parent; UP = HERE / "work/upload"      # again: the star import brings its own HERE


def main():
    data = V2 / "work/data"; m = RFDETRKeypointPreview(pretrain_weights=str(CKPT), device="cpu"); c = m.get_train_config(dataset_dir=str(data), output_dir=str(HERE / "work/unused"), tensorboard=False)
    m._align_keypoint_schema_from_dataset(c); m._align_num_classes_from_dataset(str(data)); mod = RFDETRModelModule(m.model_config, c)
    # the same steps RFDETR.train() uses to hand a finished network back, minus the training
    m.model.model = mod.model.eval(); m.model.class_names = ["player"]; a = m.model.args = copy(m.model.args)
    a.num_keypoints_per_class = list(m.model_config.num_keypoints_per_class); a.num_classes = m.model_config.num_classes; a.class_names = ["player"]
    a.pretrain_weights = CKPT.name                        # a bare name: no folder of this machine goes into the file
    UP.mkdir(parents=True, exist_ok=True); m.export_for_roboflow(UP)
    k = torch.load(UP / "weights.pt", map_location="cpu", weights_only=False); v = k["args"] if isinstance(k["args"], dict) else vars(k["args"])
    print({q: w for q, w in v.items() if any(s in q for s in ("num_", "class", "keypoint", "resolution", "pretrain", "dir", "patch", "encoding"))})
    assert not [q for q, w in v.items() if "/Users" in str(w)], "a path of this machine is in args"
    assert all(torch.equal(w, mod.model.state_dict()[q]) for q, w in k["model"].items())
    print("tensors", len(k["model"]), "MB", (UP / "weights.pt").stat().st_size >> 20)
    # reload the saved file as a stranger would, and ask it about 5 training pictures and the 31 held-out ones (locally)
    r = RFDETRKeypointPreview(pretrain_weights=str(UP / "weights.pt"), num_keypoints_per_class=a.num_keypoints_per_class, num_classes=a.num_classes, device="cpu")
    F = front(); print("reloaded file, unseen angle:", score(ask(r.model.model.to(DEVICE), r.model.postprocess, images(F), V2N), F))
    T = pictures(data / "train", V2N); T = T[len(T) // 10::len(T) // 5][:5]; dump(HERE / "work/local_check.json", [dict(name=p["path"].name, H=p["H"], box=p["box"], answer=q) for p, q in zip(T, ask(r.model.model, r.model.postprocess, images(T), V2N))]); print([p["path"].name for p in T])


if __name__ == "__main__": main()

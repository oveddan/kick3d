"""Train locally with the package's own RFDETRKeypointPreview().train(), scoring the held-out front pictures (measure B, our labels) every few epochs.

    .venv/bin/python -B train.py e1            20 pictures, scored on the same 20
    .venv/bin/python -B train.py e2            the v2 recipe, 203 pictures, starting from the stock pose weights
    .venv/bin/python -B train.py e2_scratch    6 epochs of the same, but everything after the picture backbone starts from random numbers
    .venv/bin/python -B train.py e3            one change to e2: 10 times lower rate for everything except the parts that make joints (12 epochs)
    .venv/bin/python -B train.py e3_low        one change to e2: 10 times lower rate for everything, which the hosted service lets one set (12 epochs)
    .venv/bin/python -B train.py time          2 epochs, for the speed only

Loss weights and learning rates are those Roboflow recorded for its own runs of this model type (training/exp_unlabelled/runs/epochs_a_2.json).
The box loss weights (5 and 2) are fixed in the package and equal the hosted ones.
What it does not record (batch size, several picture sizes) is the package's default: batch 4. No augmentation, one picture size.
"""
import collections, random, time
from common import *
from pytorch_lightning import Callback, seed_everything
import rfdetr.training as T
from rfdetr import RFDETRKeypointPreview
HOSTED = dict(lr=1e-4, lr_encoder=1.5e-4, cls_loss_coef=2, keypoint_l1_loss_coef=0, keypoint_findable_loss_coef=1, keypoint_visible_loss_coef=1, keypoint_nll_loss_coef=1)
RUNS = dict(time=dict(epochs=2), e1=dict(epochs=60, small=True, every=5), e2=dict(epochs=24, every=2), e2_scratch=dict(epochs=6, scratch=True, every=2),
            e3=dict(epochs=12, every=2, slow=.1), e3_low=dict(epochs=12, every=2, lr=1e-5, lr_encoder=1.5e-5))      # e2: 24 epochs, not the hosted 50, to stay under 40 minutes; the rate is constant, so it is the same path stopped earlier


def twenty():
    """10 training pictures per clip, spread evenly over its list."""
    by = collections.defaultdict(list)
    for i in load(V2 / "work/data/train/_annotations.coco.json")["images"]: by[i["clip"]].append(i["file_name"])
    return {sorted(v)[int((j + .5) * len(v) / 10)] for v in by.values() for j in range(10)}


def keep_answers(net, post, name):
    """A finished model's answers on the 31 front pictures, upright and turned 90 degrees, in the layout training/pose_finetunes/v2/evaluate.py reads (report.py scores them)."""
    P = front(); im = images(P)
    for d, ims in (("front", im), ("turned", [i.convert("RGB").transpose(Image.Transpose.ROTATE_270) for i in im])):
        for p, a in zip(P, ask(net, post, ims, V2N)): dump(W / "answers" / name / d / (p["path"].stem + ".json"), a)


class Watch(Callback):
    """Scores the averaged weights (the ones the package ships) and the raw ones. Epoch 0 = before the first step."""
    def __init__(self, sets, every, out): self.sets = {k: (v, images(v)) for k, v in sets.items()}; self.every, self.out, self.hist, self.t, self.steps = every, out, [], None, []
    def on_train_start(self, tr, mod):
        self.params = [dict(lr=g["lr"], tensors=len(g["params"])) for g in tr.optimizers[0].param_groups]; self.look(tr, mod, 0); self.began = time.time()
    def on_train_batch_start(self, *a): self.t = time.time()
    def on_train_batch_end(self, tr, mod, *a):
        if DEVICE == "mps": torch.mps.synchronize()
        self.steps.append(time.time() - self.t)
    def on_train_epoch_end(self, tr, mod): self.look(tr, mod, tr.current_epoch + 1)
    def look(self, tr, mod, ep):
        r = dict(epoch=ep, steps=tr.global_step, loss={k.split("/", 1)[1]: round(float(v), 4) for k, v in tr.callback_metrics.items() if k.startswith("train/") and not k.endswith(("_step",)) and "lr" not in k},
                 val={k.split("/", 1)[1]: round(float(v), 4) for k, v in tr.callback_metrics.items() if k.startswith("val/") and any(s in k for s in ("mAP_50", "map_50"))})
        if ep % self.every == 0 or ep in (0, 1, 2, 3) or ep == tr.max_epochs:
            ema = next((c.get_ema_model_state_dict() for c in tr.callbacks if hasattr(c, "get_ema_model_state_dict")), None); raw = {k: v.detach().clone() for k, v in mod.model.state_dict().items()}
            for w, sd in (("raw", None), ("ema", ema)):
                if sd is not None: mod.model.load_state_dict({k.removeprefix("model."): v for k, v in sd.items()} if next(iter(sd)).startswith("model.") else sd)
                for s, (p, im) in self.sets.items(): r.setdefault(w, {})[s] = score(ask(mod.model, mod.postprocess, im, V2N), p)
                if w == "ema" and ep == tr.max_epochs and "B" in self.sets: keep_answers(mod.model, mod.postprocess, self.out.parent.name + "_last")
            mod.model.load_state_dict(raw)
        self.hist.append(r); s = [x for x in self.steps[5:]]; dump(self.out, dict(device=DEVICE, seconds_per_step=dict(median=round(float(np.median(s)), 3), n=len(s)) if s else None, groups=self.params, epochs=self.hist))
        b = r.get("ema") or r.get("raw") or {}; print("EPOCH", ep, r["steps"], {k: v for k, v in r["loss"].items() if "_" not in k or k.startswith("kp") or k in ("loss_bbox", "loss_ce", "loss_keypoints_nll")}, r["val"], {k: [v["error"], v["ankle"], v["reach"], v["slope_x"], v["found"]] for k, v in b.items()}, flush=True)


def scratch(cls):
    """The package's module, with every weight outside the picture backbone put back to its untrained start."""
    def make(mc, tc):
        mod = cls(mc, tc); fresh = cls(mc.model_copy(update=dict(pretrain_weights=None)), tc, load_encoder_weights=False).model.state_dict(); own = mod.model.state_dict()
        put = {k: v for k, v in fresh.items() if not k.startswith("backbone.0.encoder") and v.is_floating_point()}; own.update(put); mod.model.load_state_dict(own); print("SCRATCH", len(put), "of", len(own), "tensors reset", flush=True); return mod
    return make


def gentle(factor):
    """Only the parts that make joints keep the normal rate; the picture backbone, the decoder and the box and class parts learn `factor` times as fast."""
    import rfdetr.training.module_model as M; build = M.get_param_dict
    def make(args, net):
        kp = {id(p) for n, p in net.named_parameters() if "keypoint" in n}; out = []
        for g in build(args, net):
            for part, f in (([p for p in g["params"] if id(p) in kp], 1), ([p for p in g["params"] if id(p) not in kp], factor)):
                if part: out.append(dict(g, params=part, lr=g["lr"] * f))
        return out
    M.get_param_dict = make


def main(name):
    c = dict(RUNS[name]); seed = c.pop("seed", 0); seed_everything(seed); random.seed(seed); small = c.pop("small", False); every = c.pop("every", 5); reset = c.pop("scratch", False); slow = c.pop("slow", None)
    data = dataset("twenty", keep=twenty()) if small else dataset("v2"); out = W / "runs" / name
    train = pictures(data / "train", V2N); sets = dict(train20=train) if small else dict(B=front(), train=train[::5]); w = Watch(sets, every, out / "watch.json")
    build = T.build_trainer; T.build_trainer = lambda tc, mc, **k: build(tc, mc, extra_callbacks=[*k.pop("extra_callbacks", []), w], **k)
    if slow: gentle(slow)
    if reset: T.RFDETRModelModule = scratch(T.RFDETRModelModule)
    conf = dict(HOSTED, batch_size=4, grad_accum_steps=1, aug_config={}, scale_jitter=False, multi_scale=False, amp_dtype=None, num_workers=0, early_stopping=False, tensorboard=False, run_test=False, checkpoint_interval=1000, progress_bar=None)
    conf.update(c); t = time.time(); m = RFDETRKeypointPreview(pretrain_weights=str(CKPT), device=DEVICE); m.train(dataset_dir=str(data), output_dir=str(out), device=DEVICE, **conf)
    if not small: keep_answers(m.model.model, m.model.postprocess, name + "_shipped")
    d = load(out / "watch.json"); d.update(settings=conf, slow=slow, seed=seed, scratch=reset, pictures=len(train), minutes=round((time.time() - t) / 60, 1)); dump(out / "watch.json", d); print("DONE", name, d["minutes"], "min", d["seconds_per_step"])


if __name__ == "__main__": main(sys.argv[1])

"""Is the Apple GPU computing the right thing? Same model, same 4 pictures, same 3 AdamW steps on GPU and CPU: compares losses, gradients and the
answers afterwards. Also takes the uncertainty outputs to a confident state (as later in training) and compares again.   -> work/device.json"""
import copy
from common import *
from e0_start import built
from rfdetr.training import RFDETRDataModule
from rfdetr.config import TrainConfig


def main():
    torch.manual_seed(0); mod, mc, tc = built(dataset("v2")); T = type(tc)
    tc = T(dataset_dir=str(dataset("v2")), output_dir=str(W / "e0"), tensorboard=False, aug_config={}, scale_jitter=False, multi_scale=False, amp_dtype=None, num_workers=0, keypoint_l1_loss_coef=0, batch_size=4, keypoint_flip_pairs=tc.keypoint_flip_pairs)
    from rfdetr.training import RFDETRModelModule
    mod = RFDETRModelModule(mc, tc); dm = RFDETRDataModule(mc, tc); dm.setup("fit"); samples, targets = next(iter(dm.train_dataloader())); out = {}
    for state in ("start", "confident"):
        base = copy.deepcopy(mod.model)
        if state == "confident":
            for n, p in base.named_parameters():
                if n.endswith("layers.2.bias") and "keypoint_embed" in n:
                    with torch.no_grad(): p[4] = 2.5; p[6] = 2.5
        res = {}
        for dev in ("cpu", "mps"):
            net = copy.deepcopy(base).to(dev).train(); crit = mod.criterion.to(dev); s = copy.deepcopy(samples).to(dev); t = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in x.items()} for x in targets]
            opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-4); L = []
            for i in range(3):
                d = crit(net(s, t), t); loss = sum(d[k] * w for k, w in crit.weight_dict.items() if k in d); opt.zero_grad(); loss.backward()
                if i == 0: g = {n: p.grad.detach().float().cpu().flatten().clone() for n, p in net.named_parameters() if p.grad is not None}
                torch.nn.utils.clip_grad_norm_(net.parameters(), .1); opt.step(); L.append({k: round(float(d[k]), 5) for k in ("loss_ce", "loss_bbox", "loss_keypoints_l1", "loss_keypoints_nll")} | dict(total=round(float(loss), 4)))
            res[dev] = (L, g)
        a, b = (torch.cat([res[x][1][n] for n in sorted(res["cpu"][1])]) for x in ("cpu", "mps")); worst = sorted((float(torch.nn.functional.cosine_similarity(res["cpu"][1][n], res["mps"][1][n], 0)), n) for n in res["cpu"][1] if res["cpu"][1][n].norm() > 1e-4)[:4]
        out[state] = dict(cpu=res["cpu"][0], mps=res["mps"][0], gradient_cosine=round(float(torch.nn.functional.cosine_similarity(a, b, 0)), 5), gradient_norm_ratio=round(float(b.norm() / a.norm()), 4), least_alike=worst)
    dump(W / "device.json", out); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()

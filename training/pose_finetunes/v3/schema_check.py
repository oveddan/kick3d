"""Local checks after the failed uploads: the package with an empty keypoint schema, and our weights in the stock layout [0, 20]. Inference only; run from the project folder with training/pose_finetunes/local's python."""
import sys; from pathlib import Path
R=Path.cwd(); sys.path.insert(0,str(R/"training/pose_finetunes/local")); sys.dont_write_bytecode=True
from common import *
from copy import copy
from rfdetr import RFDETRKeypointPreview
e=RFDETRKeypointPreview(pretrain_weights=None,num_keypoints_per_class=[],num_classes=1,device="cpu")
try:
    with torch.no_grad(): e.model.model.eval()(torch.zeros(1,3,576,576)); print("[] runs")
except Exception as x: import traceback; print("[] run ->",type(x).__name__,x, [ (f.filename.split("/")[-1],f.lineno) for f in traceback.extract_tb(x.__traceback__)][-2:])
c=torch.load(CKPT,map_location="cpu",weights_only=False); print("stock file:",list(c),str(c.get("args"))[:300], {k:tuple(v.shape) for k,v in c["model"].items() if "active" in k or "class_embed.weight" in k})
m=RFDETRKeypointPreview(pretrain_weights=str(CKPT),num_keypoints_per_class=[0,20],num_classes=1,device="cpu")
m.model.class_names=["player"]; b=m.model.args=copy(m.model.args); b.num_keypoints_per_class=[0,20]; b.class_names=["player"]; b.num_classes=m.model_config.num_classes; b.pretrain_weights=CKPT.name
out=R/"training/pose_finetunes/v3/work/upload_bg"; out.mkdir(exist_ok=True); m.export_for_roboflow(out)
r=RFDETRKeypointPreview(pretrain_weights=str(out/"weights.pt"),num_keypoints_per_class=[0,20],num_classes=1,device="cpu"); print("num_classes",r.model_config.num_classes)
F=front()
try:
    A=ask(r.model.model.to(DEVICE),r.model.postprocess,[Image.open(p["path"]) for p in F],V2N); print("schema [0, 20], unseen angle:",score(A,F))
except Exception as e: import traceback; traceback.print_exc()

"""Fetch run C's two stages (read only) -> epochs.json. The version's list also shows run D, which is not a stage."""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[2] / "training/exp_unlabelled"))
from shared import dump, sdk      # noqa: E402
_, rfapi, key = sdk(); import requests      # noqa: E402
get = lambda i: requests.get(rfapi.API_URL + "/3d-sports/kick-pose-v7/1/v2/trainings/get", params=dict(api_key=key, trainingId=i, includeEpochs="true"), timeout=120).json()
p = get("097bd8b25d4d2ab503c8"); d = dict(parent=p, **{k: get(v["trainingId"]) for k, v in p["stages"].items()}); dump(HERE / "epochs.json", d); print({k: (v.get("status"), len(v.get("epochs") or []), (v.get("epochs") or [None])[-1]) for k, v in d.items()}); print({k: json.dumps(v.get("trainRecipe"))[:1500] for k, v in d.items()})

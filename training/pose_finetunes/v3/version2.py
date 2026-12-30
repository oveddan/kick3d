"""An identical dataset version for our own weights, then the weights uploaded to it (the SDK's Version.deploy route). Each step runs once; state in work/version2.json.
    version2.py generate | upload"""
import json, sys, time, zipfile
import rf
from rf import HERE, SETTINGS, SPLITS, dump, load, sdk, stop
rf.STATE = HERE / "work/version2.json"; UP = HERE / "work/upload"; ZIP = HERE / "work/upload_v2.zip"; TYPE = "rfdetr-keypoint-preview"


def generate(rfapi, key, ws, st):
    m = rf.local()                                        # stops if a held-out picture were in the set
    if not st.get("version"):
        v = str(ws.project(rf.NAME).generate_version(settings=SETTINGS)); rf.remember(st, project=rf.NAME, version=v)
        if v == "1": stop("got version 1 back")
    for _ in range(60):
        v = rfapi.get_version(key, ws.url, rf.NAME, st["version"], nocache=True)["version"]
        if not v.get("generating") and v.get("images"): break
        time.sleep(5)
    else: stop("version not ready")
    print("version", st["version"], {k: v.get(k) for k in ("images", "splits", "preprocessing", "augmentation")})
    if any((v.get("splits") or {}).get(s, 0) != m["totals"][s] for s in SPLITS): stop("wrong picture counts")
    rf.verify(rfapi, key, ws, st)                         # same names, split, joint order, positions and flags as v2's files


def upload(rfapi, key, ws, st):
    import requests
    if not (st.get("verified") or {}).get("ok") or st["version"] == "1" or st.get("upload"): stop("not verified, version 1, or already asked")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z: z.write(UP / "weights.pt", "weights.pt"); z.writestr("class_names.txt", "player")      # as the SDK packs a trained keypoint checkpoint: no background line
    path = "/%s/%s/%s/uploadModel" % (ws.url, rf.NAME, st["version"]); q = dict(modelType=TYPE, nocache="true"); r = requests.get(rfapi.API_URL + path, params=dict(q, api_key=key), timeout=120)
    log = dict(at=rf.now(), method="GET", path=path, query=q, status=r.status_code)
    if r.status_code != 200: rf.remember(st, upload=dict(log, answer=r.text[:2000])); stop("%d %s" % (r.status_code, r.text[:600]))
    d = r.json(); log["answer_fields"] = sorted(d)
    with open(ZIP, "rb") as f: p = requests.put(d["url"], data=f, timeout=1800)
    rf.remember(st, upload=dict(log, put_status=p.status_code, put_at=rf.now())); print(st["upload"], "" if p.ok else p.text[:400])


if __name__ == "__main__":
    st = load(rf.STATE) if rf.STATE.exists() else {}; roboflow, rfapi, key = sdk(); ws = roboflow.Roboflow(api_key=key).workspace()
    if ws.url != "3d-sports": stop("wrong workspace")
    dict(generate=generate, upload=upload)[sys.argv[1]](rfapi, key, ws, st)

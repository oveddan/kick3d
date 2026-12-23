"""The Roboflow side of the experiment: two private keypoint projects, one version each, one training each. Modelled on the user's roof-hail project
(cli/upload.py, cli/version_and_train.py), with its SDK calls. One step per run, in this order:

    uv run python upload.py local                       no network: the data folder is what build.py made
    uv run python upload.py whoami                      reads: which workspace, do the projects exist
    uv run python upload.py upload   [--go]             creates the two projects, uploads A and B
    uv run python upload.py generate [--go]             one version each, same explicit preprocessing, no augmentation
    uv run python upload.py verify                      exports both versions, compares joint flags and positions (not boxes). train refuses until this passes
    uv run python upload.py recipe   [--model-type T]   reads: the training recipe; for a wrong type Roboflow answers with the valid ones
    uv run python upload.py train    [--model-type T] [--go]      SPENDS CREDITS: starts both trainings with the same settings
    uv run python upload.py train2   [--go]             SPENDS CREDITS: the second pair, same versions and settings, early stopping off
    uv run python upload.py status

Without --go, upload / generate / train only say what they would do. Needs KICK3D_KEYHELPER and a running key helper (tools/keyhelper).
--set c works on the third set instead (project unlabelled-exp-a-half): the same steps, and train2 with the recipe that A had.
State is kept in runs/state.json, so a step that was done is not done twice. upload sends only the splits that are not there yet, and generate makes a
new version when the last one lacks a split (2026-12-22: Roboflow refuses to train without a test split, so `test` came after the first version).
"""
import argparse
import io
import json
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from shared import DATA, HERE, NAMES, RUNS, SPLITS, WHICH, dump, load, pictures_of, sdk, sha

WORKSPACE_NAME = "3d Sports"
PROJECT = {"a": "unlabelled-exp-a", "b": "unlabelled-exp-b", "c": "unlabelled-exp-a-half"}     # the key helper lets the SDK touch these names only
MODEL_TYPE = "rfdetr-keypoint-preview"       # the SDK's name for these weights; whether hosted training takes it is what `recipe` finds out
EPOCHS = 50
SECOND_PAIR = {"early_stopping": False, "epochs": EPOCHS}      # epochs also in the recipe: the server fills what it leaves out, and its default is 100
SIDE = 576                                   # the keypoint preview's resolution
SETTINGS = {"preprocessing": {"auto-orient": True, "resize": {"width": SIDE, "height": SIDE, "format": "Stretch to"}}, "augmentation": {}}
STATE = RUNS / "state.json"
POLL_SECONDS, MAX_POLLS = 10, 180
TOLERANCE_PX = 1.5                           # at SIDE x SIDE: the export may round


def state():
    st = load(STATE) if STATE.exists() else {w: {} for w in WHICH}
    for w in WHICH:
        st.setdefault(w, {})
        if st[w].get("uploaded") is True:            # written before there was a test split
            st[w]["uploaded"] = ["train", "valid"]
        if st[w].get("version") and "version_splits" not in st[w]:
            st[w]["version_splits"] = ["train", "valid"]
    return st


def remember(st, w, **what):
    st[w].update(what)
    dump(STATE, st)


def stop(text):
    raise SystemExit("STOP: " + text)


def labels(folder):
    """{picture name: (width, height, {joint: (x, y, v)})} of a COCO file made by build.py."""
    d = load(folder / "_annotations.coco.json")
    ims = {i["id"]: i for i in d["images"]}
    return {ims[a["image_id"]]["file_name"]: (ims[a["image_id"]]["width"], ims[a["image_id"]]["height"],
                                              {n: tuple(a["keypoints"][3 * k:3 * k + 3]) for k, n in enumerate(NAMES)}) for a in d["annotations"]}


def local():
    """The folders to upload are exactly what manifest.json records, hold no test frame, and differ only in the tested joint."""
    m = load(HERE / "manifest.json")
    for name, digest in m["annotations_sha256"].items():
        if sha(DATA / name) != digest:
            stop("%s is not the file build.py recorded" % name)
    test = set(load(HERE.parents[1] / "dataset/ronaldo_test/marks_frame.json")["frames"])
    hidden = set(m["hidden_in_b"])
    for s in SPLITS:
        a, b = labels(DATA / "a" / s), labels(DATA / "b" / s)
        for w, d in (("a", a), ("b", b)):
            if sorted(p.name for p in (DATA / w / s).glob("*.jpg")) != sorted(d) or sorted(d) != m[s]:
                stop("the pictures in %s/%s do not match its labels" % (w, s))
        for name in a:
            if not name.startswith("ronaldo_") or str(int(name[:-4].rsplit("_", 1)[1])) in {str(int(t)) for t in test}:
                stop("%s must not be uploaded" % name)
            changed = {n for n in NAMES if a[name][2][n] != b[name][2][n]}
            if changed != ({m["joint"]} if name in hidden else set()) or (name in hidden and b[name][2][m["joint"]] != (0, 0, 0)):
                stop("%s differs between A and B in %s" % (name, sorted(changed)))
        c = labels(DATA / "c" / s)
        if sorted(p.name for p in (DATA / "c" / s).glob("*.jpg")) != sorted(c) or sorted(c) != pictures_of(m, "c", s) or any(c[n] != a[n] for n in c):
            stop("set C is not A without B's unlabelled pictures in %s" % s)
    print("local: C has %d train pictures, labels as in A" % len(pictures_of(m, "c", "train")))
    print("local: A and B have %d train + %d valid + %d test pictures; %s is unlabelled in %d of B's train pictures; nothing else differs" % (*(len(m[s]) for s in SPLITS), m["joint"], len(hidden)))
    return m


def open_workspace():
    roboflow, rfapi, key = sdk()
    ws = roboflow.Roboflow(api_key=key).workspace()              # the key's own workspace; its address is looked up, not written here
    print("workspace:", ws.name, ws.url)
    if ws.name.replace(" ", "").lower() != WORKSPACE_NAME.replace(" ", "").lower():
        stop("the key belongs to another workspace")
    return rfapi, key, ws


def find(ws, name):
    """The listed project's address with this name, or None. Roboflow may add a suffix to the address, so names are compared too."""
    hits = [p["id"].split("/")[-1] for p in ws.project_list if p.get("name") == name or p["id"].split("/")[-1] == name]
    if len(hits) > 1:
        stop("more than one project is called %s: %s" % (name, hits))
    return hits[0] if hits else None


def private(project):
    if project.public or project.type != "keypoint-detection":
        stop("%s is not a private keypoint project" % project.id)
    return project.id.split("/")[-1]


def upload(ws, st, go):
    m = local()
    for w in WHICH:
        slug = find(ws, PROJECT[w])
        there = st[w].get("uploaded") or []
        todo = [s for s in SPLITS if s not in there]
        have, want = (sum(len(pictures_of(m, w, s)) for s in x) for x in (there, todo))
        if not todo:
            print(w, "already uploaded to", st[w]["project"]); continue
        if not go:
            print("would %s project %s and upload %s of %s (%d pictures)" % ("use" if slug else "CREATE private keypoint", slug or PROJECT[w], todo, DATA / w, want)); continue
        project = ws.project(slug) if slug else ws.create_project(PROJECT[w], "keypoint-detection", "Private", "player")
        slug = private(project)
        if project.images != have:
            stop("%s holds %d pictures, not %d: a repeat could keep old labels. Look at it by hand" % (slug, project.images, have))
        remember(st, w, project=slug)
        # by folder, not picture by picture: per-picture COCO uploads lost the joint names and the skeleton (journal 2026-12-18).
        # overwrite off: if Roboflow should take a B picture for its A twin after all, A's labels stay and `verify` sees it
        with tempfile.TemporaryDirectory(prefix="unlabelled-exp-") as tmp:
            for s in todo:
                shutil.copytree(DATA / w / s, Path(tmp) / s)
            answer = ws.upload_dataset(tmp, slug, project_license="Private", project_type="keypoint-detection", use_zip_upload=True,
                                       annotation_overwrite=False, batch_name="unlabelled-exp", tags=["unlabelled-exp"])
        dump(RUNS / ("upload_%s_%s.json" % (w, "_".join(todo))), answer)
        print(w, "->", json.dumps(answer)[:800])
        result = answer.get("result") or {}
        if answer.get("status") != "completed" or result.get("duplicates") or result.get("uploaded", want) != want or result.get("annotated", want) != want:
            stop("the upload of %s did not take all %d pictures with their labels" % (w, want))
        remember(st, w, uploaded=there + todo)


def generate(rfapi, key, ws, st, go):
    for w in WHICH:
        if st[w].get("version") and st[w]["version_splits"] == list(SPLITS):
            print(w, "has version", st[w]["version"]); continue
        if not go:
            print("would generate a version of %s with %s" % (st[w].get("project", PROJECT[w]), json.dumps(SETTINGS))); continue
        if st[w].get("uploaded") != list(SPLITS):
            stop("upload first")
        version = ws.project(st[w]["project"]).generate_version(settings=SETTINGS)
        remember(st, w, version=str(version), version_splits=list(SPLITS), verified=None)
    if not go:
        return
    m, seen = load(HERE / "manifest.json"), {}
    for w in WHICH:
        for _ in range(MAX_POLLS):
            v = rfapi.get_version(key, ws.url, st[w]["project"], st[w]["version"], nocache=True)["version"]
            if not v.get("generating") and v.get("images"):
                break
            time.sleep(POLL_SECONDS)
        else:
            stop("version %s of %s is not ready; run `generate --go` again to keep waiting" % (st[w]["version"], w))
        print(w, "version", st[w]["version"], json.dumps({k: v.get(k) for k in ("images", "splits", "preprocessing", "augmentation")}))
        seen[w] = [v.get("preprocessing"), v.get("augmentation")]
        if any((v.get("splits") or {}).get(s, 0) != len(pictures_of(m, w, s)) for s in SPLITS):
            stop("the version of %s does not have %s pictures. Are some still in an annotation job?" % (w, {s: len(pictures_of(m, w, s)) for s in SPLITS}))
    if WHICH == ("c",):
        v = rfapi.get_version(key, ws.url, st["a"]["project"], st["a"]["version"], nocache=True)["version"]
        seen["a"] = [v.get("preprocessing"), v.get("augmentation")]
    if any(x != seen["a"] for x in seen.values()):
        stop("the stored settings differ")


def exported(rfapi, key, ws, st, w):
    """{split: {picture name: (width, height, {joint: (x, y, v)})}} as Roboflow would train on it."""
    import requests
    for _ in range(MAX_POLLS):
        answer = rfapi.get_version_export(key, ws.url, st[w]["project"], st[w]["version"], "coco")
        if "export" in answer:
            break
        time.sleep(POLL_SECONDS)
    else:
        stop("the export is not ready; run `verify` again")
    got = requests.get(answer["export"]["link"], timeout=300)       # a signed address: never printed, and no key goes with it
    if got.status_code != 200:
        stop("the export could not be downloaded (HTTP %d)" % got.status_code)
    out = {}
    with zipfile.ZipFile(io.BytesIO(got.content)) as z:
        for s in SPLITS:
            d = json.loads(z.read(s + "/_annotations.coco.json"))
            cats, ims, out[s] = {c["id"]: c.get("keypoints") for c in d["categories"]}, {i["id"]: i for i in d["images"]}, {}
            for a in d["annotations"]:
                im, names = ims[a["image_id"]], cats[a["category_id"]]
                if sorted(names or []) != sorted(NAMES):
                    stop("the export of %s has other joint names: %s" % (w, names))
                name = (im.get("extra") or {}).get("name") or re.sub(r"_jpg\.rf\..*$", ".jpg", im["file_name"])
                if name in out[s]:
                    stop("%s is twice in the export of %s" % (name, w))
                k = a["keypoints"]
                out[s][name] = im["width"], im["height"], {n: tuple(k[3 * i:3 * i + 3]) for i, n in enumerate(names)}
    return out


def verify(rfapi, key, ws, st):
    """Does every label come back with the flag it was sent with? If v=0 does not survive the import, training would test something else."""
    m, fine = local(), True
    for w in WHICH:
        if not st[w].get("version"):
            stop("generate first")
        got, flags, far, missing = exported(rfapi, key, ws, st, w), {}, 0, []
        for s in SPLITS:
            sent = labels(DATA / w / s)
            missing += sorted(set(sent) ^ set(got[s]))
            for name in set(sent) & set(got[s]):
                (sw, sh, a), (gw, gh, b) = sent[name], got[s][name]
                for n in NAMES:
                    where = "tested joint, v=0 on purpose" if w == "b" and n == m["joint"] and name in m["hidden_in_b"] else "every other label"
                    pair = "%s: sent v=%d, came back v=%d" % (where, a[n][2], b[n][2])
                    flags[pair] = flags.get(pair, 0) + 1
                    if a[n][2] and b[n][2]:
                        far += max(abs(a[n][0] * SIDE / sw - b[n][0] * SIDE / gw), abs(a[n][1] * SIDE / sh - b[n][1] * SIDE / gh)) > TOLERANCE_PX
        ok = not missing and not far and all(re.search(r"sent v=(\d), came back v=\1$", p) for p in flags)
        dump(RUNS / ("verify_%s.json" % w), dict(flags=flags, moved=far, missing_or_extra=missing, ok=ok))
        print(w, "OK" if ok else "NOT AS SENT", json.dumps(dict(flags=flags, moved=far, missing_or_extra=missing[:5]), indent=1))
        remember(st, w, verified=st[w]["version"] if ok else None)
        fine &= ok
    if not fine:
        stop("the labels did not come back as sent: do not train. This is itself a finding (see plan.md)")


def recipe(rfapi, key, ws, st, model_type):
    got = {}
    for w in WHICH:
        if not st[w].get("version"):
            stop("generate first")
        try:
            got[w] = rfapi.get_train_recipe(key, ws.url, st[w]["project"], st[w]["version"], model_type=model_type)
        except rfapi.RoboflowError as error:
            stop("no recipe for %s. Roboflow said: %s" % (model_type, str(error)[:3000]))
    same = [{k: v for k, v in got[w].get("template", {}).items() if k != "source_version"} for w in WHICH]
    dump(RUNS / ("recipe_%s.json" % re.sub(r"\W", "_", model_type)), dict(got, same=same[0] == same[1], versions=[st[w]["version"] for w in WHICH]))
    print(json.dumps(got["a"], indent=1)[:9000])
    print("templates of A and B are the same, apart from the source version:", same[0] == same[1])


def train(rfapi, key, ws, st, model_type, go):
    path = RUNS / ("recipe_%s.json" % re.sub(r"\W", "_", model_type))
    for w in WHICH:
        if not st[w].get("version") or st[w].get("verified") != st[w]["version"]:
            stop("version of %s is not verified: run `verify`" % w)
    if not path.exists() or not load(path)["same"] or load(path).get("versions") != [st[w]["version"] for w in WHICH]:
        stop("run `recipe --model-type %s` first; both recipes must be there, the same, and of these versions" % model_type)
    for w in WHICH:
        where = key, ws.url, st[w]["project"], st[w]["version"]
        runs = rfapi.list_trainings_for_version(*where)
        if runs or st[w].get("training"):
            print(w, "already has a training:", json.dumps(runs)[:400]); continue
        if not go:
            print("would START a training of %s version %s: %s, %d epochs. This spends credits" % (st[w]["project"], st[w]["version"], model_type, EPOCHS)); continue
        answer = rfapi.create_training_v2(*where, model_type=model_type, epochs=EPOCHS)
        remember(st, w, training=answer.get("trainingId") or "started", model_type=model_type, epochs=EPOCHS)
        print(w, "training", json.dumps(answer))


def train2(rfapi, key, ws, st, model_type, go):
    """The second pair (plan.md, note of 2026-12-22): Roboflow's own recipe with SECOND_PAIR set, on the versions the first pair used."""
    ready = {}
    for w in WHICH:
        if w != "c" and not st[w].get("training"):
            stop("the first pair comes first")
        if not st[w].get("version") or st[w].get("verified") != st[w]["version"]:
            stop("version of %s is not verified: run `verify`" % w)
        ready[w] = rfapi.get_train_recipe(key, ws.url, st[w]["project"], st[w]["version"], model_type=model_type)["template"]
        ready[w]["hyperparameters"] = dict(ready[w].get("hyperparameters") or {}, **SECOND_PAIR)
    if "c" in WHICH:
        ready["a, as sent"] = st["a"]["recipe2"]
    if len({json.dumps({k: v for k, v in r.items() if k != "source_version"}, sort_keys=True) for r in ready.values()}) != 1:
        stop("the recipes of A and B differ")
    for w in WHICH:
        where = key, ws.url, st[w]["project"], st[w]["version"]
        runs = rfapi.list_trainings_for_version(*where)
        if st[w].get("training2") or len(runs) != (0 if w == "c" else 1):
            print(w, "has %d trainings, second: %s; nothing started" % (len(runs), st[w].get("training2"))); continue
        if not go:
            print("would START a second training of %s version %s: %s, %d epochs, %s. This spends credits" % (st[w]["project"], st[w]["version"], model_type, EPOCHS, SECOND_PAIR)); continue
        answer = rfapi.create_training_v2(*where, model_type=model_type, epochs=EPOCHS, train_recipe=ready[w])
        remember(st, w, training2=answer["trainingId"], recipe2=ready[w])
        print(w, "second training", json.dumps(answer))


def status(rfapi, key, ws, st):
    for w in WHICH:
        if st[w].get("version"):
            print(w, st[w]["project"], "version", st[w]["version"])
            for r in rfapi.list_trainings_for_version(key, ws.url, st[w]["project"], st[w]["version"]):
                pair = {st[w].get("training"): "pair 1", st[w].get("training2"): "pair 2"}.get(r["id"], "?")
                print("  ", pair, r["id"], r.get("status"), r.get("modelIds"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["local", "whoami", "upload", "generate", "verify", "recipe", "train", "train2", "status"])
    ap.add_argument("--go", action="store_true", help="really do it (upload, generate, train)")
    ap.add_argument("--model-type", default=MODEL_TYPE)
    ap.add_argument("--set", choices=["ab", "c"], default="ab", help="c: the third set")
    args = ap.parse_args()
    if args.set == "c":
        global WHICH
        WHICH = ("c",)
        if args.step in ("recipe", "train"):
            stop("set C has one training, started with train2")
    if args.step == "local":
        local(); return
    st = state()
    rfapi, key, ws = open_workspace()
    if args.step == "whoami":
        for w in WHICH: print(PROJECT[w], "->", find(ws, PROJECT[w]) or "does not exist yet")
    elif args.step == "upload": upload(ws, st, args.go)
    elif args.step == "generate": generate(rfapi, key, ws, st, args.go)
    elif args.step == "verify": verify(rfapi, key, ws, st)
    elif args.step == "recipe": recipe(rfapi, key, ws, st, args.model_type)
    elif args.step == "train": train(rfapi, key, ws, st, args.model_type, args.go)
    elif args.step == "train2": train2(rfapi, key, ws, st, args.model_type, args.go)
    elif args.step == "status": status(rfapi, key, ws, st)


if __name__ == "__main__":
    sys.exit(main())

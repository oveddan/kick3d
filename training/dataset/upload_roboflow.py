"""Upload the Pulisic COCO-keypoints dataset to a Roboflow workspace (roboflow SDK 1.7.5).

Run (stage test first, then all):
  uv run -q --python 3.12 --with roboflow python training/dataset/upload_roboflow.py --variant tight --stage test
  uv run -q --python 3.12 --with roboflow python training/dataset/upload_roboflow.py --variant tight --stage all
  add --dry-run to walk the files and print the plan without 1Password or network.

Which SDK call, and why (read from roboflow 1.7.5 source):
  Workspace.upload_dataset(dir) is NOT used. Its per-image flow (a) takes no per-image tags (only the zip flow
  takes tags, and that is one tag set for the whole batch), (b) lets one `split` override every image, otherwise it
  infers the split from folder names, (c) swallows every failure into a print() so the caller cannot count them,
  and (d) calls _get_or_create_project, which falls back to create_project for ANY RoboflowError (not only
  "missing") and defaults to the MIT (public) licence. Instead we call, per image,
  Project.upload_image (multipart POST /dataset/<project>/upload with split, batch, tag) and then
  Project.save_annotation (POST .../annotate/<image id>). The annotation is sent as the same
  {"name": "annotation.coco.json", "rawText": <one-image COCO json>} object that util/folderparser.py builds,
  so the categories entry (keypoint names and skeleton) travels with every image unchanged.
  This also lets us see the `duplicate` flag from the upload response and the "already annotated" warning.

Key handling: the key is read once per process from 1Password (see read_key), kept only in a module variable,
and every byte written to stdout/stderr is scrubbed of it (the SDK and requests put api_key into URLs, and
the SDK print()s exception text).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import traceback
import urllib.parse
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OP = "/opt/homebrew/bin/op"
OP_ITEM = os.environ.get("KICK3D_OP_ROBOFLOW_ITEM", "")
OP_ACCOUNT = os.environ.get("KICK3D_OP_ROBOFLOW_ACCOUNT", "")
EXPECTED_NAMES = [
    "head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe",
]

_KEY: str | None = None
_KEY_READS = 0


# ---------------------------------------------------------------- scrubbing
def scrub(text) -> str:
    text = str(text)
    if _KEY:
        for variant in {_KEY, urllib.parse.quote(_KEY), urllib.parse.quote_plus(_KEY)}:
            text = text.replace(variant, "***")
    return re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", text)


class _ScrubStream:
    """Wraps stdout/stderr so nothing the SDK prints can carry the key."""

    def __init__(self, inner):
        self._inner = inner

    def write(self, s):
        return self._inner.write(scrub(s))

    def flush(self):
        self._inner.flush()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def install_scrubbing():
    if not isinstance(sys.stdout, _ScrubStream):
        sys.stdout = _ScrubStream(sys.stdout)
        sys.stderr = _ScrubStream(sys.stderr)


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 1Password
def _op_get_item(account=None):
    cmd = [OP, "item", "get", OP_ITEM, "--format", "json"]
    if account:
        cmd += ["--account", account]
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def _concealed_value(item_json: str) -> str | None:
    item = json.loads(item_json)
    for f in item.get("fields", []):
        if str(f.get("type", "")).upper() == "CONCEALED" and f.get("value"):
            return f["value"]
    return None


def read_key() -> str:
    """Read the key once per process. Plain `op item get` first (no vault argument). With several
    accounts `op` may refuse with a "multiple accounts" error (or not find the item in the default one);
    only then do we list the accounts and retry once per account, stopping at the first that returns the
    item, so there is no more unlocking than necessary."""
    global _KEY, _KEY_READS
    if _KEY is not None:
        return _KEY
    unset = [name for name in ("KICK3D_OP_ROBOFLOW_ITEM", "KICK3D_OP_ROBOFLOW_ACCOUNT") if not os.environ.get(name)]
    if unset:
        raise SystemExit(f"set {' and '.join(unset)} to name the 1Password item that holds the key (see tools/keyhelper/README.md)")
    _KEY_READS += 1
    # Ask the named account only, so there is a single 1Password prompt.
    r = _op_get_item(OP_ACCOUNT)
    if r.returncode != 0:
        raise SystemExit(f"op could not read '{OP_ITEM}' from {OP_ACCOUNT}: {r.stderr.strip()}")
    if False:
        first_err = r.stderr.strip()
        acc = subprocess.run([OP, "account", "list", "--format", "json"], capture_output=True, text=True,
                             stdin=subprocess.DEVNULL)
        accounts = []
        if acc.returncode == 0:
            accounts = [a.get("account_uuid") or a.get("user_uuid") for a in json.loads(acc.stdout)]
            accounts = [a for a in accounts if a]
        if not accounts:
            raise SystemExit(f"op could not read '{OP_ITEM}': {first_err}")
        errs = [first_err]
        for a in accounts:
            r = _op_get_item(a)
            if r.returncode == 0:
                break
            errs.append(r.stderr.strip())
        else:
            raise SystemExit(f"op could not read '{OP_ITEM}' from any of {len(accounts)} accounts: {errs}")
    key = _concealed_value(r.stdout)
    if not key:
        raise SystemExit(f"1Password item '{OP_ITEM}' has no CONCEALED field with a value")
    _KEY = key
    return key


# ---------------------------------------------------------------- dataset
def load_dataset(variant: str):
    root = HERE / "pulisic" / variant
    splits = {}
    for split in ("train", "valid"):
        d = root / split
        coco = json.loads((d / "_annotations.coco.json").read_text())
        cats = coco["categories"]
        if len(cats) != 1 or cats[0]["keypoints"] != EXPECTED_NAMES:
            raise SystemExit(f"{split}: categories do not match the 16 expected keypoint names")
        by_img = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        items = []
        for im in coco["images"]:
            items.append({
                "split": split, "path": d / im["file_name"], "image": im, "anns": by_img.get(im["id"], []),
                "view": im.get("view") or im["file_name"].split("_")[0], "coco": coco,
            })
        splits[split] = items
    return splits


def raw_annotation(item) -> dict:
    """One-image COCO document, same shape util/folderparser.py sends."""
    coco = item["coco"]
    return {
        "name": "annotation.coco.json",
        "rawText": json.dumps({
            "info": coco.get("info", {}), "licenses": coco.get("licenses", []),
            "categories": coco["categories"], "images": [item["image"]], "annotations": item["anns"],
        }),
    }


def vis_hist(items):
    c = Counter()
    for it in items:
        for a in it["anns"]:
            c.update(a["keypoints"][2::3])
    return dict(sorted(c.items()))


# ---------------------------------------------------------------- inspecting API responses
def _walk(o, path=""):
    yield path, o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o[:50]):
            yield from _walk(v, f"{path}[{i}]")


def find_names(resp):
    """Return (paths where the exact 16 names appear in order, paths where kp_N style names appear)."""
    good, bad = [], []
    for p, v in _walk(resp):
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            if v == EXPECTED_NAMES:
                good.append(p)
            elif all(re.fullmatch(r"kp_?\d+", x) for x in v):
                bad.append(p)
    return good, bad


def find_skeleton(resp):
    out = []
    for p, v in _walk(resp):
        if isinstance(v, dict):
            for k in v:
                if re.search(r"skeleton|edges|connections", k, re.I) and v[k]:
                    out.append((f"{p}.{k}", v[k]))
    return out


def find_keypoints(resp):
    return [(p, v) for p, v in _walk(resp) if p.endswith("keypoints") and isinstance(v, (list, dict)) and v]


def short(o, n=300):
    s = json.dumps(o, default=str)
    return s if len(s) <= n else s[:n] + f"...(+{len(s) - n} chars)"


def verify_roundtrip(ws, project, slug, image_id, sent_item, adapters):
    """Fetch project and image back and report. Returns True if names verified, False if wrong,
    None if the API response did not show them at all."""
    from roboflow.adapters import rfapi
    say("\n--- read-back ---")
    import time
    proj_resp = {}
    for attempt in range(6):   # a project made seconds ago can take a moment to be readable
        try:
            proj_resp = rfapi.get_project(adapters["key"], ws.url, slug)
            break
        except Exception as e:
            say(f"project not readable yet (try {attempt + 1}/6): {type(e).__name__}: {scrub(e)[:160]}")
            time.sleep(10)
    if not proj_resp:
        try:
            say("workspace projects:", [getattr(x, 'id', x) for x in ws.projects()] if callable(getattr(ws, 'projects', None)) else getattr(ws, 'project_list', '?'))
        except Exception as e:
            say("could not list projects:", type(e).__name__, scrub(e)[:160])
    say("project response top-level keys:", sorted(proj_resp.keys()))
    p = proj_resp.get("project", proj_resp)
    say("project keys:", sorted(p.keys()) if isinstance(p, dict) else type(p))
    say("project.type:", p.get("type"), "| public:", p.get("public"), "| classes:", short(p.get("classes")))
    try:
        img = project.image(image_id)
        say("image response keys:", sorted(img.keys()))
    except Exception as e:  # observed, not assumed
        img = {}
        say("could not fetch image details:", type(e).__name__, scrub(e))
    sources = {"project": proj_resp, "image": img}
    good, bad, skel, kps = [], [], [], []
    for name, r in sources.items():
        g, b = find_names(r)
        good += [f"{name}{x}" for x in g]
        bad += [f"{name}{x}" for x in b]
        skel += [(f"{name}{x}", v) for x, v in find_skeleton(r)]
        kps += [(f"{name}{x}", v) for x, v in find_keypoints(r)]
    say("16 correct names found at:", good or "nowhere")
    say("kp_N style names found at:", bad or "nowhere")
    sent_skel = sent_item["coco"]["categories"][0]["skeleton"]
    if skel:
        for p_, v in skel:
            same = v == sent_skel or v == [[a - 1, b - 1] for a, b in sent_skel] or v == [[a + 1, b + 1] for a, b in sent_skel]
            say(f"skeleton at {p_}: {len(v) if hasattr(v, '__len__') else '?'} entries, "
                f"{'same edges as sent (allowing 0/1 base)' if same else 'DIFFERS from sent'}; value {short(v)}")
    else:
        say(f"skeleton: no skeleton/edges key found in the responses (sent {len(sent_skel)} edges)")
    sent_v = Counter(sent_item["anns"][0]["keypoints"][2::3]) if sent_item["anns"] else {}
    say("visibility sent:", dict(sorted(sent_v.items())), "(2=seen, 1=estimated, 0=outside)")
    if kps:
        for p_, v in kps[:3]:
            say(f"keypoints at {p_}: {short(v, 400)}")
        for p_, v in kps:
            if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v) and len(v) % 3 == 0:
                say(f"  visibility received at {p_}:", dict(sorted(Counter(v[2::3]).items())))
    else:
        say("keypoints: not present in the project or image response (cannot see stored visibility from the API)")
    if bad and not good:
        say("RESULT: keypoint names were replaced by kp_N style names")
        return False
    if good:
        say("RESULT: keypoint names arrived intact" + ("" if skel else " (skeleton not visible in responses)"))
        return True
    say("RESULT: names not visible in any response; check them in the Roboflow UI (Classes / annotation editor)")
    return None


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", choices=["tight", "window"], required=True)
    ap.add_argument("--project-name", default=None, help="default pulisic-kick-<variant>")
    ap.add_argument("--workspace-name", default="3d Sports", help="expected workspace display name")
    ap.add_argument("--stage", choices=["test", "all"], default="test")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    project_name = args.project_name or f"pulisic-kick-{args.variant}"
    slug = re.sub(r"[^a-z0-9]+", "-", project_name.lower()).strip("-")
    batch = f"pulisic-{args.variant}"

    splits = load_dataset(args.variant)
    all_items = splits["train"] + splits["valid"]
    missing = [str(i["path"]) for i in all_items if not i["path"].is_file()]
    no_ann = [i["path"].name for i in all_items if not i["anns"]]
    say(f"variant={args.variant} project={slug} batch={batch} stage={args.stage}")
    for s, items in splits.items():
        say(f"  {s}: {len(items)} images, {sum(len(i['anns']) for i in items)} annotations, "
            f"views {dict(Counter(i['view'] for i in items))}, visibility {vis_hist(items)}")
    if missing:
        say("missing image files:", len(missing), missing[:3])
        return 2
    if no_ann:
        say("images without annotation (will be uploaded unannotated):", len(no_ann))
    todo = splits["train"][:1] if args.stage == "test" else all_items
    if args.dry_run:
        say(f"DRY RUN: would upload {len(todo)} image(s); no 1Password, no network.")
        for it in todo[:3] + todo[-1:]:
            say(f"  {it['split']:5} {it['path'].name} tags={[it['view'], it['split']]} "
                f"annotation bytes={len(raw_annotation(it)['rawText'])}")
        return 0

    install_scrubbing()
    key = read_key()
    from roboflow import Roboflow
    from roboflow.adapters import rfapi
    from roboflow.adapters.rfapi import AnnotationSaveError, ImageUploadError, RoboflowError

    rf = Roboflow(api_key=key)
    ws = rf.workspace()
    say(f"workspace: name={ws.name!r} url={ws.url!r}")

    def norm(s):
        return re.sub(r"\s+", "", str(s)).lower()

    if norm(ws.name) != norm(args.workspace_name):
        say(f"STOP: the key's default workspace is {ws.name!r}, expected {args.workspace_name!r}. Nothing uploaded.")
        return 2
    try:
        plan = rfapi.get_plan_info(key)
        flags = {p: v for p, v in _walk(plan) if re.search(r"private|public", p, re.I) and not isinstance(v, (dict, list))}
        say("plan:", plan.get("plan") if isinstance(plan, dict) else None, "| private/public fields:", flags or "none reported")
    except Exception as e:
        say("plan info unavailable:", type(e).__name__, scrub(e))

    # existing project?
    project = None
    try:
        project = ws.project(slug)
        say(f"project exists: {project.id} type={project.type} public={project.public}")
    except RoboflowError as e:
        text = scrub(e).lower()
        if e.status_code == 404 or (e.status_code in (400, 403) and ("not found" in text or "does not exist" in text)):
            say("project does not exist yet; creating it")
        else:
            say(f"STOP: could not look up project (status {e.status_code}): {scrub(e)[:300]}")
            return 2
    if project is None:
        try:
            # "Private" is what the SDK's own CLI passes and what create_project documents; never public.
            project = ws.create_project(project_name, "keypoint-detection", "Private", "player")
        except Exception as e:
            say(f"STOP: private keypoint project creation refused ({type(e).__name__}: {scrub(e)[:300]}). "
                "Not falling back to a public project. Create it in the web UI or upgrade the plan.")
            return 2
        say(f"created: {project.id} type={project.type} public={project.public}")
    if project.public or project.type != "keypoint-detection":
        say(f"STOP: project is public={project.public} type={project.type}; need private keypoint-detection.")
        return 2
    slug = project.id.rsplit("/")[1]

    stats = Counter()
    per_split = {s: Counter() for s in splits}
    failures = []
    first_image_id = None
    for n, it in enumerate(todo, 1):
        name, split = it["path"].name, it["split"]
        try:
            img, _, _ = project.upload_image(
                image_path=str(it["path"]), split=split, batch_name=batch, tag_names=[it["view"], split],
                num_retry_uploads=2)
            image_id = img["id"]
            first_image_id = first_image_id or image_id
            dup = bool(img.get("duplicate"))
            outcome = "duplicate" if dup else "uploaded"
            if it["anns"]:
                ann, _, _ = project.save_annotation(
                    annotation_path=raw_annotation(it), image_id=image_id, job_name=batch,
                    annotation_overwrite=False, num_retry_uploads=2)
                if ann.get("warn") == "already annotated":
                    outcome += "+annotation-kept"
                else:
                    outcome += "+annotated"
            stats[outcome] += 1
            per_split[split][outcome] += 1
            say(f"[{n}/{len(todo)}] {split} {name}: {outcome} ({image_id})")
        except (ImageUploadError, AnnotationSaveError) as e:
            failures.append((name, type(e).__name__, scrub(e)[:200]))
            per_split[split]["failed"] += 1
            say(f"[{n}/{len(todo)}] {split} {name}: FAILED {type(e).__name__}: {scrub(e)[:200]}")
        except Exception as e:
            failures.append((name, type(e).__name__, scrub(e)[:200]))
            per_split[split]["failed"] += 1
            say(f"[{n}/{len(todo)}] {split} {name}: FAILED {type(e).__name__}: {scrub(e)[:200]}")

    say("\n--- summary ---")
    for s in splits:
        say(f"{s}: {dict(per_split[s])}")
    say("total:", dict(stats), "failures:", len(failures))
    for f in failures[:20]:
        say("  failed:", f)
    if not args.stage == "test":
        say("No dataset version generated and no training started.")

    rc = 1 if failures else 0
    if args.stage == "test" and first_image_id:
        ok = verify_roundtrip(ws, project, slug, first_image_id, todo[0], {"key": key})
        if ok is False:
            rc = 3
        elif ok is None:
            say("(exit code stays 0/1: names unverifiable via API; confirm in the UI before running --stage all)")
    return rc


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit:
        raise
    except BaseException as e:  # never print a raw traceback: it can carry request URLs with the key
        print(f"ERROR {type(e).__name__}: {scrub(e)}", file=sys.stderr)
        print(scrub(traceback.format_exc()), file=sys.stderr)
        code = 1
    sys.exit(code)

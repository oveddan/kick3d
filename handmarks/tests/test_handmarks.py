"""uv run -q --with pytest pytest -q handmarks/tests       (the marks go to temporary folders, never to handmarks/marks)"""
import importlib.util, json, threading, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parent
def module(name):
    s = importlib.util.spec_from_file_location("handmarks_" + name, HERE / f"{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
V = module("server"); FR = json.loads((HERE / "frames.json").read_text()); PR = json.loads((HERE / "proposals.json").read_text()); ID = "front_+000"


@pytest.fixture
def st(tmp_path): return V.Store(FR, PR, tmp_path)
def do(st, action, **q): return st.act(action, {"picture": ID, "who": "test", "rev": st.read(ID)["rev"], "seconds": 1.5, "zoom": 4, **q})
def click(st, j, dx=10, **q): c = st.frames[ID]["crop"]; return do(st, "mark", joint=j, status="placed", origin="clicked", x=c[0] + dx, y=c[1] + 20.25, **q)
def feet(st):
    for j in V.FEET[:3]: click(st, j)
    do(st, "mark", joint="left_toe", status="hidden")


def test_saved_at_once_and_history_grows(st, tmp_path):
    click(st, "right_ankle"); click(st, "right_ankle", 30); d = json.loads((tmp_path / f"{ID}.json").read_text()); c = st.frames[ID]["crop"]
    m = d["marks"]["right_ankle"]; assert (m["x"], m["y"], m["status"], m["stage"], m["seconds"], m["zoom"], m["who"]) == (c[0] + 30, c[1] + 20.25, "placed", 1, 1.5, 4, "test") and m["at"]
    assert len(d["history"]) == 2 and d["history"][1]["before"]["right_ankle"]["x"] == c[0] + 10
    assert V.Store(FR, PR, tmp_path).view(ID)["marks"] == d["marks"]                    # a restart loses nothing


def test_blind_until_locked(st):
    assert st.view(ID)["proposals"] is None
    with pytest.raises(V.Refused): do(st, "lock")
    with pytest.raises(V.Refused): do(st, "mark", joint="head", status="placed", origin="accepted")
    with pytest.raises(V.Refused): do(st, "accept_rest")
    feet(st); v = do(st, "lock"); assert set(v["proposals"]) == set(V.OTHERS) and not set(v["proposals"]) & set(V.FEET)
    with pytest.raises(V.Refused): click(st, "right_ankle")
    with pytest.raises(V.Refused): do(st, "undo")                                       # undo does not reach behind the lock


def test_check_accept_drag_undo_finish(st):
    feet(st); do(st, "lock"); do(st, "mark", joint="head", status="placed", origin="accepted", x=1, y=1); click(st, "left_knee"); do(st, "mark", joint="right_hip", status="cant_tell")
    with pytest.raises(V.Refused): do(st, "finish")
    v = do(st, "accept_rest"); m = v["marks"]; assert len(m) == 15 and [m["head"]["x"], m["head"]["y"]] == PR["pictures"][ID]["head"] and m["right_hip"]["x"] is None
    assert m["left_wrist"]["accepted_together"] == 8 and m["left_knee"]["proposal"] == PR["pictures"][ID]["left_knee"]
    assert len(do(st, "undo")["marks"]) == 7 and "right_hip" not in do(st, "undo")["marks"]
    do(st, "accept_rest"); assert do(st, "finish")["finished_at"] and st.state()["pictures"][[p["id"] for p in FR["frames"]].index(ID)]["finished"]


def test_reopen_is_flagged_and_the_blind_marks_stay(st):
    feet(st); do(st, "lock"); v = do(st, "reopen"); assert v["proposals"] is None and v["stage"] == "reopened"
    click(st, "right_toe", 50)
    do(st, "lock"); do(st, "mark", joint="head", status="placed", origin="accepted"); assert not any("proposal" in m for m in do(st, "reopen")["marks"].values())
    with pytest.raises(V.Refused): do(st, "accept_rest")
    do(st, "lock"); d = st.read(ID); x0 = st.frames[ID]["crop"][0]
    assert d["marks"]["right_toe"]["reopened_after_proposals"] and "reopened_after_proposals" not in d["marks"]["right_ankle"]
    assert d["blind"]["marks"]["right_toe"]["x"] == x0 + 10 and d["marks"]["right_toe"]["x"] == x0 + 50 and len(d["reopened"]) == 2


def test_refuses_stale_windows_bad_values_and_damaged_files(st, tmp_path):
    click(st, "right_ankle")
    with pytest.raises(V.Refused): click(st, "right_ankle", rev=0)
    for bad in (dict(x=float("nan")), dict(x=-900), dict(x=True), dict(joint="nose"), dict(status="maybe"), dict(picture="../x"), dict(who="")):
        with pytest.raises(V.Refused): do(st, "mark", **{**dict(joint="right_toe", status="placed", origin="clicked", x=st.frames[ID]["crop"][0] + 5, y=st.frames[ID]["crop"][1] + 5), **bad})
    (tmp_path / f"{ID}.json").write_text("{broken")
    with pytest.raises(ValueError): st.view(ID)
    assert (tmp_path / f"{ID}.json").read_text() == "{broken"


def test_http_hides_the_proposals_and_refuses_other_sites(st):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), None); port = srv.server_port; srv.RequestHandlerClass = V.handler(st, port); threading.Thread(target=srv.serve_forever, daemon=True).start(); u = f"http://127.0.0.1:{port}"
    try:
        for p in ("/proposals.json", "/marks/" + ID + ".json", "/../proposals.json", "/server.py"):
            with pytest.raises(urllib.error.HTTPError): urllib.request.urlopen(u + p)
        assert json.load(urllib.request.urlopen(u + "/api/picture/" + ID))["proposals"] is None
        body = json.dumps(dict(picture=ID, who="t", rev=0)).encode()
        with pytest.raises(urllib.error.HTTPError): urllib.request.urlopen(urllib.request.Request(u + "/api/skip", body, {"Content-Type": "application/json", "Origin": "http://evil.example"}))
        assert json.load(urllib.request.urlopen(urllib.request.Request(u + "/api/skip", body, {"Content-Type": "application/json", "Origin": u})))["skipped"]
    finally: srv.shutdown(); srv.server_close()


def test_frozen_list():
    S = module("select"); F = FR["frames"]; assert S.digest(F) == FR["sha256"] and len(F) == 36 and all(set(p) == set(V.OTHERS) for p in PR["pictures"].values())
    for v in S.VIEWS:
        o = [f["offset"] for f in F if f["view"] == v]; assert len(o) == 12 and min(np.diff(o)) >= S.MIN_GAP


def test_crops_sit_where_frames_json_says():
    """Our crop against the project's own crop of the same frame, on the pixels both cover: catches a wrong frame or a shifted corner."""
    E = {e["id"]: e for e in json.loads((ROOT / "baseline/sam3d/out_kick/index.json").read_text())["entries"]}
    for f in FR["frames"]:
        a = cv2.imread(str(HERE / "crops" / f"{f['id']}.png")).astype(int); b = cv2.imread(str(ROOT / "baseline/sam3d/out_kick/crops" / f"{f['id']}.jpg")).astype(int); p, q = f["crop"], E[f["id"]]["crop"]
        x0, y0, x1, y1 = max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])
        def diff(dx): return np.abs(a[y0 - p[1]:y1 - p[1], x0 - p[0] + dx:x1 - p[0] - 2 + dx] - b[y0 - q[1]:y1 - q[1], x0 - q[0]:x1 - q[0] - 2]).mean()
        assert diff(0) < 4 and diff(0) < min(diff(1), diff(2)), (f["id"], diff(0), diff(1))


def test_order_is_balanced_and_the_page_carries_it():
    O = json.loads((HERE / "order.json").read_text()); F = {f["id"]: f for f in FR["frames"]}; order = O["order"]
    assert O["frames_sha256"] == FR["sha256"] and sorted(order) == sorted(F) and module("order").make(FR["frames"]) == order
    line = next(l for l in (HERE / "web/app.js").read_text().splitlines() if l.startswith("const ORDER = ")); assert json.loads(line[14:].rstrip(";")) == order
    assert [F[i]["view"] for i in order] == ["live", "side", "front"] * 12
    assert all(len({F[i]["phase"] for i in order[k:k + 3]}) == 3 for k in range(0, 36, 3))
    for k in range(0, 36, 12):
        for v in ("live", "side", "front"): assert {"approach", "inverted/contact", "landing"} <= {F[i]["phase"] for i in order[k:k + 12] if F[i]["view"] == v}

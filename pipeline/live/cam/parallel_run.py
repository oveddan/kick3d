"""The camera solver with its independent pieces spread over cores. The same answers as solve.solve, sooner. Two ways to run it, sharing everything but the processes:

    solve(picture, marks)      one picture, the whole machine, in its own process: the hosted block (pipeline/workflows_hosted/camera/parallel_solve.py). Learned kind only.
    Cores(pool, workers)       the laptop chain, `pipeline/live/run.py --cam-parallel`: many pictures at once in the camera workers that are there anyway. Both kinds.

No solver code is copied or changed: the functions of pipeline/live/cam are called as they are, and only who runs them changes.
    1. the starting cameras (learned_solve.starts) need the keypoints only. No starting camera means no answer, whatever the paint says: then the answer goes out
       at once. (The classical kind has no such short cut: its starting cameras come from the paint, and finding them is not split.)
    2. the search for paint (assign.Evidence): twelve directions, twice (lines, goal posts), one thread each. The work is in OpenCV and big arrays, which do not hold
       Python's lock.
    3. naming lines from each start (by_names): 48 tries (classical: 120), any process
    4. the paint search (snap_refine): up to 18 tries, any process
Every result is put back in the order the serial code would have had it, so the answer does not depend on who finishes first.
"""
import importlib.util
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as Late
from pathlib import Path

_W = {}         # what the forked workers read: set before the fork
_copies = []


# ---- the pieces both ways share
def _directions(lines, threads):
    """lines.ridges and lines.thin, one direction per thread: twelve copies of the module, each with one direction in its list."""
    if not _copies:
        for a in lines.ANG:
            s = importlib.util.spec_from_file_location("lines_%d" % a, lines.__file__); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
            m.ANG = lines.ANG[lines.ANG == a]; _copies.append(m)

    def ridges(im, *a, **k):
        best = ori = None
        for b, o in threads.map(lambda m: m.ridges(im, *a, **k), _copies):       # map keeps the order: on a tie the first direction wins, as in the serial code
            if best is None:
                best, ori = b, o
            else:
                w = b > best; best[w] = b[w]; ori[w] = o[w]
        return best, ori

    def thin(best, ori):
        out = None
        for t in threads.map(lambda m: m.thin(best, ori), _copies):
            out = t if out is None else out | t
        return out
    return ridges, thin


def _tries(kind, st):
    """Every (camera, reaches) the serial solver gives to by_names, in its order (learned_solve.solve, assign.solve)."""
    return [(s[1], r) for s in st[:24 if kind == "learned" else 60] for r in ((30, 12), (12, 8))]


def _serial(kind, ev, rec, st, named, snapped=None):
    """The serial solver itself, with the answers of by_names (`named`) and snap_refine (`snapped`) already there: it asks for them in the order they are in.
    Without `snapped`: which paint searches it wants. -> (camera record, [(camera, reaches)])"""
    import assign as A
    import learned_solve as B
    keep = A.by_names, B.by_names, A.snap_refine, B.starts
    names, snaps, asked = iter(named), iter(snapped or ()), []

    def snap(_, c, r):
        asked.append((c, r))
        return (None, {}) if snapped is None else next(snaps)
    try:
        A.by_names = B.by_names = lambda *_: next(names)
        A.snap_refine, B.starts = snap, lambda _: st
        return (B.solve(ev, rec)[2] if kind == "learned" else A.solve(ev, st)), asked
    finally:
        A.by_names, B.by_names, A.snap_refine, B.starts = keep


def _widest(asked):
    """The order to start the paint searches in: the longest ones first."""
    return sorted(range(len(asked)), key=lambda i: -sum(asked[i][1]))


def _answer(kind, r, j, t0):
    from common import cam_json
    from solve import about_markings
    return dict(accepted=j["accepted"], why=j.get("why"), score=round(r["check"]["S"], 3) if r else None, camera=cam_json(r["cam"]) if j["accepted"] else None, found=cam_json(r["cam"]) if r else None,
                kind=kind, choice=j.get("choice"), seconds=round(time.time() - t0, 1), **about_markings(r))


def _failed(kind, error, t0):
    return dict(accepted=False, why=[repr(error)[:200]], score=None, camera=None, kind=kind, seconds=round(time.time() - t0, 1))


def _full(im):
    import cv2
    return im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)


# ---- one picture, the whole machine: forks
def _named(i):
    return _W["A"].by_names(_W["ev"], *_W["by_names"][i])


def _snapped(i):
    return _W["A"].snap_refine(_W["ev"], *_W["snap"][i])


def _find_starts(pipe, B, rec):
    try:
        pipe.send(B.starts(rec))
    except Exception as error:  # noqa: BLE001
        pipe.send(error)
    pipe.close()


def solve(im, rec, workers=16):
    """The same answer as solve.solve("learned", im, rec), plus how long each step took. Call it once per process: it swaps functions in modules."""
    import assign as A
    import learned_solve as B
    import lines
    import paint
    import solve as one
    t0 = time.time(); took = {}; last = [t0]

    def lap(name):
        now = time.time(); took[name] = round(now - last[0], 3); last[0] = now
    fork = mp.get_context("fork")
    im = _full(im)
    try:
        here, there = fork.Pipe(False)
        child = fork.Process(target=_find_starts, args=(there, B, rec), daemon=True); child.start(); there.close()
        threads = ThreadPoolExecutor(workers); side = ThreadPoolExecutor(2)
        lines.ridges, lines.thin = _directions(lines, threads)
        posts = side.submit(A.uprights, im); A.uprights = lambda _: posts.result()
        evidence = side.submit(A.Evidence, im)
        st = here.recv(); child.join()
        if isinstance(st, Exception):
            raise st
        lap("starts")
        if not st:
            r, ev = None, None
        else:
            ev = evidence.result(); paint.grass(im); lap("rest of the paint evidence")
            threads.shutdown(); side.shutdown()
            _W.update(A=A, ev=ev, by_names=_tries("learned", st))

            def spread(f, order):
                with fork.Pool(min(workers, max(len(order), 1))) as pool:
                    jobs = {i: pool.apply_async(f, (i,)) for i in order}
                    return [jobs[i].get() for i in range(len(order))]
            named = spread(_named, range(len(_W["by_names"]))); lap("naming the lines")
            _W["snap"] = _serial("learned", ev, rec, st, named)[1]
            r = _serial("learned", ev, rec, st, named, spread(_snapped, _widest(_W["snap"])))[0]; lap("paint search")
        r, j = one.choose(ev, r); lap("judge")
    except Exception as error:  # noqa: BLE001
        return dict(_failed("learned", error, t0), steps=took)
    return dict(_answer("learned", r, j, t0), steps=took)


def finish(text):
    """Print the answer and leave at once, without waiting for a search for paint that is no longer needed."""
    print(text); sys.stdout.flush(); os._exit(0)


# ---- many pictures at once: small jobs for the workers of a pool. What several of them need lies in a folder, one per solve
_held = OrderedDict()       # in a worker: the last paint evidence it used


def _put(folder, name, what):
    with open(Path(folder) / name, "wb") as f:
        pickle.dump(what, f, protocol=5)


def _get(folder, name):
    with open(Path(folder) / name, "rb") as f:
        return pickle.load(f)


def _evidence(folder):
    if folder not in _held:
        _held[folder] = _get(folder, "evidence")
        while len(_held) > 2:
            _held.popitem(last=False)
    _held.move_to_end(folder)
    return _held[folder]


def _job_starts(folder, rec):
    import solve as one
    one.warm()
    import learned_solve as B
    st = B.starts(rec)
    _put(folder, "starts", st)
    return len(st)


def _job_evidence(folder, kind, im, threads):
    """The paint in the picture and, for the classical kind, the starting cameras in it. -> how many starting cameras (learned: None)"""
    import solve as one
    one.warm()
    import assign as A
    import lines
    im = _full(im)
    if threads > 1:
        keep = lines.ridges, lines.thin, A.uprights
        with ThreadPoolExecutor(threads) as pool, ThreadPoolExecutor(1) as side:
            try:
                lines.ridges, lines.thin = _directions(lines, pool)
                posts = side.submit(keep[2], im); A.uprights = lambda _: posts.result()
                ev = A.Evidence(im)
            finally:
                side.shutdown()
                lines.ridges, lines.thin, A.uprights = keep
    else:
        ev = A.Evidence(im)
    _put(folder, "evidence", ev)
    if kind == "learned":
        return None
    h = A.hypotheses(ev)
    _put(folder, "starts", h[0][:60] if h else [])
    return len(h[0]) if h else 0


def _job_names(folder, kind, some):
    import assign as A
    ev, tries = _evidence(folder), _tries(kind, _get(folder, "starts"))
    return [pickle.dumps(A.by_names(ev, *tries[i])) for i in some]


def _job_ask(folder, kind, rec, named):
    named = [pickle.loads(x) for x in named]
    asked = _serial(kind, _evidence(folder), rec, _get(folder, "starts"), named)[1]
    _put(folder, "named", named); _put(folder, "asked", asked)
    return _widest(asked)


def _job_snap(folder, i):
    import assign as A
    return pickle.dumps(A.snap_refine(_evidence(folder), *_get(folder, "asked")[i]))


def _job_end(folder, kind, rec, snapped, picture):
    import solve as one
    ev = _evidence(folder)
    r = _serial(kind, ev, rec, _get(folder, "starts"), _get(folder, "named"), [pickle.loads(x) for x in snapped])[0]
    r, j = one.choose(ev, r)
    if j["accepted"] and picture:
        import cv2
        from draw import draw
        cv2.imwrite(picture, draw(ev.im.copy(), r["cam"], (255, 255, 0), 2), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return _answer(kind, r, j, time.time())


class Cores:
    """Stands in for the pool of camera workers: submit(solve.solve, ...) is split into small jobs for that same pool, anything else goes to it as it is.
    No process is added. What is left to one core per picture: joining line pieces, and the classical kind's starting cameras."""

    def __init__(self, pool, workers):
        import solve as one
        self.pool, self.workers, self.whole = pool, workers, one.solve
        self.folder = tempfile.mkdtemp(prefix="kick3d_cams_")
        self.leads = ThreadPoolExecutor(workers)        # they only wait, in this process: at most as many pictures in work as there are workers, as before
        self.lock, self.open = threading.Lock(), 0

    def submit(self, f, *a, **k):
        return self.leads.submit(self._solve, *a, **k) if f is self.whole else self._job(f, *a, **k)

    @property
    def _processes(self):       # run.py stops the workers at the end
        return self.pool._processes

    def close(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def _job(self, f, *a, **k):
        def done(_):
            with self.lock:
                self.open -= 1
        with self.lock:
            self.open += 1
        job = self.pool.submit(f, *a, **k)
        job.add_done_callback(done)
        return job

    def _solve(self, kind, im, rec=None, picture=None):
        t0, folder = time.time(), tempfile.mkdtemp(dir=self.folder)
        none = dict(accepted=False, why=["no camera found"], score=None, camera=None, found=None, kind=kind, choice="best")
        try:
            starts = None
            if kind == "learned":
                starts = self._job(_job_starts, folder, rec)
                try:
                    with self.lock:
                        idle = self.open < self.workers
                    if not starts.result(timeout=0.1 if idle else None):        # with too few markings the answer is there in 15 ms
                        return dict(none, seconds=round(time.time() - t0, 1))
                except Late:
                    pass                                    # there are some to try: meanwhile an idle worker gets on with the paint
            paint = self._job(_job_evidence, folder, kind, im, min(12, max(1, self.workers - self.open)))      # threads only for cores that have nothing to do
            count = starts.result() if starts else paint.result()
            if not count:
                return dict(none, seconds=round(time.time() - t0, 1))
            paint.result()
            n = 2 * min(count, 24 if kind == "learned" else 60)
            groups = [list(range(i, min(i + 4, n))) for i in range(0, n, 4)]
            named = [x for j in [self._job(_job_names, folder, kind, g) for g in groups] for x in j.result()]
            jobs = {i: self._job(_job_snap, folder, i) for i in self._job(_job_ask, folder, kind, rec, named).result()}
            a = self._job(_job_end, folder, kind, rec, [jobs[i].result() for i in range(len(jobs))], picture).result()
            return dict(a, seconds=round(time.time() - t0, 1))
        except BrokenExecutor:
            raise
        except Exception as error:  # noqa: BLE001
            return _failed(kind, error, t0)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

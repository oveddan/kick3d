"""0. Does the fit as these scripts import it give the saved pipeline/ronaldo/auto/fit/body.json again? Writes only cache/reproduce.json."""
from acc import *


def main():
    P, notes = TF.load(); P, use = ronaldo(); at, Xa = TF.start(P, use); F = TF.Fit(P, use).run(at, Xa)
    old = json.loads((ROOT / "pipeline/ronaldo/auto/fit/body.json").read_text()); t = np.array(old["t"]); X, sd, n, q = TF.table(P, F, t)
    d = np.abs(X.round(4) - np.array(old["xyz"])); ds = np.abs(sd.round(4) - np.array(old["sd_m"]))
    out = dict(cameras=TF.CAMS, shots=TF.SHOTS, pictures_used=len(F.P), answered=notes["answered"], saved_used=old["pictures"]["used"], max_xyz_diff_m=float(d.max()), max_joint_distance_m=float(np.linalg.norm(X.round(4) - np.array(old["xyz"]), axis=-1).max()), max_sd_diff_m=float(ds.max()), n_shots_differ=int((n != np.array(old["n_shots"])).sum()))
    save("reproduce", out); print(out)


if __name__ == "__main__": main()

1. **Verdict**: Request changes.

2. **Bugs or wrong results**
- `checks/outline/outline_check.py:score_picture`, `write_md`: `reproj_px` takes `np.median` over joints, not `np.max`. `summary.md` wrongly reports "within 0.011 px in the worst picture"; that is the worst picture's *median* joint error.
- `checks/outline/outline_check.py:block_boot`: With `BLOCK = 5`, `ground` (5 moments) has 1 block—producing degenerate zero-width CIs (`[+0.071, +0.071]`)—and `upright` (8 moments) has 2 blocks (3 distinct resamples).
- `checks/outline/outline_check.py:sensitivity`: `newly_flagged` (`v < FLAG_INSIDE <= base`) and `score_drops_0.25` (`v <= base - 0.25`) divide by all `n` trials, including limbs already below `0.5` or `0.25` that cannot trigger—understating sensitivity (especially for feet). Perturbing along 8 compass angles also moves along the bone, not just "sideways".
- `checks/outline/outline_check.py:main` (`right_foot_verdict`): Hardcoded prose contradicts the table: at `live_-006`, SAM 2D and `tri` both score `1.00` (not `0.90-1.00`); "Only the side view behaves" ignores `live_-004` flagging `tri` (`0.00` vs hand `1.00`).
- `checks/outline/outline_check.py:score_picture`: Hardcodes `{e['id']}_0.ply` regardless of which person `K.read_person` chose; `main` only reports median-of-medians `joint_to_mesh_px`, hiding any mismatched frame.

3. **Claims not supported by the method**
- **"A modest answer on arms"** (PR body): On clean masks, 95% CIs for `arms` (`[-0.000, +0.069]`) and `forearm` (`[-0.002, +0.126]`) cross zero; in `airborne inverted` (54/93 frames), arms differ by `+0.006 [-0.008, +0.024]`. The `-0.3` to `-0.5 cm` wrist gap is confounded by outline-input bias.
- **Mesh/3D projection**: `P3 = m["kp3"] + m["t"]` omits `mesh_mask`'s 180° x-rotation (contrary to the "projected the same way" comment), and median-only summaries do not bound worst-case errors.
- **Truncated context**: `summary.md` cuts off after the sanity-test verdict and `baseline/sam3d/{common,compare}.py` are absent, so rendered Sensitivity/Self-occlusion/Flag outputs and `C.project`/`K.read_person` cannot be checked.

4. **What to change before merging**
1. In `sensitivity`, restrict denominators to eligible limbs (`base >= FLAG_INSIDE`, `base >= 0.25`) and align the "sideways" description with the perturbation directions.
2. In `block_boot`/`write_md`, output `n/a` instead of 95% CIs when `len(blocks) < 4`.
3. Use `np.max` for `reproj_px` (or label it median), report max `joint_to_mesh_px`, and match the `.ply` index to `K.read_person` (or assert one person).
4. Compute `right_foot_verdict` numbers from `S["right_foot"]` and fix the `live_-006`/`live_-004` text.
5. Qualify the PR/summary arms conclusion to note clean-mask and airborne-inverted results are consistent with zero.

cost: $0.2236
tokens: 15729 in, 14360 out
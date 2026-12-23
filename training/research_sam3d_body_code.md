# SAM 3D Body code: what to borrow for the body fitter

2026-12-22. Read, not run. Repos: [S] facebookresearch/sam-3d-body (`b5c765a`), [M] facebookresearch/MHR (`eaa6b64`). Both addresses are right. **R** = read in code, **I** = inferred, **D** = measured on our stored answers.

## Recommendation, in order of value

| | What | Effort (estimate) | Risk |
|---|---|---|---|
| 1 | Our own small fitter, MHR's ideas: one set of sizes per clip, angles per frame, soft limits, whole-body position first | 1-2 h extra | Low |
| 2 | Start from the `keypoints_3d` we already have, turned into world axes | 1-2 h | Low. Depth is a one-picture guess |
| 3 | Take joint limits and rest skeleton from MHR's `rig.npz`; port `_Skeleton.forward` and `_ParameterTransform.forward` ([M] `mhr/_torch_rig.py`) to numpy | 4-6 h | Medium. Needs a 241 KB download; limits unseen |
| 4 | Re-ask the API with `include_mhr_params` on | 1 h, about $1.86 for 93 pictures | Low value unless we do 3 |
| 5 | Prompts in a loop instead of a fitter | Days, own GPU | High. No |

## 1. Body model
- 127 joints; 204 numbers: 136 pose (6 whole-body, 130 joint) and 68 sizes. **R** [S] `models/heads/mhr_head.py` `MHRHead.mhr_forward`.
- Joints use XYZ Euler angles. The network predicts 6D (3-axis joints) or sine/cosine (1-axis), then converts. **R** [S] `models/modules/mhr_utils.py` `compact_cont_to_model_params_body`.
- A parameter named `l_knee_bend` (**R** [M] `web-viewer/tests/test_server.py`) suggests a hinge knee (**I**).
- Bone lengths come from the 68 sizes, which the network drives with 28 numbers. The 45 shape numbers move only the skin. So sizes can stay fixed while pose changes. **R** [M] `mhr/_model.py` `MHR.forward`. Six pose numbers are translations and may change lengths too (**I**): keep them at zero.
- Limits exist as min, max and weight (**R** [M] `mhr/_rig_schema.py`), but the values are only in the download. I found no pose prior in either repo.
- Forward kinematics is plain PyTorch, no compiled library: `_Skeleton.forward`. **R**

## 2. Outputs

| Field | Code returns (**R** `SAM3DBodyEstimator.process_one_image`) | In our stored files (**D**) |
|---|---|---|
| 2D joints | 70 x 2 | yes |
| 3D joints | 70 x 3 | yes |
| Camera shift, focal, box | 3, 1, 4 | yes |
| Mesh | 18,439 points | yes, as .ply |
| Joint angles | 133, plus 3 global, 108 hand | **no** |
| Sizes / shape | 28 / 45 | **no** |
| Rig joints, rotations, full vector | 127 x 3, 127 x 3 x 3, 204 | **no** |
| Per-joint confidence | none | none |

- We have no angles because our runs sent `include_mhr_params: false`. fal's default is true. What it then returns is untested.
- Order (`metadata/mhr70.py`): 0-4 face, 5-8 shoulders, elbows, 9-14 hips, knees, ankles, 15-17 left big toe, small toe, heel, 18-20 right, 21-62 hands, wrists, 63-68 extra elbow and shoulder points, 69 neck.
- No uncertainty anywhere in the released code. **R** (search)
- **The 2D joints are not detections.** They are its 3D body drawn through its camera. **R** `PerspectiveHead.perspective_projection`; **D** we reproduce them to 0.02 px. Hidden joints always get a position, so we need our own trust test.
- Its body changes size between frames: thigh length varies 2.5-4.7% (standard deviation) within an angle, and the averages are 39 to 42 cm across angles. **D** One fixed body should help (**I**).

## 3. Prompts
- Each point becomes a token: position plus joint number. Masks become image-shaped features. **R** `PromptEncoder._embed_keypoints`, `SAM3DBody._get_mask_prompt`.
- `run_keypoint_prompt` exists, but the public estimator and fal take no caller points. **R**
- A prompt is a hint: nothing forces the answer onto it, and there is no strength setting. **R** It sees one picture at a time, so it cannot enforce one body or smoothness.

## 4. Fitting code
- None for joints, several cameras or smoothing. **R** (search)
- [M] `tools/mhr_smpl_conversion/` fits mesh to mesh (**R**):
  - `pymomentum_fitting.py`: Levenberg-Marquardt, limits and vertex position both weight 1.0, up to 5 steps per stage. Order: face, body position, torso, limbs, all. Needs compiled PyMomentum. Sequences: each frame starts from the last.
  - `pytorch_fitting.py`: Adam on edge (L1) and vertex (squared) error, optional single identity, no joint limits.

## 5. Camera, and our sideways miss
- Full perspective. Focal comes from the caller, a field-of-view model (MoGe-2), or the image diagonal. Distance comes from focal and box size. **R** `prepare_batch`, `run_moge`, `PerspectiveHead`.
- From our crops it assumes a close camera: 9 m against 104 real (front), 16 against 69 (live), 15 against 53 (side). **D**
- Swapping in the real distance, same 3D body, moves the ankles sideways by a median under 0.5 px, at most 2.4 px (front), with changing sign. **D** That does not explain a steady 3 to 11 px.
- A learned, view-dependent error remains possible. But our hand marks miss the same way, so the model is unlikely to be the main cause. **I**

## 6. Licence
- [S] code and weights: SAM License. Use and changes allowed; pass the licence on if shared; bans military use and reverse engineering.
- [M] code: Apache 2.0. The asset zip has its own `LICENSE.txt`, not read.
- An internal demo with MHR's skeleton looks allowed, subject to that file.

## Not verified
- Joint names, parents, limits and knee/elbow axes: only in the undownloaded files.
- The 70-joint mapping from the rig is only in SAM's weights (`keypoint_mapping`). We would work out heel, toe and ankle offsets ourselves.

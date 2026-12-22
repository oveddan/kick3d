1. **Verdict**: Request changes.

2. **Bugs or wrong results**

- `client.available()` in `tools/keyhelper/client.py` only checks `keyhelper == 1`, not whether the requested service has a key. In `Fal._req` (`baseline/sam3d/run_sam3d.py`) and `post` (`baseline/sam3d/seg_mask.py`), presence of any helper suppresses the direct `op` fallback. If that service was unavailable at helper start, every call fails instead of falling back or naming the unavailable service up front.
- `Fal._req` in `run_sam3d.py`: the helper branch sits before the existing `try`, and `client.request` raises `KeyHelperError` for helper-side 403/503/502/504 responses. Callers expecting the old `(status, dict)` tuple will crash — e.g. on cap/session/service errors — instead of handling/reporting the failure. The 429 path returning a tuple doesn’t cover this.
- `State.forward` in `keyhelper.py` increments the call cap before the upstream attempt, so timeouts/502s consume session budget. That may be intended, but it interacts badly with the README’s own warning that hitting the cap mid-poll loses a possibly-billed fal job; failed polls make that more likely, not just successful calls.

3. **Claims not supported by the method**

- “47 of 47” is rehearsal with fake `op`, fake keys and a fake upstream; README itself says the first real call is the first real test. It does not support real 1Password item shapes, real provider auth/header quirks, TLS behavior, or fal polling against the real service.
- “None can read a key” is stronger than shown. The helper scrubs known raw/URL/base64 forms and blocks debugger attach, but an allowlisted upstream response carrying the key in another encoding would be returned after `scrub_bytes` misses it. Same-user callers also can use the keys within caps, as stated.
- The diff shown does not include the claimed wiring for `ronaldo/auto/run_body.py`, `ronaldo/auto/seg_all.py`, or `WIRING.md`/`label_shots.py`; too truncated/absent to judge those.

4. **What to change before merging**

1. Make availability per-service: expose/check `status()["services"][service]["available"]` in wired scripts, and fall back to `op` or fail cleanly before work starts.
2. Make helper errors obey existing caller contracts: convert `KeyHelperError` to the expected `(status, {"error_text"...})` shape, or update all callers; add rehearsal cases for 503 and 502/504 through the wired scripts.
3. Decide explicitly whether failed upstream attempts consume caps; if not, count only dispatched responses, and document the fal mid-poll risk accordingly.
4. Weaken “cannot read the keys” to the tested scrubbing/attach limits, and include the missing `ronaldo/auto` and `WIRING.md` diffs for review.

cost: $0.1441
tokens: 20344 in, 3136 out
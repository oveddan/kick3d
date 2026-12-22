1. **Verdict**: Request changes.

2. **Bugs or wrong results**
- `tools/keyhelper/keyhelper.py` (`remember`): `{f.replace(e, e.lower()) for f in list(forms) for e in ("%2B", "%2F", "%3D", "%3A")}` lowercases one escape per copy. Any key with two or more escaped characters misses its all-lowercase percent-encoded form in `_NEEDLES`, so `scrub_bytes` will not scrub it. Other escapes (`%21`, `%40`, etc.) are also omitted.
- `tools/keyhelper/keyhelper.py` (`harden`): `ctypes.CDLL(None).ptrace(31, 0, None, 0)` ignores the return value (`-1` on failure) and swallows exceptions; debugger blocking can fail silently.
- `baseline/sam3d/run_sam3d.py` (`Fal._req`): `K.request(...)` runs outside the `try:` block around `urlopen`, bypassing `_req`'s error handling on `KeyHelperError` (e.g. upstream 502/504). The diff is too truncated to judge the `except` blocks or retry loops in `run_sam3d.py` and `seg_mask.py`.
- `baseline/sam3d/run_sam3d.py` (`Fal._req`), `baseline/sam3d/seg_mask.py` (`post`): Both discard headers (`st, _, raw = K.request(...)`), ignoring `x-keyhelper-error` returned by `client.request` on a 429 session cap.
- `tools/keyhelper/client.py` (`available`): Checks `status().get("keyhelper") == 1`, not per-service availability. With `--only` or a failed key read, scripts treat the helper as available and fail with 503 `KeyHelperError` mid-run.
- `baseline/sam3d/run_sam3d.py`, `baseline/sam3d/seg_mask.py` (`helper`): `sys.path.append(d)` before `import client` can be shadowed by any installed `client` package.
- `tools/keyhelper/rehearse.py` (`main`): Copies `~/.claude/skills/openrouter/scripts/ask.py`, failing with `FileNotFoundError` without that untracked file.

3. **Claims not supported by the method**
- **"None can read a key" / "blocks debuggers from attaching"**: `rehearse.py` never tests `PT_DENY_ATTACH`, `harden()` ignores `ptrace` failure, and `remember()` misses multi-escape lowercase percent-encoding (masked because `Upstream.chat` only echoes uppercase quotes).
- **"47 of 47" rehearsal**: Never tests `HTTPSConnection` (`connect` is monkey-patched to HTTP), compressed-response rejection, dead-port fallback with `KICK3D_KEYHELPER` set, or wired-script behavior on 429/502/503/504 responses.

4. **What to change before merging**
1. Fix `keyhelper.py` (`remember`) to lowercase all `%XX` escapes together and add a lowercase-encoded echo test in `rehearse.py`.
2. Set `argtypes`/`restype` on `ptrace` in `keyhelper.py` (`harden`) and warn or exit on `-1`.
3. Route `KeyHelperError` through error handling in `run_sam3d.py` and `seg_mask.py`, check `x-keyhelper-error` on 429 so session caps stop retries, and test 429/502/503/504 in `rehearse.py`.
4. Check `services[service]["available"]` in `client.available(service)`.
5. Load `tools/keyhelper/client.py` via `importlib` (or `sys.path.insert(0, d)`).
6. Drop `rehearse.py`'s dependency on `~/.claude/skills/openrouter/scripts/ask.py` and test dead-port fallback.

cost: $0.3912
tokens: 24060 in, 21268 out
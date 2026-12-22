## 1. Verdict: **Request changes**

The rehearsal contains a destructive filesystem operation, and the helper’s error handling can misrepresent upstream results.

## 2. Bugs or wrong results

- **`tools/keyhelper/rehearse.py` — `main()`**: Unconditionally calls `shutil.rmtree(work, ignore_errors=True)` on the resolved `--work` directory. An existing directory containing unrelated research data will be recursively deleted without confirmation.
- **`tools/keyhelper/keyhelper.py` — `State.forward()`**: `answer.read(MAX_ANSWER + 1)` does not guarantee detection of a prematurely closed response with a declared `Content-Length`. A partial response can be forwarded with the upstream success status.
- **`tools/keyhelper/client.py` — `request()`**: The client timeout is the upstream timeout plus 30 seconds. The upstream timeout bounds individual network waits, whereas the client receives nothing until the helper buffers the entire answer. A valid, progressing upstream request can therefore outlive the client’s wait, potentially leaving a billed call without a result.
- **`tools/keyhelper/ask_openrouter.py` — `main()`**: Filename normalization is not unique. Models `a/b-c` and `a-b/c` both produce `a-b-c.md`. Both calls can be billed, but the second answer overwrites the first.
- **`tools/keyhelper/rehearse.py` — `main()`**: Requires an external `~/.claude/skills/openrouter/scripts/ask.py`. The documented rehearsal is not reproducible from the repository and its stated Python environment alone.

## 3. Claims not supported by the method

- **“47 of 47”** establishes behavior against the simulated upstream, not compatibility with actual provider authentication, responses, or redirects. The README acknowledges this distinction.
- **“None can read a key”** is an absolute confidentiality guarantee that the fake-key rehearsal cannot establish. Testing selected representations and responses is not proof of that guarantee.
- **“One line per forwarded call”** is not actually tested. The rehearsal checks that there are more than 15 log lines and examines their formatting, without reconciling them against forwarded requests.

## 4. What to change before merging

1. Remove recursive deletion of caller-specified directories. Require a fresh, dedicated rehearsal directory.
2. Reject incomplete upstream responses and align client and helper timeout semantics.
3. Make output filenames collision-resistant before submitting paid requests.
4. Make the rehearsal self-contained and reconcile logged calls against observed requests.
5. Narrow the README’s guarantees to properties actually demonstrated.

cost: $0.2265
tokens: 20410 in, 560 out
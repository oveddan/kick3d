# What was downloaded (2026-12-23)

One file, into `weights/` (not in git). Anonymous, no key.

| | |
|---|---|
| file | `vitpose+_huge.pth` (ViTPose++ huge, all six heads; the 133-point whole-body head is one of them) |
| URL | https://huggingface.co/nielsr/vitpose-original-checkpoints/resolve/ec454576043d077a25899936bbd76587c7ea77e8/vitpose%2B_huge.pth |
| size | 3,723,960,207 bytes |
| SHA-256 | `a714ae5f0b45f7a3f1a86624cf7382913454ee1d61a4ae5f06c40573d5b6a459` (equals the hash the hub lists) |
| licence | that page states none. It says it holds "the original checkpoints of https://github.com/ViTAE-Transformer/ViTPose", which is Apache-2.0 |

**Why this source.** The authors' own links (OneDrive, in their README) refused an anonymous download (HTTP 403). The repository
above belongs to Niels Rogge of the `transformers` team, and the `transformers` conversion script for ViTPose downloads from it.

**Checks.** Loaded with `torch.load(..., weights_only=True)`. Its backbone and 17-point head equal the official
`usyd-community/vitpose-plus-huge` port tensor for tensor (915 of 915). With the 133-point head: no missing and no unexpected keys.

Already on disk and reused: that port (`pipeline/vitpose/hf_cache`, revision `9f36d7aec1800d23e97f10c2e74393aee92aa53f`, for its config and
preprocessor). Read but not run: the ViTPose README and LICENSE and the conversion script, as text.

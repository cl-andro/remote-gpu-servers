# SenseNova-Decision-4B — Structured multimodal decision server (2×T4)

[← back to Remote GPU Servers](../README.md)

Serves **`sensenova/SenseNova-Decision-4B`** — a 4B multimodal **decision**
model from SenseNova — from the official single-file
**`sensenova/SenseNova-Decision-4B-GGUF`** (`model.gguf`, 9.11 GB) using the
upstream **`OpenSenseNova/SenseNova-Decision`** inference server pinned to
commit `6320962c3725325120cf174a84d2b77f2eb7ddbe`.

This is **not a chat model**: one forward pass answers a set of questions about
one state (text, image(s), or video) and returns structured JSON under
`answers`, keyed by question ID. Supported question types:

| Type | Answer |
| --- | --- |
| `choice` | option label + probability per criterion |
| `noul` | yes/no (`noul`) probability |
| `score` | ordinal level + probabilities + legend |
| `bbox` | normalized box + confidence |
| `temporal_grounding` | start/end segment in seconds |

## What fits where

The official single-file `model.gguf` (9.11 GB) contains the BF16 language
backbone, FP16 vision encoder, and decision heads, so it fits comfortably on a
single 16 GB T4 and leaves room for long inputs on the 2×T4 pair. Upstream's
3.4B B200 build is replaced here by the GGUF path: the setup cell builds
`sensenova-decision-infer` from source for **sm_75** with CMake/Ninja.

The newer split Q8/Q4 GGUFs (`Q8_0` + `mmproj`) run in two-file CLI form and
are not supported by the HTTP launcher at the pinned commit, so the single-file
`model.gguf` is used.

## Runtime

| Setting | Value |
| --- | --- |
| Model | `sensenova/SenseNova-Decision-4B-GGUF` → `model.gguf` (9.11 GB) |
| Context cap | **262,144 tokens** (`SENSENOVA_DECISION_MAX_CTX`) |
| Engine | `OpenSenseNova/SenseNova-Decision` @ `6320962` — `sensenova-decision-infer` + Python HTTP server |
| Build | CMake + Ninja, `Release`, `CMAKE_CUDA_ARCHITECTURES=75` |
| Media | Text, images (PNG/JPEG/WebP), video (MP4/MOV/WebM/MKV; ffmpeg installed) |

## HTTP API

The serve cell runs the upstream server on an internal port and puts the
authenticating proxy + `/stop` handler + public Cloudflare tunnels in front:

- `GET /health` → `{"status": "ok"}`
- `GET /v1/models` → `{"models": [{"name": "SenseNova-Decision"}]}`
- `GET /docs` → OpenAPI spec
- `POST /v1/decisions` (aliases: `/v1/systemone`, `/v1/decide`) → JSON request

Request shape:

```json
{
  "state": "The parcel is intact and the barcode is readable. The destination on the order is Hangzhou. The shipping label says Suzhou.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Repack a damaged parcel. For an intact parcel, send it for manual review if the cities on the label and order differ. Otherwise, sort it as usual. What should happen to this parcel?",
      "criteria": {
        "sort": "Sort as usual",
        "review": "Send for manual review",
        "repack": "Repack the parcel"
      }
    }
  }
}
```

Response:

```json
{
  "model": "SenseNova-Decision",
  "answers": {
    "route": {
      "type": "choice",
      "choice": "review",
      "probabilities": {"sort": 0.01, "review": 0.98, "repack": 0.01},
      "confidence": 0.98
    }
  },
  "usage": {"input_tokens": 72, "output_tokens": 1}
}
```

Requests with `assets` or `bbox` questions need the header
`SenseNova-Danger-Zone-Images: true`; JSON sent through the `decision` CLI sets
it automatically when the payload contains `assets`.

## Quick start

```bash
./ctr.sh push                                    # push notebook to Kaggle
../bin/cluster sensenova-decision-4b up          # wait for the tunnel URL
../bin/cluster sensenova-decision-4b test        # health + models + built-in routing example
../bin/cluster sensenova-decision-4b decision    # built-in example (expects route = "review")
../bin/cluster sensenova-decision-4b decision my_request.json
cat my_request.json | ../bin/cluster sensenova-decision-4b decision -
../bin/cluster sensenova-decision-4b stop
```

Manual interactive notebook workflow: start the notebook from Kaggle UI, keep
the keep-alive cell running, then:

```bash
./bin/cluster sensenova-decision-4b url https://<name>.trycloudflare.com
./bin/cluster sensenova-decision-4b decision
```

`./bin/cluster sensenova-decision-4b agent` is intentionally refused: this is
a structured decision server, not a chat LLM.

## Tuning

- `__CTX__` — per-request token cap (default 262,144). Lower it if you want to
  reject oversized inputs earlier and reduce KV allocation.
- `__DECISION_COMMIT__` — change to another upstream commit if you need a newer
  server or quant format; rebuild happens automatically in the setup cell.
- `__EXTRA_ARGS__` — hook for additional server behavior if upstream adds CLI
  flags (currently unused by the HTTP launcher).

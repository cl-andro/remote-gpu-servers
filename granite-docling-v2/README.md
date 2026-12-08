# Granite-Docling-V2 — document → DocLang server (vLLM nightly)

© 2026 CL-Andro / Mohammad Zaid — All Rights Reserved.

[← back to Remote GPU Servers](../README.md)

Serves **`ibm-granite/granite-docling-v2-2b`**, IBM's 2.68B vision-language
document model, on **one T4**. Feed it a page image (or a PDF page) and it
returns **DocLang** — an XML vocabulary carrying text, tables, formulas, code,
pictures and layout boxes — which the CLI can hand back as Markdown.

## Why vLLM nightly, not llama.cpp

`granite_docling` is newer than any released vLLM, so the model card pins the
**nightly wheel** plus a matching transformers:

```bash
pip install -U vllm --pre "transformers==5.23.0" \
  --extra-index-url https://wheels.vllm.ai/nightly
vllm serve ibm-granite/granite-docling-v2-2b \
  --model-impl transformers --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 1}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

The notebook does exactly that and falls back to a plain server (and then to
vLLM's native model impl) if the nightly rejects the flag.

## Kaggle 2 × T4 notes

| Item | Value |
| --- | --- |
| Weights | 2.68B BF16 ≈ **5.4 GB** → fits on **one** T4 |
| Tensor parallel | **1** (card 1 stays idle) |
| dtype | `float16` (Turing has no native bf16 arithmetic) |
| Context | 32 768 tokens |
| Batched tokens | 8 192 (the card's 16 384 needs more than a 16 GB card when combined with the KV pool) |
| Output cap | 16 384 tokens per page |
| MTP drafter | on (3 tokens), output-identical, auto-fallback |

## CLI

```bash
./ctr.sh push
../bin/cluster granite-docling-v2 up
../bin/cluster granite-docling-v2 docling page.png -o page.md
../bin/cluster granite-docling-v2 docling report.pdf --page 3 -o page3.md
../bin/cluster granite-docling-v2 docling table.png --prompt '<doclang> [<table>]'
../bin/cluster granite-docling-v2 docling page.png --raw      # raw DocLang XML
../bin/cluster granite-docling-v2 stop
```

`docling` renders PDF pages at 144 DPI with `pypdfium2` (installed by the
setup cell), posts an OpenAI-style image message with `<doclang>` as the text
prompt, and converts the reply to Markdown through
`docling_core.transforms.deserializer.doclang.DocLangDocDeserializer`. If the
converter is missing or the reply is not valid DocLang, the raw text is
printed instead.

## DocLang task tags

The model card's prompt is `<doclang>` optionally followed by a task list:

| Prompt | Effect |
| --- | --- |
| `<doclang>` | full page, default reading order |
| `<doclang> [<table>]` | tables only |
| `<doclang> [<formula>]` | formulas only |
| `<doclang> [<code>]` | code blocks only |
| `<doclang> [<layout>]` | layout boxes / reading order |

## Tuning

- `__DOCLING_MAX_TOKENS__` (16384) — raise for very dense pages.
- `__MAX_MODEL_LEN__` (32768) — the model's trained window.
- `__DOCLING_GPU__` (`0`) — pin the server to any single card.
- `__DOCLING_MTP__` (`1`) — set `0` if the nightly wheel errors on the
  speculative config.
- `__VLLM_EXTRA_ARGS__` — extra `vllm serve` flags.

# Coastline MLX

Run **`Qwen3.8-27B`** in **`5.94 GB` (`1.767 bpw`)** on Apple Silicon at **`41–48 tok/s`** (`6.44 GB` active Metal RAM) using MLX, custom Metal kernels, and lossless native Multi-Token Prediction (MTP) speculative decoding — built by **[inductive.ml](https://inductive.ml)**.

- **Weights:** [`inductiveML/Coastline-Qwen3.8-27B-1.77bit`](https://huggingface.co/inductiveML/Coastline-Qwen3.8-27B-1.77bit) (`5.941 GB` full-model checkpoint — all `26.90B` text parameters compressed, including embeddings and output head)
- **Zero PyTorch dependency:** Native Apple Silicon MLX + Metal runtime (`mlx`, `mlx-lm`, `fastapi`, `uvicorn`)
- **Drop-in OpenAI-compatible server:** Works directly with the OpenAI Python SDK, Open WebUI, Cursor, Cline, Jan, and `curl`

---

## Quickstart

### 1. One-Command Local OpenAI Server (Zero Install via `uvx`)

```bash
uvx coastline-mlx serve inductiveML/Coastline-Qwen3.8-27B-1.77bit
```

The first run automatically downloads `inductiveML/Coastline-Qwen3.8-27B-1.77bit` (`5.94 GB`) and the native `mlx-community/Qwen3.8-27B-MTP-4bit` drafter (`258 MB`) from Hugging Face, then starts an OpenAI-compatible HTTP/SSE server at `http://127.0.0.1:8080/v1`.

### 2. Clone & Run Locally

```bash
git clone https://github.com/inductiveML/coastline-mlx
cd coastline-mlx

# Interactive terminal chat (or pass --prompt "...")
uv run coastline chat inductiveML/Coastline-Qwen3.8-27B-1.77bit

# Run Apple Silicon throughput & Metal RAM benchmark
uv run coastline bench inductiveML/Coastline-Qwen3.8-27B-1.77bit
```

### 3. OpenAI Python SDK & `curl`

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

stream = client.chat.completions.create(
    model="inductiveML/Coastline-Qwen3.8-27B-1.77bit",
    messages=[{"role": "user", "content": "Write a concise Python LRU cache with O(1) get and put."}],
    temperature=0.0,
    max_tokens=256,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inductiveML/Coastline-Qwen3.8-27B-1.77bit",
    "messages": [{"role": "user", "content": "Explain unified memory bandwidth on Apple Silicon in 3 sentences."}],
    "max_tokens": 128,
    "temperature": 0.0
  }'
```

---

## Apple Silicon Performance (M4 Max, 48 GB Unified Memory)

Measured on cool GPU with `Coastline-Qwen3.8-27B-1.77bit` (`5.941 GB` on disk):

| Mode | Prompt Processing (`pp512`) | Decode `tg128` *(Code / Math / Prose)* | 3-Domain Mean (`tg128`) | Sustained `tg256` Mean | Active Metal RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native MTP-4bit (`Fixed K=5`, default)** | **`228–237 tok/s`** | **`39.8–41.4` / `46.9–48.1` / `35.8–36.5 tok/s`** | **`41.1–41.8 tok/s`** | **`36.9 tok/s`** *(40.5 Code)* | **`6.42–6.45 GB`** |
| **Native MTP-4bit (`Two-Stage 3..5`)** | `228–237 tok/s` | **`42.9`** / `44.8` / `33.0 tok/s` | `40.3 tok/s` | — | `6.43 GB` |
| **Standalone (`--no-mtp`)** | `228–237 tok/s` | `15.2` / `15.6` / `15.3 tok/s` | `15.4 tok/s` | `15.2 tok/s` | **`6.24 GB`** |

Speculative verification is **100% mathematically lossless** against the target model (exact full-vocabulary verification on both greedy and stochastic sampling, with exact O(1) hybrid Gated DeltaNet + KV cache rollback).

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `coastline serve <model> [--port 8080] [--no-mtp]` | Launch OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`) |
| `coastline chat <model> [--prompt "..."] [--temp 0.0]` | Single-shot streaming or interactive multi-turn terminal chat |
| `coastline bench <model> [--pp-len 512] [--tg-len 128]` | Run prompt processing, 3-domain decode throughput, and Metal memory benchmark |

Key tuning flags:
- `--no-mtp`: Disable speculative drafting for standalone `6.24 GB` active RAM decode.
- `--mtp-steps 5` (default): Draft tokens per verification cycle.
- `--mtp-shortlist 32768` (default, `0` = full vocab): Zero-RAM draft-only vocabulary shortlist (target verification always uses the full `248,320`-token head).
- `--mtp-dynamic {fixed,two_stage,per_step}`: Choose zero-sync fixed drafting (default) or confidence-gated dynamic drafting (`--mtp-dynamic two_stage --mtp-k-min 3 --mtp-k-max 5 --mtp-conf-thresh 0.45`).

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1 / M2 / M3 / M4 series), **`>= 16 GB` unified memory recommended** (active footprint `6.24–6.45 GB`, peak `~7.8–7.9 GB` during batched verification).
- **OS & Python:** macOS with Metal support, Python `>= 3.11`.

---

## License & Attribution

Released under the [Apache 2.0 License](LICENSE) — see [NOTICE](NOTICE) for upstream attributions (`Qwen/Qwen3.8-27B`, `mlx-community/Qwen3.8-27B-MTP-4bit`, and Apple MLX).

# Coastline MLX

Native Apple Silicon MLX + Metal inference runtime and OpenAI-compatible server for ultra-compressed **`Qwen4-35B-A3B`** (`22.06 GB`, **`59.4 tok/s`**) and **`Qwen3.8-27B`** (`5.94 GB`, **`41–48 tok/s`**) — built by **[inductive.ml](https://inductive.ml)**.

- **Supported Models (Auto-Detected from `config.json`):**
  - **`Qwen4-35B-A3B` (`22.06 GB` total / `10.54 GB` active GPU weights, `2.41 bpw`):** Runs at **`59.4 tok/s`** decode / **`753 tok/s`** prefill on M4 Max (`22.2 GB` unified RAM), **`40.0 tok/s`** in just **`10.59 GB` active Metal RAM** with direct NVMe SSD streaming (`--engram-mode ssd_stream`, zero OS page-cache bloat via `F_NOCACHE` — auto-selected on `16 GB` Macs), or `35.9 tok/s` via `--engram-mode cpu_mmap` (auto-selected on `24–32 GB` Macs).
  - **`Qwen3.8-27B` (`5.94 GB`, `1.767 bpw`):** [`inductiveML/Coastline-Qwen3.8-27B-1.77bit`](https://huggingface.co/inductiveML/Coastline-Qwen3.8-27B-1.77bit) — runs at **`41–48 tok/s`** with lossless native Multi-Token Prediction (MTP) speculative decoding in **`6.44 GB`** active Metal RAM.
- **Zero PyTorch dependency:** Pure Apple Silicon MLX + custom Metal kernels (`mlx`, `mlx-lm`, `fastapi`, `uvicorn`).
- **Drop-in OpenAI-compatible server:** Works directly with the OpenAI Python SDK, Open WebUI, Cursor, Cline, Jan, and `curl`.

---

## Quickstart

### 1. One-Command Local OpenAI Server (Zero Install via `uvx`)

```bash
# Serve Qwen4-35B-A3B (auto-selects metal_nocopy on >=36 GB Macs, cpu_mmap on 16–32 GB Macs)
uvx coastline-mlx serve inductiveML/Coastline-Qwen4-35B-A3B-2.41bit

# Or serve Qwen3.8-27B (5.94 GB) with native MTP-4bit speculative decoding
uvx coastline-mlx serve inductiveML/Coastline-Qwen3.8-27B-1.77bit
```

### 2. Terminal Chat, Single-Shot Generate, and Benchmark

```bash
# Interactive terminal chat (or pass --prompt "...")
uvx coastline-mlx chat inductiveML/Coastline-Qwen4-35B-A3B-2.41bit

# Single-shot non-interactive generation
uvx coastline-mlx generate inductiveML/Coastline-Qwen4-35B-A3B-2.41bit \
  --prompt "Write a concise Python LRU cache with O(1) get and put."

# Run Apple Silicon prompt processing, decode speed, and Metal RAM benchmark
uvx coastline-mlx bench inductiveML/Coastline-Qwen4-35B-A3B-2.41bit
```

### 3. Python API & OpenAI SDK

```python
import coastline_mlx

model, tokenizer = coastline_mlx.load("inductiveML/Coastline-Qwen4-35B-A3B-2.41bit")
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

stream = client.chat.completions.create(
    model="inductiveML/Coastline-Qwen4-35B-A3B-2.41bit",
    messages=[{"role": "user", "content": "Explain unified memory bandwidth on Apple Silicon in 3 sentences."}],
    temperature=0.0,
    max_tokens=256,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## Apple Silicon Performance (M4 Max, 40-Core GPU, 48 GB Unified Memory)

### `Qwen4-35B-A3B` (`22.06 GB` total incl. `11.52 GB` Layer-2 Engram)

| Mode | Prompt Processing (`pp512`) | Sustained Decode (`tg256`) | Active Metal RAM | Peak Metal RAM | Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`--engram-mode metal_nocopy`** *(auto on `≥ 36 GB`)* | **`753.0 tok/s`** | **`59.4 tok/s`** | `22.18 GB` | `23.80 GB` | `36–128 GB` Macs |
| **`--engram-mode cpu_mmap`** *(auto on `20–35 GB`)* | `680+ tok/s` | `35.9 tok/s` | **`10.72 GB`** | **`11.92 GB`** | `24–32 GB` Macs |
| **`--engram-mode ssd_stream`** *(auto on `≤ 18 GB`)* | **`416.3 tok/s`** | **`40.0 tok/s`** | **`10.59 GB`** | **`11.52 GB`** | **`16 GB` Macs** *(zero OS page-cache bloat)* |

### `Qwen3.8-27B` (`5.941 GB` full-model checkpoint)

| Mode | Prompt Processing (`pp512`) | Decode `tg128` *(Code / Math / Prose)* | 3-Domain Mean (`tg128`) | Sustained `tg256` Mean | Active Metal RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native MTP-4bit (`Fixed K=5`, default)** | **`228–237 tok/s`** | **`39.8–41.4` / `46.9–48.1` / `35.8–36.5 tok/s`** | **`41.1–41.8 tok/s`** | **`36.9 tok/s`** | **`6.42–6.45 GB`** |
| **Standalone (`--no-mtp`)** | `228–237 tok/s` | `15.2` / `15.6` / `15.3 tok/s` | `15.4 tok/s` | `15.2 tok/s` | **`6.24 GB`** |

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `coastline serve <model> [--port 8080] [--engram-mode auto]` | Launch OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`) |
| `coastline chat <model> [--prompt "..."] [--temp 0.0]` | Single-shot streaming or interactive multi-turn terminal chat |
| `coastline generate <model> --prompt "..." [--max-tokens 512]` | Non-interactive single completion |
| `coastline bench <model> [--pp-len 512] [--tg-len 128]` | Run prompt processing, 3-domain decode throughput, and Metal memory benchmark |

Key flags:
- `--engram-mode {auto,metal_nocopy,cpu_mmap,ssd_stream}`: Selects Layer-2 Engram backing for `Qwen4-35B-A3B` (`auto` chooses `metal_nocopy` on `≥ 36 GiB` Macs, `cpu_mmap` on `20–35 GiB` Macs, and `ssd_stream` with `F_NOCACHE` direct NVMe streaming on `≤ 18 GiB` Macs).
- `--no-mtp`: Disable speculative drafting for `Qwen3.8-27B` standalone `6.24 GB` active RAM decode.
- `--enable-thinking` / `--no-thinking`: Toggle thinking mode on chat templates that support it.

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1 / M2 / M3 / M4 series), **`>= 16 GB` unified memory** (`Qwen3.8-27B` uses `6.4 GB`; `Qwen4-35B-A3B` uses `10.7 GB` active Metal RAM in `cpu_mmap` mode or `22.2 GB` in `metal_nocopy` mode).
- **OS & Python:** macOS with Metal support, Python `>= 3.11`.

---

## License & Attribution

Released under the [Apache 2.0 License](LICENSE) — see [NOTICE](NOTICE) for upstream attributions.

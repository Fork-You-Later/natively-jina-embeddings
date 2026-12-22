# Natively — Jina Local Embeddings

A local ONNX embeddings plugin for the Natively app, delivered through the extension host's `embedding` capability. It runs Jina v3 embeddings fully on-device — no network calls needed after the model files are downloaded.

## What it is

- **Type:** `embedding`
- **Id:** `jina-embeddings`
- **Version:** 0.1.0
- **Requires Natively:** `>=3.3.1`
- **Permissions:** `filesystem.models`
- **Entrypoint:** `dist/index.js`

## Install

Settings → Plugins → **Install from folder**, select this plugin folder. Natively reads `extension.json`, registers the plugin, and downloads the model artifact listed below on first use.

## Configuration

From the plugin manifest (`extension.json`), the config block defines:

| Key | Default | Meaning |
| --- | --- | --- |
| `dimensions` | `1024` | Embedding vector dimensionality |
| `pooling` | `"mean"` | Pooling strategy for token embeddings |
| `normalize` | `true` | L2-normalize output vectors |
| `dtype` | `"q8"` | Quantization dtype used at runtime |

## Model & license

Downloads one model artifact from Hugging Face:

- **Key:** `jina-embeddings-v3-onnx`
- **Repo:** `jinaai/jina-embeddings-v3` → `onnx/model_quantized.onnx`
- **Approx size:** 540 MB
- **License:** `CC-BY-NC-4.0` — [LICENSE](https://huggingface.co/jinaai/jina-embeddings-v3/resolve/main/LICENSE)
- **Redistributable:** yes
- **Commercial use:** restricted (non-commercial only)
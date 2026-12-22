// natively-jina-embeddings — local Jina embeddings plugin (PR-4).
//
// Runs inside the extension host utilityProcess, so it implements the
// `Embedding` capability (electron/services/extensions/types.ts):
//   init(ctx) -> embed(texts, {signal}) -> number[][] -> dispose()
//
// Model loading mirrors electron/rag/providers/localEmbeddingWorker.ts:
// @huggingface/transformers with `env.allowRemoteModels = false`, weights read
// from ctx.modelDir. Nothing is bundled into Core and nothing downloads until
// the user installs the model.
//
// This file is plain ESM: the host loads it with dynamic import(), which also
// accepts a module with a CJS default export. It must not require() Electron
// main-process APIs — it runs in the child process.

import fs from 'node:fs';
import path from 'node:path';

const DIMENSIONS_FALLBACK = 1024;

function readConfig(ctx) {
  const c = (ctx && ctx.config) || {};
  return {
    dimensions: Number.isFinite(Number(c.dimensions)) ? Number(c.dimensions) : DIMENSIONS_FALLBACK,
    pooling: typeof c.pooling === 'string' ? c.pooling : 'mean',
    normalize: c.normalize !== false,
    dtype: typeof c.dtype === 'string' ? c.dtype : 'q8',
  };
}

/** Locate the installed weights inside the extension's own model directory. */
function resolveModelPath(modelDir) {
  if (!modelDir || !fs.existsSync(modelDir)) return null;
  // A directory holding a config.json IS the model root (transformers.js convention).
  if (fs.existsSync(path.join(modelDir, 'config.json'))) return modelDir;
  // Otherwise take the first subdirectory that looks like one.
  let entries;
  try {
    entries = fs.readdirSync(modelDir);
  } catch {
    return null;
  }
  for (const entry of entries) {
    const full = path.join(modelDir, entry);
    try {
      if (fs.statSync(full).isDirectory() && fs.existsSync(path.join(full, 'config.json'))) return full;
    } catch { /* unreadable entry — skip */ }
  }
  return null;
}

export default class JinaEmbeddings {
  constructor() {
    this.id = 'jina-embeddings';
    this.name = 'Jina Local Embeddings';
    this.ctx = null;
    this.config = readConfig(null);
    this.pipe = null;
    this.loadPromise = null;
  }

  async init(ctx) {
    this.ctx = ctx;
    this.config = readConfig(ctx);
    ctx?.logger?.info('jina-embeddings initialised', { modelDir: ctx.modelDir });
  }

  async ensureLoaded() {
    if (this.pipe) return this.pipe;
    if (this.loadPromise) return this.loadPromise;

    this.loadPromise = (async () => {
      const modelPath = resolveModelPath(this.ctx?.modelDir);
      if (!modelPath) {
        throw new Error('[jina-embeddings] no model weights found in the extension model directory');
      }

      const { pipeline, env } = await import('@huggingface/transformers');
      env.allowRemoteModels = false;
      env.localModelPath = modelPath;

      this.pipe = await pipeline('feature-extraction', modelPath, {
        local_files_only: true,
        dtype: this.config.dtype,
      });
      this.ctx?.logger?.info('jina-embeddings model loaded', { modelPath });
      return this.pipe;
    })();

    try {
      return await this.loadPromise;
    } catch (error) {
      this.loadPromise = null;
      throw error;
    }
  }

  async embed(texts, opts = {}) {
    if (!this.ctx) throw new Error('[jina-embeddings] embed() called before init()');
    if (opts.signal?.aborted) throw new Error('[jina-embeddings] embed aborted before it started');
    if (!Array.isArray(texts) || texts.length === 0) return [];

    const pipe = await this.ensureLoaded();
    const output = await pipe(texts, { pooling: this.config.pooling, normalize: this.config.normalize });

    // transformers.js returns Tensor-ish rows; `.data` is the flat buffer.
    const vectors = [];
    for (let i = 0; i < texts.length; i++) {
      const row = output[i];
      vectors.push(Array.from(row?.data ?? row ?? []));
    }

    const width = vectors[0]?.length ?? 0;
    if (width && this.config.dimensions && width !== this.config.dimensions) {
      this.ctx?.logger?.warn(
        `[jina-embeddings] model returned ${width}d, manifest declares ${this.config.dimensions}`,
      );
    }
    return vectors;
  }

  async dispose() {
    if (this.pipe) {
      try { await this.pipe.dispose?.(); } catch { /* best effort */ }
      this.pipe = null;
    }
    this.loadPromise = null;
  }
}
//! llama.cpp backend (Phase C, K-quant boundary lifted by dequant-patch-requant).
//!
//! Design decision (C2, revised): modes are f32 sparse deltas, but llama.cpp runs
//! quantized weights. This backend patches GGUF **file bytes** in a temp copy,
//! then loads the copy. F32 tensors patch exactly in place; F16 via half
//! roundtrip; quantized tensors (incl. all K-quants) go through
//! dequantize → patch in f32 → requantize. Requantization is lossy by nature —
//! the verify norm-drift gate is the guard (measure, don't assume).
//! Sparse patches apply directly; direction/LoRA patches materialize against
//! the dequantized tensor first (M3), then follow the same path.
//!
//! The base file is opened read-only; every write lands in `%TEMP%`.
//! The temp copy is deleted on `Drop`. Introspection (`activations()`)
//! stays on the candle path: llama.cpp exposes no per-layer hook, so this
//! backend reports an empty map honestly instead of faking it.

use anyhow::{Context, Result};
use candle_core::quantized::gguf_file::Content;
use candle_core::quantized::GgmlDType;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Path, PathBuf};
use weightsmithy_core::{ModeFile, TensorPatch};

// ---------------------------------------------------------------------------
// Byte-level patching
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PatchedTensor {
    pub tensor: String,
    pub dtype: String,
    pub touched: usize,
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Apply sparse **or dense-generator** patches to a GGUF file's bytes, writing
/// a full patched copy. Sparse deltas apply directly (F32 exact, F16 half
/// roundtrip). Direction/LoRA patches materialize against the dequantized
/// tensor first. Quantized tensors go through dequantize → patch → requantize;
/// the resulting drift is real and must be checked with the verify gate.
pub fn patch_gguf_bytes(
    model: &Path,
    patches: &[TensorPatch],
    out: &Path,
) -> Result<Vec<PatchedTensor>> {
    let bytes = std::fs::read(model).with_context(|| format!("reading {}", model.display()))?;
    let mut cursor = std::io::Cursor::new(&bytes);
    let content = Content::read(&mut cursor)
        .with_context(|| format!("parsing GGUF {}", model.display()))?;
    let mut patched = bytes;
    let mut report = Vec::new();
    for p in patches {
        let info = content.tensor_infos.get(&p.tensor).with_context(|| {
            format!("tensor '{}' not in {}", p.tensor, model.display())
        })?;
        let numel = info.shape.elem_count();
        p.validate(numel)?;
        let base = content.tensor_data_offset as usize + info.offset as usize;
        // Materialize dense generators to sparse form first (dequantized base).
        // Works for any dtype candle can dequantize; requant happens below.
        let owned: TensorPatch;
        let p = match p.kind {
            weightsmithy_core::PatchKind::Sparse => p,
            weightsmithy_core::PatchKind::Direction | weightsmithy_core::PatchKind::Lora => {
                let base_f32 = dequant_tensor(&content, &patched, &p.tensor)?;
                let dense =
                    weightsmithy_core::materialize_deltas(&base_f32, p, "<llama-materialize>")?;
                let mut indices = Vec::new();
                let mut deltas = Vec::new();
                for (i, &d) in dense.iter().enumerate() {
                    if d != 0.0 {
                        indices.push(i as u64);
                        deltas.push(d);
                    }
                }
                owned = TensorPatch::sparse(&p.tensor, indices, deltas, Vec::new());
                &owned
            }
        };
        match info.ggml_dtype {
            GgmlDType::F32 => {
                for (&idx, &delta) in p.indices.iter().zip(p.deltas.iter()) {
                    let off = base + idx as usize * 4;
                    let cur = f32::from_le_bytes(patched[off..off + 4].try_into().unwrap());
                    patched[off..off + 4].copy_from_slice(&(cur + delta).to_le_bytes());
                }
                for &idx in &p.zeroed {
                    let off = base + idx as usize * 4;
                    patched[off..off + 4].copy_from_slice(&0.0f32.to_le_bytes());
                }
            }
            GgmlDType::F16 => {
                for (&idx, &delta) in p.indices.iter().zip(p.deltas.iter()) {
                    let off = base + idx as usize * 2;
                    let cur = half::f16::from_le_bytes([patched[off], patched[off + 1]]).to_f32();
                    let v = half::f16::from_f32(cur + delta);
                    patched[off..off + 2].copy_from_slice(&v.to_le_bytes());
                }
                for &idx in &p.zeroed {
                    let off = base + idx as usize * 2;
                    patched[off..off + 2].copy_from_slice(&half::f16::ZERO.to_le_bytes());
                }
            }
            other => {
                // Dequantize -> patch in f32 -> requantize in place. Lossy by
                // nature (requant rounds); the verify norm-drift gate is the
                // guard — measure, don't assume. Reads `patched` (not the
                // pristine bytes) so stacked patches on one tensor compose.
                let base_f32 = dequant_tensor(&content, &patched, &p.tensor)?;
                let mut new_f32 = base_f32;
                for (&idx, &d) in p.indices.iter().zip(p.deltas.iter()) {
                    new_f32[idx as usize] += d;
                }
                for &idx in &p.zeroed {
                    new_f32[idx as usize] = 0.0;
                }
                let req = requantize(&new_f32, other, &p.tensor)?;
                let block = info.ggml_dtype.block_size();
                let expect = numel / block * info.ggml_dtype.type_size();
                anyhow::ensure!(
                    req.len() == expect,
                    "tensor '{}': requantized size {} != on-disk size {expect} (dtype {other:?})",
                    p.tensor,
                    req.len()
                );
                patched[base..base + expect].copy_from_slice(&req);
            }
        }
        report.push(PatchedTensor {
            tensor: p.tensor.clone(),
            dtype: format!("{:?}", info.ggml_dtype),
            touched: p.indices.len() + p.zeroed.len(),
        });
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out, &patched).with_context(|| format!("writing {}", out.display()))?;
    Ok(report)
}

/// Requantize flat f32 weights back to a GGUF dtype's raw bytes.
fn requantize(weights: &[f32], dtype: GgmlDType, tensor: &str) -> Result<Vec<u8>> {
    use candle_core::quantized::QTensor;
    use candle_core::{Device, Tensor};
    let t = Tensor::from_vec(weights.to_vec(), weights.len(), &Device::Cpu)
        .with_context(|| format!("tensor '{tensor}': building requant input"))?;
    let q = QTensor::quantize(&t, dtype)
        .with_context(|| format!("tensor '{tensor}': requantizing to {dtype:?}"))?;
    Ok(q.data().context("reading requantized bytes")?.into_owned())
}

/// Dequantize one GGUF tensor from raw file bytes to f32 (F32/F16 only).
fn dequant_tensor(content: &Content, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    use candle_core::Device;
    let mut cursor = std::io::Cursor::new(bytes);
    let qt = content
        .tensor(&mut cursor, name, &Device::Cpu)
        .with_context(|| format!("reading tensor '{name}'"))?;
    let t = qt
        .dequantize(&Device::Cpu)
        .context("dequantizing tensor")?
        .to_dtype(candle_core::DType::F32)
        .context("casting to f32")?;
    t.flatten_all()
        .context("flattening tensor")?
        .to_vec1::<f32>()
        .context("reading f32 data")
}

// ---------------------------------------------------------------------------
// Wrapped engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LlamaGenOutput {
    pub text: String,
    pub tokens: Vec<i32>,
    pub base_id: String,
    pub modes_applied: Vec<String>,
    pub backend: String,
}

pub struct LlamaEngine {
    base_id: String,
    source: String,
    modes: Vec<ModeFile>,
    /// Temp patched copy; `None` means the pristine base is loaded directly.
    tmp: Option<PathBuf>,
    backend: llama_cpp_2::llama_backend::LlamaBackend,
    model: llama_cpp_2::model::LlamaModel,
    n_ctx: u32,
    seed: u64,
}

impl Drop for LlamaEngine {
    fn drop(&mut self) {
        // Best-effort temp cleanup; a stale copy is harmless (content-addressed name).
        if let Some(tmp) = &self.tmp {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

impl weightsmithy_engine::InferenceEngine for LlamaEngine {
    fn base_id(&self) -> String {
        self.base_id()
    }
    fn modes_applied(&self) -> Vec<String> {
        self.modes_applied()
    }
    /// Greedy generation through the trait (deterministic path).
    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<weightsmithy_engine::GenerationOutput> {
        let out = LlamaEngine::generate(self, prompt, max_tokens, 0.0)?;
        let vocab = self.model.vocab();
        let tokens = out
            .tokens
            .iter()
            .map(|&id| {
                let t = llama_cpp_2::token::LlamaToken(id);
                String::from_utf8_lossy(&vocab.token_to_piece(t, false, None)).into_owned()
            })
            .collect();
        Ok(weightsmithy_engine::GenerationOutput {
            text: out.text,
            tokens,
            base_id: out.base_id,
            modes_applied: out.modes_applied,
            seed: self.seed,
            activations: std::collections::HashMap::new(),
        })
    }
    /// No per-layer hooks behind the llama.cpp API: reported honestly empty.
    /// Use the candle path (`trace`) for introspection.
    fn activations(&self) -> std::collections::HashMap<String, Vec<f32>> {
        std::collections::HashMap::new()
    }
    fn switch_modes(&mut self, modes: &[ModeFile]) -> Result<Vec<String>> {
        self.reload(modes)
    }
}

impl LlamaEngine {
    /// Load a GGUF model, applying modes to a temp byte-copy before first inference.
    /// Sparse, direction, and LoRA patches apply (dense ones materialize first;
    /// quantized tensors go through dequant→patch→requant). Steer-add patches
    /// are refused here — they need activation hooks, i.e. the candle backend.
    pub fn load(gguf: &Path, modes: &[ModeFile], seed: u64, n_ctx: u32) -> Result<Self> {
        use llama_cpp_2::llama_backend::LlamaBackend;
        use llama_cpp_2::model::LlamaModel;
        use llama_cpp_2::model::params::LlamaModelParams;
        let (base_id, source, tmp) = materialize(gguf, modes)?;
        let mut backend =
            LlamaBackend::init().map_err(|e| anyhow::anyhow!("llama backend init: {e:?}"))?;
        backend.void_logs();
        let model_params = LlamaModelParams::default().with_n_gpu_layers(0);
        let load_path = tmp.as_deref().unwrap_or(gguf);
        let model = LlamaModel::load_from_file(&backend, load_path, &model_params)
            .map_err(|e| anyhow::anyhow!("llama model load {}: {e:?}", load_path.display()))?;
        Ok(Self {
            base_id,
            source,
            modes: modes.to_vec(),
            tmp,
            backend,
            model,
            n_ctx,
            seed,
        })
    }

    pub fn base_id(&self) -> String {
        self.base_id.clone()
    }

    pub fn modes_applied(&self) -> Vec<String> {
        self.modes.iter().map(|m| m.name.clone()).collect()
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Switch modes: re-materialize the temp copy and reload the model in
    /// place. Slower than the candle path (full reload); the old temp copy
    /// is removed only after the new model loads.
    pub fn reload(&mut self, modes: &[ModeFile]) -> Result<Vec<String>> {
        use llama_cpp_2::model::LlamaModel;
        use llama_cpp_2::model::params::LlamaModelParams;
        let source = PathBuf::from(&self.source);
        let (base_id, _, tmp) = materialize(&source, modes)?;
        if tmp != self.tmp {
            let load_path = tmp.clone().unwrap_or_else(|| source.clone());
            let model_params = LlamaModelParams::default().with_n_gpu_layers(0);
            let model = LlamaModel::load_from_file(&self.backend, &load_path, &model_params)
                .map_err(|e| anyhow::anyhow!("llama model reload {}: {e:?}", load_path.display()))?;
            let old_tmp = std::mem::replace(&mut self.tmp, tmp);
            self.model = model;
            if let Some(old) = old_tmp {
                let _ = std::fs::remove_file(&old);
            }
        }
        self.base_id = base_id;
        self.modes = modes.to_vec();
        // Conflict log: same last-wins semantics as the in-memory path.
        let mut seen = std::collections::HashSet::new();
        let mut log = Vec::new();
        for m in modes {
            for p in &m.patches {
                for idx in p.indices.iter().chain(p.zeroed.iter()) {
                    if !seen.insert((p.tensor.clone(), *idx)) {
                        log.push(format!(
                            "{}: index {idx} overwritten by later mode '{}'",
                            p.tensor, m.name
                        ));
                    }
                }
            }
        }
        Ok(log)
    }

    /// Greedy (temp <= 0) or temperature generation. Fresh context per call;
    /// the patched weights live in the temp file, so no reload is needed.
    pub fn generate(&self, prompt: &str, max_tokens: usize, temperature: f32) -> Result<LlamaGenOutput> {
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::sampling::LlamaSampler;
        let n_ctx = std::num::NonZeroU32::new(self.n_ctx.max(512)).unwrap();
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_n_batch(512);
        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| anyhow::anyhow!("llama context: {e:?}"))?;
        let vocab = self.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), true, false);
        if tokens.is_empty() {
            anyhow::bail!("tokenizer produced no tokens for prompt");
        }
        let mut batch = LlamaBatch::new(tokens.len().max(8) + max_tokens, 1);
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            batch
                .add(tok, i as i32, &[0], is_last)
                .map_err(|e| anyhow::anyhow!("batch add: {e:?}"))?;
        }
        ctx.decode(&mut batch).map_err(|e| anyhow::anyhow!("decode: {e:?}"))?;
        let mut sampler = if temperature <= 0.0 {
            LlamaSampler::greedy()
        } else {
            LlamaSampler::chain_simple([
                LlamaSampler::temp(temperature),
                LlamaSampler::dist(self.seed as u32),
            ])
        };
        let mut out = tokens.clone();
        let mut pieces: Vec<u8> = Vec::new();
        for _ in 0..max_tokens {
            if out.len() as u32 >= self.n_ctx.saturating_sub(8) {
                break;
            }
            let tok = sampler.sample(&ctx, -1);
            if vocab.is_eog(tok) {
                break;
            }
            out.push(tok);
            pieces.extend_from_slice(&vocab.token_to_piece(tok, false, None));
            batch.clear();
            batch
                .add(tok, (out.len() - 1) as i32, &[0], true)
                .map_err(|e| anyhow::anyhow!("batch add: {e:?}"))?;
            ctx.decode(&mut batch).map_err(|e| anyhow::anyhow!("decode: {e:?}"))?;
        }
        Ok(LlamaGenOutput {
            text: String::from_utf8_lossy(&pieces).into_owned(),
            tokens: out.into_iter().map(|t| t.0).collect(),
            base_id: self.base_id.clone(),
            modes_applied: self.modes_applied(),
            backend: "llama-cpp-2".to_string(),
        })
    }
}

/// Verify modes against the base, then materialize the patched temp copy.
/// Returns (base_id, source label, temp path or None). Content-addressed:
/// identical base+modes reuse the existing copy. No patches means no copy —
/// the pristine base loads directly.
fn materialize(gguf: &Path, modes: &[ModeFile]) -> Result<(String, String, Option<PathBuf>)> {
    let base_id = format!("sha256:{}", sha256_file(gguf)?);
    for m in modes {
        weightsmithy_modes::verify_base(m, &base_id)?;
        m.validate_format()?;
    }
    if modes.iter().flat_map(|m| &m.patches).any(|p| p.is_steer()) {
        anyhow::bail!(
            "llama backend cannot apply runtime steering (no activation hooks in llama.cpp); \
             use the candle backend (`--backend candle`) for steer-add modes"
        );
    }
    if modes.iter().all(|m| m.patches.is_empty()) {
        return Ok((base_id, gguf.display().to_string(), None));
    }
    let mut tag = base_id.clone();
    for m in modes {
        tag.push('|');
        tag.push_str(&m.name);
        tag.push(':');
        tag.push_str(&serde_json::to_string(&m.patches).unwrap_or_default());
    }
    let tmp =
        std::env::temp_dir().join(format!("weightsmithy-llama-{}.gguf", fnv_hex(&tag)));
    if !tmp.exists() {
        let patches: Vec<TensorPatch> = modes.iter().flat_map(|m| m.patches.clone()).collect();
        patch_gguf_bytes(gguf, &patches, &tmp)?;
    }
    Ok((base_id, gguf.display().to_string(), Some(tmp)))
}

fn fnv_hex(s: &str) -> String {
    // FNV-1a 64-bit (no extra dep for a cache file name).
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    fn tiny_f32_gguf(path: &Path) {
        use candle_core::quantized::gguf_file::{self, Value};
        let dev = Device::Cpu;
        let w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &dev).unwrap();
        let qw = QTensor::quantize(&w, GgmlDType::F32).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        let arch = Value::String("ws-test".to_string());
        gguf_file::write(&mut f, &[("general.architecture", &arch)], &[("w", &qw)]).unwrap();
    }

    #[test]
    fn byte_patch_adds_deltas() {
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("tiny.gguf");
        tiny_f32_gguf(&src);
        let out = dir.join("patched.gguf");
        let rep = patch_gguf_bytes(
            &src,
            &[TensorPatch::sparse("w", vec![1], vec![10.0], vec![3])],
            &out,
        )
        .unwrap();
        assert_eq!(rep[0].touched, 2);
        // Read back through the real loader: [1, 12, 3, 0].
        let w = weightsmithy_loader_gguf_stub(&out);
        assert_eq!(w, vec![1.0, 12.0, 3.0, 0.0]);
    }

    fn write_q8(path: &Path) {
        use candle_core::quantized::gguf_file::{self, Value};
        let dev = Device::Cpu;
        let q = Tensor::from_vec((0..32).map(|i| i as f32).collect::<Vec<_>>(), 32, &dev).unwrap();
        let qq = QTensor::quantize(&q, GgmlDType::Q8_0).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        let arch = Value::String("ws-test".to_string());
        gguf_file::write(&mut f, &[("general.architecture", &arch)], &[("q", &qq)]).unwrap();
    }

    #[test]
    fn quantized_sparse_patches_requantize() {
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("q8b.gguf");
        write_q8(&src);
        let out = dir.join("q8b-patched.gguf");
        // idx 0 (+1.0) on values [0..32): Q8_0 block scale ~0.24, so the
        // roundtrip error must stay well under half a step.
        let rep = patch_gguf_bytes(
            &src,
            &[TensorPatch::sparse("q", vec![0], vec![1.0], vec![])],
            &out,
        )
        .unwrap();
        assert_eq!(rep[0].touched, 1);
        let got = read_named(&out, "q");
        assert!((got[0] - 1.0).abs() < 0.3, "got[0]={}", got[0]);
        for (i, v) in got.iter().enumerate().skip(1) {
            assert!((v - i as f32).abs() < 0.3, "idx {i}: got {v}");
        }
    }

    #[test]
    fn direction_materializes_on_q8() {
        use weightsmithy_core::TensorPatch;
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("q8c.gguf");
        write_q8(&src);
        let out = dir.join("q8c-dir.gguf");
        // r = uniform unit vector on values [0..32): r^T W = mean = 15.5,
        // so delta[i] = -15.5/32 for all i.
        let n = (32.0f32).sqrt();
        let r: Vec<f32> = vec![1.0 / n; 32];
        let rep = patch_gguf_bytes(&src, &[TensorPatch::direction("q", r, 1.0, None)], &out)
            .unwrap();
        assert!(rep[0].touched > 0);
        let got = read_named(&out, "q");
        assert!((got[0] - (-15.5)).abs() < 0.6, "got[0]={}", got[0]);
    }

    /// Read a named GGUF tensor back as f32 without depending on the loader crate
    /// (keeps this crate's dep graph one-directional).
    fn read_named(path: &Path, name: &str) -> Vec<f32> {
        use candle_core::quantized::gguf_file::Content;
        let mut f = std::fs::File::open(path).unwrap();
        let content = Content::read(&mut std::io::BufReader::new(&mut f)).unwrap();
        let mut f2 = std::fs::File::open(path).unwrap();
        let qt = content
            .tensor(&mut std::io::BufReader::new(&mut f2), name, &Device::Cpu)
            .unwrap();
        qt.dequantize(&Device::Cpu)
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    fn weightsmithy_loader_gguf_stub(path: &Path) -> Vec<f32> {
        read_named(path, "w")
    }

    #[test]
    fn direction_materializes_on_f32() {
        use weightsmithy_core::TensorPatch;
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("tiny-dir-src.gguf");
        tiny_f32_gguf(&src);
        let out = dir.join("tiny-dir.gguf");
        // W = [[1,2],[3,4]] row-major, r = [1,0] -> r^T W = [1,2],
        // delta row0 = [-1,-2], row1 = 0 -> [0,0,3,4].
        let rep = patch_gguf_bytes(
            &src,
            &[TensorPatch::direction("w", vec![1.0, 0.0], 1.0, None)],
            &out,
        )
        .unwrap();
        assert_eq!(rep[0].touched, 2);
        assert_eq!(weightsmithy_loader_gguf_stub(&out), vec![0.0, 0.0, 3.0, 4.0]);
    }

    #[test]
    fn lora_materializes_on_f32() {
        use weightsmithy_core::TensorPatch;
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("tiny-lora-src.gguf");
        tiny_f32_gguf(&src);
        let out = dir.join("tiny-lora.gguf");
        // W = [[1,2],[3,4]], B=[[1],[0]], A=[[2,3]], alpha 2
        // -> delta = 2*B@A = [[4,6],[0,0]] -> [5,8,3,4].
        let rep = patch_gguf_bytes(
            &src,
            &[TensorPatch::lora("w", 1, 2.0, vec![2.0, 3.0], vec![1.0, 0.0])],
            &out,
        )
        .unwrap();
        assert_eq!(rep[0].touched, 2);
        assert_eq!(weightsmithy_loader_gguf_stub(&out), vec![5.0, 8.0, 3.0, 4.0]);
    }

}

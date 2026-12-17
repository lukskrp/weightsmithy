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
        // Per-expert names address slices of a stacked base tensor.
        let (lookup, expert) = weightsmithy_core::split_expert_suffix(&p.tensor);
        let info = content.tensor_infos.get(&lookup).with_context(|| {
            format!("tensor '{}' not in {}", p.tensor, model.display())
        })?;
        let numel = info.shape.elem_count();
        p.validate(numel)?;
        if let Some(e) = expert {
            // E-bound needs the payload folds; validate() already ensured a
            // sane payload, so this only fails on ragged internals.
            let folds = p.lora.as_ref().and_then(|l| weightsmithy_core::lora_folds(numel, l));
            match folds {
                Some(f) if e < f => {}
                _ => anyhow::bail!(
                    "tensor '{}': expert index {e} out of range",
                    p.tensor
                ),
            }
        }
        let base = content.tensor_data_offset as usize + info.offset as usize;
        // Materialize dense generators to sparse form first (dequantized base).
        // Works for any dtype candle can dequantize; requant happens below.
        let owned: TensorPatch;
        let p = match p.kind {
            weightsmithy_core::PatchKind::Sparse => p,
            weightsmithy_core::PatchKind::Direction | weightsmithy_core::PatchKind::Lora => {
                let base_f32 = dequant_tensor(&content, &patched, &lookup)?;
                let dims = info.shape.dims();
                let stacked = matches!(p.kind, weightsmithy_core::PatchKind::Lora)
                    && p.lora.as_ref().and_then(|l| weightsmithy_core::lora_folds(base_f32.len(), l)).map_or(false, |n| n > 1);
                let dense = if stacked {
                    weightsmithy_core::materialize_deltas_stacked(&base_f32, dims, p, "<llama-materialize>")?
                } else {
                    weightsmithy_core::materialize_deltas(&base_f32, p, "<llama-materialize>")?
                };
                let mut indices = Vec::new();
                let mut deltas = Vec::new();
                for (i, &d) in dense.iter().enumerate() {
                    if d != 0.0 {
                        indices.push(i as u64);
                        deltas.push(d);
                    }
                }
                owned = TensorPatch::sparse(&lookup, indices, deltas, Vec::new());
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

/// Dequantize one GGUF tensor from raw file bytes to f32 (any dtype candle
/// can read). Used for K-quant patching and adapter-free inspection.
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

/// Map a base tensor name to the GGUF name llama.cpp expects in adapter files.
/// Centralized in `weightsmithy_modes` (single source of truth; the import
/// path uses the inverse there). Re-exported here for existing callers.
pub use weightsmithy_modes::gguf_adapter_name;

/// Read `general.architecture` from a GGUF file (needed for adapter metadata).
pub fn gguf_arch(model: &Path) -> Result<String> {
    use candle_core::quantized::gguf_file::Value;
    let bytes = std::fs::read(model).with_context(|| format!("reading {}", model.display()))?;
    let mut cursor = std::io::Cursor::new(&bytes);
    let content = Content::read(&mut cursor)
        .with_context(|| format!("parsing GGUF {}", model.display()))?;
    match content.metadata.get("general.architecture") {
        Some(Value::String(s)) => Ok(s.clone()),
        other => anyhow::bail!(
            "base GGUF has no string general.architecture (got {other:?}); can't build a matching adapter"
        ),
    }
}

/// Display dims for stacked MoE tensors (`*_exps.weight`) in a GGUF base:
/// name -> display dims (candle order, e.g. `[1024, 2048, 64]`).
/// Targets may use HF naming or carry an F1 `.E{n}` suffix; both are
/// normalized to the stacked GGUF name before lookup. Only stacked tensors
/// are returned; anything else is ignored.
pub fn stacked_exps_dims(
    base: &Path,
    targets: &[&str],
) -> Result<std::collections::HashMap<String, Vec<usize>>> {
    let bytes = std::fs::read(base).with_context(|| format!("reading {}", base.display()))?;
    let mut cursor = std::io::Cursor::new(&bytes);
    let content = Content::read(&mut cursor)
        .with_context(|| format!("parsing GGUF {}", base.display()))?;
    let mut out = std::collections::HashMap::new();
    for t in targets {
        let g = gguf_adapter_name(t);
        let (stack, _) = weightsmithy_core::split_expert_suffix(&g);
        if !stack.ends_with("_exps.weight") {
            continue;
        }
        let info = content.tensor_infos.get(&stack).with_context(|| {
            format!("stacked tensor '{stack}' not in {}", base.display())
        })?;
        out.insert(stack, info.shape.dims().to_vec());
    }
    Ok(out)
}

/// Routing decision for a mode set on the llama backend.
/// - Pristine: no patches at all — load the base directly.
/// - Adapter: every patch is LoRA — load the base pristine and apply a
///   runtime LoRA adapter instead (no GB rewrite, no model reload on switch).
/// - BytePatch: anything else — full temp-copy rematerialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaRoute {
    Pristine,
    Adapter,
    BytePatch,
}

pub fn llama_route(modes: &[ModeFile]) -> LlamaRoute {
    let mut any = false;
    for m in modes {
        for p in &m.patches {
            any = true;
            if p.kind != weightsmithy_core::PatchKind::Lora {
                return LlamaRoute::BytePatch;
            }
        }
    }
    if any {
        LlamaRoute::Adapter
    } else {
        LlamaRoute::Pristine
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdapterTensor {
    pub base: String,
    pub rank: usize,
}

/// Write a runtime LoRA adapter GGUF for llama.cpp (`general.type = "adapter"`).
/// `arch` must match the base model (read it with [`gguf_arch`]).
/// Per-patch alphas are folded into B (`B' = alpha * B`) and the file alpha
/// is 1.0, so the engine always applies with runtime scale 1.0 and the math
/// matches `materialize_deltas` exactly. Why `alpha`, not `alpha/rank`:
/// llama.cpp itself multiplies by `file_alpha/rank` at apply time
/// (`llama_adapter_lora_weight::get_scale`: `adapter_scale * alpha / rank`),
/// so folding `alpha/rank` would double-divide by rank for rank > 1.
/// A/B keep HF (r,in)/(out,r) order; the writer emits file dims [in,r] /
/// [r,out] as llama.cpp expects (candle writes dims reversed, which is
/// exactly the GGUF file order here). Returns the written tensor base names.
/// Stacked MoE experts (`*_exps.weight`) are emitted as **3-D** file tensors
/// (logical (E,r,in)/(E,out,r), shared pair tiled over experts): stock
/// llama.cpp applies them per selected expert via `mul_mat_id`, which indexes
/// the expert dim — a 2-D pair segfaults there. `expert_dims` maps stacked
/// base name -> display dims (read them with [`stacked_exps_dims`]); dense
/// tensors ignore it. Per-expert `.E{n}` patches group into the same 3-D file
/// (missing experts read as zero delta; uniform rank per stack; mixing shared
/// + per-expert on one stack is refused as ambiguous).
/// The inverse is `weightsmithy_modes::import_gguf_lora` (file alpha becomes
/// the patch alpha), which roundtrips this layout with identical math.
pub fn write_lora_adapter(
    patches: &[&TensorPatch],
    arch: &str,
    expert_dims: &std::collections::HashMap<String, Vec<usize>>,
    out: &Path,
) -> Result<Vec<AdapterTensor>> {
    use candle_core::quantized::gguf_file::{self, Value};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};
    if patches.is_empty() {
        anyhow::bail!("no LoRA patches to write");
    }
    let dev = Device::Cpu;
    // Owned storage so the &[(&str, &QTensor)] borrows live through write().
    let mut owned: Vec<(String, QTensor)> = Vec::new();
    let mut report = Vec::new();
    // Validate + partition: dense tensors emit 2-D pairs; stacked MoE tensors
    // group into one 3-D entry (shared pair tiled, or per-expert slices).
    struct WEntry<'a> {
        l: &'a weightsmithy_core::LoraData,
        base: String,
        /// Stacked tensor this patch belongs to (`.E{n}` stripped).
        stack: String,
        inn: usize,
        outn: usize,
        expert: Option<usize>,
    }
    let mut entries = Vec::new();
    for p in patches {
        let l = p.lora.as_ref().ok_or_else(|| {
            anyhow::anyhow!("adapter writer: tensor '{}' has no LoRA payload", p.tensor)
        })?;
        if l.rank == 0 || !l.alpha.is_finite() {
            anyhow::bail!("adapter writer: tensor '{}' has degenerate rank/alpha", p.tensor);
        }
        let inn = l.a.len() / l.rank;
        let outn = l.b.len() / l.rank;
        if l.a.len() % l.rank != 0 || l.b.len() % l.rank != 0 || inn * outn == 0 {
            anyhow::bail!("adapter writer: tensor '{}' has ragged LoRA factors", p.tensor);
        }
        let base = gguf_adapter_name(&p.tensor);
        let (stack, expert) = weightsmithy_core::split_expert_suffix(&base);
        entries.push(WEntry { l, base, stack, inn, outn, expert });
    }
    // Expert count + layout per stacked base, from the base file (matched by
    // value — converters emit different dim orders, so no position is assumed).
    let mut stack_e: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    {
        let mut bases: Vec<&str> = vec![];
        for e in &entries {
            if e.stack.ends_with("_exps.weight") && !bases.contains(&e.stack.as_str()) {
                bases.push(e.stack.as_str());
            }
        }
        for base in bases {
            let dims = expert_dims.get(base).with_context(|| {
                format!("adapter writer: stacked tensor '{base}' needs display dims (read them from the base with stacked_exps_dims)")
            })?;
            let first = entries.iter().find(|e| e.stack == base).unwrap();
            let numel: usize = dims.iter().product();
            anyhow::ensure!(
                dims.len() == 3 && first.inn * first.outn != 0 && numel % (first.inn * first.outn) == 0,
                "adapter writer: stacked tensor '{base}' dims {dims:?} incompatible with LoRA (in={}, out={})",
                first.inn,
                first.outn
            );
            let ee = numel / (first.inn * first.outn);
            anyhow::ensure!(ee >= 1, "adapter writer: stacked tensor '{base}' has no experts");
            let mut have = dims.clone();
            have.sort_unstable();
            let mut want = vec![first.inn, first.outn, ee];
            want.sort_unstable();
            anyhow::ensure!(
                have == want,
                "adapter writer: stacked tensor '{base}' dims {dims:?} are not a permutation of (in={}, out={}, experts={ee})",
                first.inn,
                first.outn
            );
            stack_e.insert(base.to_string(), ee);
        }
    }
    // Uniform rank and shapes per stacked tensor (one r per file tensor).
    // Mixed shared + per-expert patches on one stack are refused (ambiguous).
    for (base, ee) in &stack_e {
        let group: Vec<&WEntry> = entries.iter().filter(|e| &e.stack == base).collect();
        let r0 = group[0].l.rank;
        let mut has_shared = false;
        let mut has_per = false;
        for g in &group {
            anyhow::ensure!(
                g.l.rank == r0 && g.inn == group[0].inn && g.outn == group[0].outn,
                "adapter writer: stacked tensor '{base}' needs uniform rank and shapes (mixed ranks/shapes unsupported)"
            );
            if g.expert.is_some() {
                has_per = true;
            } else {
                has_shared = true;
            }
        }
        anyhow::ensure!(
            !(has_shared && has_per),
            "adapter writer: stacked tensor '{base}' has both a shared patch and per-expert patches (specify one or the other)"
        );
        let _ = ee;
    }
    let mut emitted_stacks = std::collections::HashSet::new();
    for en in &entries {
        if en.stack.ends_with("_exps.weight") && emitted_stacks.contains(&en.stack) {
            continue;
        }
        // Fold alpha into B so file alpha 1.0 reproduces the v2 delta exactly
        // (llama.cpp divides by rank itself at apply time). Per-expert
        // patches fold their own alpha into their own slice.
        if en.stack.ends_with("_exps.weight") {
            emitted_stacks.insert(en.stack.clone());
            let ee = stack_e[&en.stack];
            // E == 1 is just dense: 2-D emission (a 3-D file with ne[2] == 1
            // would hit the same indexed-apply crash as 2-D).
            let group: Vec<&WEntry> = entries.iter().filter(|e| e.stack == en.stack).collect();
            let r0 = group[0].l.rank;
            let inn0 = group[0].inn;
            let outn0 = group[0].outn;
            if ee == 1 {
                let only = group[0];
                let b_scaled: Vec<f32> = only.l.b.iter().map(|x| x * only.l.alpha).collect();
                let a_t = Tensor::from_vec(only.l.a.clone(), (r0, inn0), &dev)
                    .with_context(|| format!("adapter writer: A for '{}'", en.stack))?;
                let b_t = Tensor::from_vec(b_scaled, (outn0, r0), &dev)
                    .with_context(|| format!("adapter writer: B for '{}'", en.stack))?;
                let qa = QTensor::quantize(&a_t, GgmlDType::F32)
                    .with_context(|| format!("adapter writer: quantizing A for '{}'", en.stack))?;
                let qb = QTensor::quantize(&b_t, GgmlDType::F32)
                    .with_context(|| format!("adapter writer: quantizing B for '{}'", en.stack))?;
                owned.push((format!("{}.lora_a", en.stack), qa));
                owned.push((format!("{}.lora_b", en.stack), qb));
                report.push(AdapterTensor { base: en.stack.clone(), rank: r0 });
                continue;
            }
            // 3-D emission: logical (E,r,in)/(E,out,r); missing experts read
            // as zero delta (no patch = no change).
            let mut a3 = vec![0.0f32; ee * r0 * inn0];
            let mut b3 = vec![0.0f32; ee * outn0 * r0];
            for g in &group {
                let idxs: Vec<usize> = match g.expert {
                    Some(ex) => {
                        anyhow::ensure!(
                            ex < ee,
                            "adapter writer: expert index {ex} out of range ({ee} experts in '{}')",
                            g.base
                        );
                        vec![ex]
                    }
                    None => (0..ee).collect(),
                };
                let bs: Vec<f32> = g.l.b.iter().map(|x| x * g.l.alpha).collect();
                for ex in idxs {
                    a3[ex * r0 * inn0..(ex + 1) * r0 * inn0].copy_from_slice(&g.l.a);
                    b3[ex * outn0 * r0..(ex + 1) * outn0 * r0].copy_from_slice(&bs);
                }
            }
            let a_t = Tensor::from_vec(a3, (ee, r0, inn0), &dev)
                .with_context(|| format!("adapter writer: A for '{}'", en.stack))?;
            let b_t = Tensor::from_vec(b3, (ee, outn0, r0), &dev)
                .with_context(|| format!("adapter writer: B for '{}'", en.stack))?;
            let qa = QTensor::quantize(&a_t, GgmlDType::F32)
                .with_context(|| format!("adapter writer: quantizing A for '{}'", en.stack))?;
            let qb = QTensor::quantize(&b_t, GgmlDType::F32)
                .with_context(|| format!("adapter writer: quantizing B for '{}'", en.stack))?;
            owned.push((format!("{}.lora_a", en.stack), qa));
            owned.push((format!("{}.lora_b", en.stack), qb));
            report.push(AdapterTensor { base: en.stack.clone(), rank: r0 });
            continue;
        }
        // Dense 2-D emission.
        let b_scaled: Vec<f32> = en.l.b.iter().map(|x| x * en.l.alpha).collect();
        let a_t = Tensor::from_vec(en.l.a.clone(), (en.l.rank, en.inn), &dev)
            .with_context(|| format!("adapter writer: A for '{}'", en.base))?;
        let b_t = Tensor::from_vec(b_scaled, (en.outn, en.l.rank), &dev)
            .with_context(|| format!("adapter writer: B for '{}'", en.base))?;
        let qa = QTensor::quantize(&a_t, GgmlDType::F32)
            .with_context(|| format!("adapter writer: quantizing A for '{}'", en.base))?;
        let qb = QTensor::quantize(&b_t, GgmlDType::F32)
            .with_context(|| format!("adapter writer: quantizing B for '{}'", en.base))?;
        owned.push((format!("{}.lora_a", en.base), qa));
        owned.push((format!("{}.lora_b", en.base), qb));
        report.push(AdapterTensor { base: en.base.clone(), rank: en.l.rank });
    }
    // gguf_file::write borrows (&str, &QTensor) pairs straight from `owned`.
    let refs: Vec<(&str, &QTensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let arch_s = Value::String(arch.to_string());
    let typ = Value::String("adapter".to_string());
    let atype = Value::String("lora".to_string());
    let alpha = Value::F32(1.0);
    let mut f =
        std::fs::File::create(out).with_context(|| format!("writing {}", out.display()))?;
    gguf_file::write(
        &mut f,
        &[
            ("general.type", &typ),
            ("general.architecture", &arch_s),
            ("adapter.type", &atype),
            ("adapter.lora.alpha", &alpha),
        ],
        &refs,
    )
    .context("writing adapter GGUF")?;
    Ok(report)
}

/// Shared prelude for load/reload: base id + per-mode validation +
/// steer ban (no activation hooks in this backend) + router ban
/// (routing is a different intervention class from editing experts).
fn check_modes(gguf: &Path, modes: &[ModeFile]) -> Result<String> {
    let base_id = format!("sha256:{}", sha256_file(gguf)?);
    for m in modes {
        weightsmithy_modes::verify_base(m, &base_id)?;
        m.validate_format()?;
    }
    if modes.iter().flat_map(|m| &m.patches).any(|p| p.is_steer()) {
        anyhow::bail!(
            "llama backend cannot apply runtime steering (no activation hooks in llama.cpp); use the candle backend (--backend candle)"
        );
    }
    if let Some(p) = modes
        .iter()
        .flat_map(|m| &m.patches)
        .find(|p| weightsmithy_modes::is_router_tensor(&p.tensor))
    {
        anyhow::bail!(
            "llama backend refuses router patches (tensor '{}'): routing is a different intervention class from editing experts",
            p.tensor
        );
    }
    Ok(base_id)
}

/// Collect LoRA patches across modes in order, last-wins per tensor,
/// with a conflict log mirroring `apply_stack`. Public for the `export-lora`
/// CLI command, which writes the same collection the engine would apply.
pub fn collect_lora<'a>(modes: &'a [ModeFile]) -> (Vec<&'a TensorPatch>, Vec<String>) {
    use std::collections::{BTreeMap, HashSet};
    let mut seen: HashSet<String> = HashSet::new();
    let mut order: Vec<&'a TensorPatch> = Vec::new();
    let mut by_tensor: BTreeMap<String, usize> = BTreeMap::new();
    let mut log = Vec::new();
    for m in modes {
        for p in &m.patches {
            if p.kind != weightsmithy_core::PatchKind::Lora {
                continue;
            }
            if !seen.insert(p.tensor.clone()) {
                log.push(format!(
                    "lora tensor '{}' overwritten by later mode '{}'",
                    p.tensor, m.name
                ));
                if let Some(&idx) = by_tensor.get(&p.tensor) {
                    order[idx] = p;
                    continue;
                }
            }
            by_tensor.insert(p.tensor.clone(), order.len());
            order.push(p);
        }
    }
    (order, log)
}

/// Content-addressed adapter file for a mode set.
fn adapter_path(base_id: &str, modes: &[ModeFile]) -> PathBuf {
    let mut tag = base_id.to_string();
    for m in modes {
        tag.push('|');
        tag.push_str(&m.name);
        tag.push(':');
        tag.push_str(&serde_json::to_string(&m.patches).unwrap_or_default());
    }
    // Include the crate version so format changes don't collide with stale files.
    tag.push_str("|weightsmithy-llama-adapter-v1");
    let mut h: u64 = 0xcbf29ce484222325;
    for b in tag.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    std::env::temp_dir().join(format!("weightsmithy-llama-adapter-{h:016x}.gguf"))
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
    /// Temp patched copy (byte-patch route); `None` = pristine base loaded.
    tmp: Option<PathBuf>,
    /// Runtime LoRA adapter (adapter route: no model copy, no reload on switch).
    adapter: Option<llama_cpp_2::model::LlamaLoraAdapter>,
    /// Adapter GGUF on disk (llama reads it at init; kept alive while in use).
    adapter_tmp: Option<PathBuf>,
    backend: llama_cpp_2::llama_backend::LlamaBackend,
    model: llama_cpp_2::model::LlamaModel,
    n_ctx: u32,
    n_gpu_layers: u32,
    seed: u64,
}

impl Drop for LlamaEngine {
    fn drop(&mut self) {
        // Best-effort temp cleanup; stale copies are harmless (content-addressed names).
        for t in [&self.tmp, &self.adapter_tmp].into_iter().flatten() {
            let _ = std::fs::remove_file(t);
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
    /// Load a GGUF model and apply modes.
    /// - No patches: pristine base, no temp files.
    /// - LoRA-only modes: pristine base + a runtime LoRA adapter (small temp
    ///   file, no GB rewrite, no model reload on later switches).
    /// - Anything else: temp byte-copy with all patches materialized in.
    /// Steer-add patches are refused (no activation hooks in llama.cpp).
    /// CPU-only (0 GPU layers); see `load_with_gpu`.
    pub fn load(gguf: &Path, modes: &[ModeFile], seed: u64, n_ctx: u32) -> Result<Self> {
        Self::load_with_gpu(gguf, modes, seed, n_ctx, 0)
    }

    /// Like `load`, with GPU offload: `n_gpu_layers` layers on GPU
    /// (0 = CPU only; large values offload everything that fits).
    /// Requires a CUDA-enabled build (`--features llama-cuda` on the CLI /
    /// `cuda` on this crate); on a CPU build llama.cpp ignores the value.
    pub fn load_with_gpu(
        gguf: &Path,
        modes: &[ModeFile],
        seed: u64,
        n_ctx: u32,
        n_gpu_layers: u32,
    ) -> Result<Self> {
        use llama_cpp_2::llama_backend::LlamaBackend;
        use llama_cpp_2::model::LlamaModel;
        use llama_cpp_2::model::params::LlamaModelParams;
        let base_id = check_modes(gguf, modes)?;
        let mut backend =
            LlamaBackend::init().map_err(|e| anyhow::anyhow!("llama backend init: {e:?}"))?;
        backend.void_logs();
        let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
        let load_pristine = |backend: &LlamaBackend| {
            LlamaModel::load_from_file(backend, gguf, &model_params)
                .map_err(|e| anyhow::anyhow!("llama model load {}: {e:?}", gguf.display()))
        };
        let (tmp, adapter_tmp): (Option<PathBuf>, Option<PathBuf>) = match llama_route(modes) {
            LlamaRoute::Pristine => (None, None),
            LlamaRoute::Adapter => {
                let (loras, _) = collect_lora(modes);
                let atmp = adapter_path(&base_id, modes);
                if !atmp.exists() {
                    let arch = gguf_arch(gguf)?;
                    let targets: Vec<&str> = loras.iter().map(|p| p.tensor.as_str()).collect();
                    let exps = stacked_exps_dims(gguf, &targets)?;
                    write_lora_adapter(&loras, &arch, &exps, &atmp)?;
                }
                eprintln!(
                    "weightsmithy: using runtime LoRA adapter ({} patches, no model copy)",
                    loras.len()
                );
                (None, Some(atmp))
            }
            LlamaRoute::BytePatch => {
                let (_, _, tmp) = materialize(gguf, modes)?;
                (tmp, None)
            }
        };
        // NOTE: adapter init needs &mut model, so load the model mutably first.
        let mut model = match &tmp {
            Some(p) => LlamaModel::load_from_file(&backend, p, &model_params)
                .map_err(|e| anyhow::anyhow!("llama model load {}: {e:?}", p.display()))?,
            None => load_pristine(&backend)?,
        };
        let adapter = match adapter_tmp {
            Some(ref atmp) => {
                let ad = model
                    .lora_adapter_init(atmp)
                    .map_err(|e| anyhow::anyhow!("llama adapter init {}: {e:?}", atmp.display()))?;
                Some(ad)
            }
            None => None,
        };
        Ok(Self {
            base_id,
            source: gguf.display().to_string(),
            modes: modes.to_vec(),
            tmp,
            adapter,
            adapter_tmp,
            backend,
            model,
            n_ctx,
            n_gpu_layers,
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

    /// Switch modes without re-reading the base where possible:
    /// - Adapter -> adapter: write the new adapter file (if new), init it,
    ///   swap it in. No model reload, no GB rewrite.
    /// - Anything involving the byte path: fall back to full rematerialize +
    ///   reload (temp copy replaced only after the new model loads).
    /// Returns a conflict log (later wins).
    pub fn reload(&mut self, modes: &[ModeFile]) -> Result<Vec<String>> {
        use llama_cpp_2::model::LlamaModel;
        use llama_cpp_2::model::params::LlamaModelParams;
        let source = PathBuf::from(&self.source);
        let base_id = check_modes(&source, modes)?;
        let mut log = Vec::new();
        match llama_route(modes) {
            LlamaRoute::Adapter => {
                let (loras, conflicts) = collect_lora(modes);
                log.extend(conflicts);
                let atmp = adapter_path(&base_id, modes);
                // A byte-patched model can't host an adapter switch: go pristine first.
                if let Some(old_tmp) = self.tmp.take() {
                    let model_params = LlamaModelParams::default().with_n_gpu_layers(self.n_gpu_layers);
                    self.model = LlamaModel::load_from_file(&self.backend, &source, &model_params)
                        .map_err(|e| anyhow::anyhow!("llama model reload {}: {e:?}", source.display()))?;
                    let _ = std::fs::remove_file(&old_tmp);
                }
                let need_new =
                    self.adapter.is_none() || self.adapter_tmp.as_ref() != Some(&atmp);
                if need_new {
                    if !atmp.exists() {
                        let arch = gguf_arch(&source)?;
                        let source_p = PathBuf::from(&source);
                        let targets: Vec<&str> = loras.iter().map(|p| p.tensor.as_str()).collect();
                        let exps = stacked_exps_dims(&source_p, &targets)?;
                        write_lora_adapter(&loras, &arch, &exps, &atmp)?;
                    }
                    eprintln!(
                        "weightsmithy: switching LoRA adapter in place (no model reload, no base rewrite)"
                    );
                    let new_ad = self.model.lora_adapter_init(&atmp).map_err(|e| {
                        anyhow::anyhow!("llama adapter init {}: {e:?}", atmp.display())
                    })?;
                    if let Some(old) = std::mem::replace(&mut self.adapter_tmp, Some(atmp)) {
                        // Don't delete the file we just adopted.
                        if Some(&old) != self.adapter_tmp.as_ref() {
                            let _ = std::fs::remove_file(&old);
                        }
                    }
                    self.adapter = Some(new_ad);
                }
            }
            LlamaRoute::Pristine => {
                if let Some(old) = self.adapter_tmp.take() {
                    let _ = std::fs::remove_file(old);
                }
                self.adapter = None;
                if let Some(old_tmp) = self.tmp.take() {
                    let model_params = LlamaModelParams::default().with_n_gpu_layers(self.n_gpu_layers);
                    self.model = LlamaModel::load_from_file(&self.backend, &source, &model_params)
                        .map_err(|e| anyhow::anyhow!("llama model reload {}: {e:?}", source.display()))?;
                    let _ = std::fs::remove_file(&old_tmp);
                }
            }
            LlamaRoute::BytePatch => {
                if let Some(old) = self.adapter_tmp.take() {
                    let _ = std::fs::remove_file(old);
                }
                self.adapter = None;
                let (_, _, tmp) = materialize(&source, modes)?;
                if tmp != self.tmp {
                    let load_path = tmp.clone().unwrap_or_else(|| source.clone());
                    let model_params = LlamaModelParams::default().with_n_gpu_layers(self.n_gpu_layers);
                    let model = LlamaModel::load_from_file(&self.backend, &load_path, &model_params)
                        .map_err(|e| anyhow::anyhow!("llama model reload {}: {e:?}", load_path.display()))?;
                    let old_tmp = std::mem::replace(&mut self.tmp, tmp);
                    self.model = model;
                    if let Some(old) = old_tmp {
                        let _ = std::fs::remove_file(&old);
                    }
                }
                // Conflict log: same last-wins semantics as the in-memory path.
                let mut seen = std::collections::HashSet::new();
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
            }
        }
        self.base_id = base_id;
        self.modes = modes.to_vec();
        Ok(log)
    }

    /// Greedy (temp <= 0) or temperature generation. Fresh context per call.
    /// Byte-patched weights live in the temp file, so no reload is needed;
    /// LoRA adapters are (re-)applied to each fresh context (scale 1.0 —
    /// per-patch alpha was folded into B at write time).
    pub fn generate(&mut self, prompt: &str, max_tokens: usize, temperature: f32) -> Result<LlamaGenOutput> {
        let tokens = self.model.vocab().tokenize(prompt.as_bytes(), true, false);
        if tokens.is_empty() {
            anyhow::bail!("tokenizer produced no tokens for prompt");
        }
        self.generate_from_tokens(&tokens, max_tokens, temperature)
    }

    fn generate_from_tokens(
        &mut self,
        prompt_tokens: &[llama_cpp_2::token::LlamaToken],
        max_tokens: usize,
        temperature: f32,
    ) -> Result<LlamaGenOutput> {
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
        if let Some(ad) = self.adapter.as_mut() {
            ctx.lora_adapter_set(ad, 1.0)
                .map_err(|e| anyhow::anyhow!("llama adapter set: {e:?}"))?;
        }
        let vocab = self.model.vocab();
        let tokens = prompt_tokens.to_vec();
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

    /// Tokenize with the GGUF vocab (add_bos, as in `generate`).
    pub fn tokenize_text(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.model.vocab().tokenize(text.as_bytes(), true, false)
            .into_iter().map(|t| t.0 as u32).collect())
    }

    /// Greedy generation from token ids; returns the generated suffix only.
    pub fn generate_suffix_ids(&mut self, prompt_ids: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        let toks: Vec<llama_cpp_2::token::LlamaToken> = prompt_ids.iter()
            .map(|&id| llama_cpp_2::token::LlamaToken(id.try_into().unwrap_or(i32::MAX)))
            .collect();
        let out = self.generate_from_tokens(&toks, max_tokens, 0.0)?;
        Ok(out.tokens[prompt_ids.len().min(out.tokens.len())..].iter().map(|&t| t as u32).collect())
    }

    /// Teacher-forced total NLL over `ids[1..]` (chunked decode on one
    /// persistent context; logits kept per chunk only, bounding memory).
    /// Adapter (if any) is applied exactly as in generation.
    pub fn nll_ids(&mut self, ids: &[u32]) -> Result<(f64, usize)> {
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        anyhow::ensure!(ids.len() >= 2, "need at least 2 tokens for NLL");
        anyhow::ensure!(
            (ids.len() as u32) <= self.n_ctx.max(512),
            "ids len {} exceeds n_ctx {}",
            ids.len(),
            self.n_ctx.max(512)
        );
        let n_ctx = std::num::NonZeroU32::new(self.n_ctx.max(512)).unwrap();
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_n_batch(512);
        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| anyhow::anyhow!("llama context: {e:?}"))?;
        if let Some(ad) = self.adapter.as_mut() {
            ctx.lora_adapter_set(ad, 1.0)
                .map_err(|e| anyhow::anyhow!("llama adapter set: {e:?}"))?;
        }
        let mut total = 0.0f64;
        let mut predicted = 0usize;
        for chunk_start in (0..ids.len()).step_by(512) {
            let chunk_end = (chunk_start + 512).min(ids.len());
            let chunk = &ids[chunk_start..chunk_end];
            let mut batch = LlamaBatch::new(chunk.len(), 1);
            for (i, &id) in chunk.iter().enumerate() {
                let tok = llama_cpp_2::token::LlamaToken(
                    id.try_into().with_context(|| format!("token id {id} out of range"))?,
                );
                batch.add(tok, (chunk_start + i) as i32, &[0], true)
                    .map_err(|e| anyhow::anyhow!("batch add: {e:?}"))?;
            }
            ctx.decode(&mut batch).map_err(|e| anyhow::anyhow!("decode: {e:?}"))?;
            for i in 0..chunk.len() {
                let pos = chunk_start + i;
                if pos + 1 >= ids.len() {
                    break;
                }
                let logits = ctx.get_logits_ith(i as i32);
                let target = ids[pos + 1] as usize;
                anyhow::ensure!(target < logits.len(), "token id {target} out of vocab {}", logits.len());
                let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let sum: f64 = logits.iter().map(|&l| ((l - max) as f64).exp()).sum();
                let lp = (logits[target] - max) as f64 - sum.ln();
                total -= lp;
                predicted += 1;
            }
        }
        Ok((total, predicted))
    }

    /// Provenance string: "llama-cpp-2 <llama_version()>".
    pub fn backend_id_string(&self) -> String {
        let v = unsafe {
            let p = llama_cpp_sys_2::llama_version();
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        if v.is_empty() {
            "llama-cpp-2".to_string()
        } else {
            format!("llama-cpp-2 {v}")
        }
    }
}

impl weightsmithy_engine::TokenEngine for LlamaEngine {
    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenize_text(text)
    }
    fn generate_suffix(&mut self, prompt_ids: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        self.generate_suffix_ids(prompt_ids, max_tokens)
    }
    fn nll(&mut self, ids: &[u32]) -> Result<(f64, usize)> {
        self.nll_ids(ids)
    }
    fn backend_id(&self) -> String {
        self.backend_id_string()
    }
}

/// Verify modes against the base, then materialize the patched temp copy.
/// Returns (base_id, source label, temp path or None). Content-addressed:
/// identical base+modes reuse the existing copy. No patches means no copy —
/// the pristine base loads directly.
fn materialize(gguf: &Path, modes: &[ModeFile]) -> Result<(String, String, Option<PathBuf>)> {
    let base_id = check_modes(gguf, modes)?;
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

    #[test]
    fn gguf_adapter_name_maps_llama_names() {
        // Canonical mapping now lives in weightsmithy-modes (import side uses
        // the inverse); the llama crate re-exports it. Spot-check here.
        assert_eq!(
            gguf_adapter_name("model.layers.5.self_attn.q_proj.weight"),
            "blk.5.attn_q.weight"
        );
        assert_eq!(gguf_adapter_name("lm_head.weight"), "output.weight");
        assert_eq!(gguf_adapter_name("other.weight"), "other.weight");
    }

    #[test]
    fn llama_route_picks_fast_path() {
        use weightsmithy_core::{ModeFile, TensorPatch};
        let empty: Vec<ModeFile> = vec![];
        assert!(matches!(llama_route(&empty), LlamaRoute::Pristine));
        let lora_only = vec![ModeFile {
            name: "l".into(),
            base_sha256: "x".into(),
            format_version: 2,
            fidelity: None,
            patches: vec![
                TensorPatch::lora("a", 2, 16.0, vec![0.5; 8], vec![0.5; 8]),
                TensorPatch::lora("b", 1, 1.0, vec![0.5; 4], vec![0.5; 4]),
            ],
        }];
        assert!(matches!(llama_route(&lora_only), LlamaRoute::Adapter));
        let mixed = vec![ModeFile {
            name: "m".into(),
            base_sha256: "x".into(),
            format_version: 2,
            fidelity: None,
            patches: vec![
                TensorPatch::lora("a", 2, 16.0, vec![0.5; 8], vec![0.5; 8]),
                TensorPatch::sparse("c", vec![0], vec![0.1], vec![]),
            ],
        }];
        assert!(matches!(llama_route(&mixed), LlamaRoute::BytePatch));
        let sparse = vec![ModeFile {
            name: "s".into(),
            base_sha256: "x".into(),
            format_version: 1,
            fidelity: None,
            patches: vec![TensorPatch::sparse("c", vec![0], vec![0.1], vec![])],
        }];
        assert!(matches!(llama_route(&sparse), LlamaRoute::BytePatch));
    }

    #[test]
    fn adapter_roundtrip_keeps_math() {
        use weightsmithy_core::TensorPatch;
        // HF-named LoRA patch, rank 2 on a 4x3 matrix (in=3, out=4).
        let a = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]; // I_2 rows padded: [[1,0,0],[0,1,0]]
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // 4x2
        let p = TensorPatch::lora("model.layers.0.mlp.down_proj.weight", 2, 4.0, a.clone(), b.clone());
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("adap.gguf");
        let rep = write_lora_adapter(&[&p], "llama", &std::collections::HashMap::new(), &out).unwrap();
        assert_eq!(rep.len(), 1);
        assert_eq!(rep[0].base, "blk.0.ffn_down.weight");
        assert_eq!(rep[0].rank, 2);
        // Read back: names, shapes, metadata, values.
        let f = std::fs::File::open(&out).unwrap();
        let content = candle_core::quantized::gguf_file::Content::read(
            &mut std::io::BufReader::new(&f),
        )
        .unwrap();
        use candle_core::quantized::gguf_file::Value;
        let str_meta = |key: &str| match content.metadata.get(key) {
            Some(Value::String(s)) => s.clone(),
            other => panic!("metadata {key} missing or not a string: {other:?}"),
        };
        assert_eq!(str_meta("general.type"), "adapter");
        assert_eq!(str_meta("general.architecture"), "llama");
        assert_eq!(str_meta("adapter.type"), "lora");
        match content.metadata.get("adapter.lora.alpha") {
            Some(Value::F32(v)) => assert_eq!(*v, 1.0),
            other => panic!("adapter.lora.alpha wrong: {other:?}"),
        }
        let a_info = &content.tensor_infos["blk.0.ffn_down.weight.lora_a"];
        let b_info = &content.tensor_infos["blk.0.ffn_down.weight.lora_b"];
        // Candle presents logical shapes (file order is reversed on disk):
        // A (r=2, in=3), B (out=4, r=2). On disk that's [in, r] / [r, out],
        // which is exactly what llama.cpp expects (ne[0] = contracting dim).
        assert_eq!(a_info.shape.dims(), &[2, 3]);
        assert_eq!(b_info.shape.dims(), &[4, 2]);
        // B was prescaled by alpha = 4 (llama.cpp divides by rank itself at
        // apply time, so folding alpha/rank here would double-divide).
        let qa = read_named(&out, "blk.0.ffn_down.weight.lora_a");
        let qb = read_named(&out, "blk.0.ffn_down.weight.lora_b");
        assert_eq!(qa, a);
        for (got, want) in qb.iter().zip(b.iter()) {
            assert!((got - 4.0 * want).abs() < 1e-5, "got {got}, want {}", 4.0 * want);
        }
    }

    #[test]
    fn adapter_export_import_roundtrips_math() {
        use weightsmithy_core::TensorPatch;
        // Rank-2 patch with a non-trivial alpha: the exact case the old
        // (alpha/rank)-folding got wrong.
        let a = vec![0.5, -0.25, 0.125, 0.75, -0.5, 0.25];
        let b = vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5];
        let p = TensorPatch::lora("model.layers.0.mlp.down_proj.weight", 2, 4.0, a, b);
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("adap-rt.gguf");
        write_lora_adapter(&[&p], "llama", &std::collections::HashMap::new(), &out).unwrap();
        // Read back through the same view the import path uses (logical
        // shapes + flat f32, as the GGUF loader reports them).
        let mut map = std::collections::HashMap::new();
        for name in [
            "blk.0.ffn_down.weight.lora_a",
            "blk.0.ffn_down.weight.lora_b",
        ] {
            let f = std::fs::File::open(&out).unwrap();
            let content = candle_core::quantized::gguf_file::Content::read(
                &mut std::io::BufReader::new(&f),
            )
            .unwrap();
            let shape: Vec<usize> = content.tensor_infos[name].shape.dims().to_vec();
            map.insert(name.to_string(), (shape, read_named(&out, name)));
        }
        let back = weightsmithy_modes::import_gguf_lora(&map, 1.0).unwrap();
        assert_eq!(back.len(), 1);
        // Same base tensor (GGUF naming), same rank; file alpha 1.0 becomes
        // the patch alpha.
        assert_eq!(back[0].tensor, "blk.0.ffn_down.weight");
        assert_eq!(back[0].lora.as_ref().unwrap().rank, 2);
        assert_eq!(back[0].lora.as_ref().unwrap().alpha, 1.0);
        // Identical math: materialized deltas agree exactly (llama.cpp applies
        // file_alpha/rank = 1/2 to the file's B' = alpha*B, i.e. (alpha/rank)*B@A).
        let base_w = vec![0.1f32; 12];
        let d0 = weightsmithy_core::materialize_deltas(&base_w, &p, "orig").unwrap();
        let d1 = weightsmithy_core::materialize_deltas(&base_w, &back[0], "rt").unwrap();
        assert_eq!(d0.len(), d1.len());
        for (x, y) in d0.iter().zip(d1.iter()) {
            assert!((x - y).abs() < 1e-6, "got {x} vs {y}");
        }
    }

    #[test]
    fn adapter_stacked_experts_emit_3d() {
        use weightsmithy_core::TensorPatch;
        // Shared rank-2 pair on a stacked expert tensor, E=2 experts.
        // File tensors must be 3-D (logical (E,r,in)/(E,out,r)) so the MoE
        // apply path can index the expert dim per selected expert.
        let a = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let p = TensorPatch::lora("blk.0.ffn_down_exps.weight", 2, 4.0, a.clone(), b.clone());
        let dir = std::env::temp_dir().join("weightsmithy-llama-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("adap-stack.gguf");
        let mut counts = std::collections::HashMap::new();
        // F16-style display order [E, out, in] (converters emit different
        // orders; the writer matches by value, never by position).
        counts.insert("blk.0.ffn_down_exps.weight".to_string(), vec![2usize, 4, 3]);
        let rep = write_lora_adapter(&[&p], "olmoe", &counts, &out).unwrap();
        assert_eq!(rep.len(), 1);
        assert_eq!(rep[0].base, "blk.0.ffn_down_exps.weight");
        let f = std::fs::File::open(&out).unwrap();
        let content = candle_core::quantized::gguf_file::Content::read(
            &mut std::io::BufReader::new(&f),
        )
        .unwrap();
        assert_eq!(content.tensor_infos["blk.0.ffn_down_exps.weight.lora_a"].shape.dims(), &[2, 2, 3]);
        assert_eq!(content.tensor_infos["blk.0.ffn_down_exps.weight.lora_b"].shape.dims(), &[2, 4, 2]);
        // Shared pair tiled over experts; B prescaled by alpha = 4.
        let qa = read_named(&out, "blk.0.ffn_down_exps.weight.lora_a");
        let qb = read_named(&out, "blk.0.ffn_down_exps.weight.lora_b");
        assert_eq!(qa, [a.clone(), a.clone()].concat());
        let be: Vec<f32> = b.iter().map(|x| 4.0 * x).collect();
        assert_eq!(qb, [be.clone(), be.clone()].concat());
        // Missing counts entry fails loud, not silent 2-D.
        let out2 = dir.join("adap-stack-nocount.gguf");
        assert!(write_lora_adapter(&[&p], "olmoe", &std::collections::HashMap::new(), &out2).is_err());
        // Incompatible dims fail loud (right multiple, wrong multiset).
        let mut bad = std::collections::HashMap::new();
        bad.insert("blk.0.ffn_down_exps.weight".to_string(), vec![6usize, 4, 2]);
        let out3 = dir.join("adap-stack-bad.gguf");
        assert!(write_lora_adapter(&[&p], "olmoe", &bad, &out3).is_err());
        // Per-expert patches group into the same 3-D file: expert 1 set,
        // expert 0 stays zero.
        let pe = TensorPatch::lora("blk.0.ffn_down_exps.weight.E1", 2, 4.0, a.clone(), b.clone());
        let out4 = dir.join("adap-stack-e.gguf");
        let rep4 = write_lora_adapter(&[&pe], "olmoe", &counts, &out4).unwrap();
        assert_eq!(rep4.len(), 1);
        assert_eq!(rep4[0].base, "blk.0.ffn_down_exps.weight");
        let qa4 = read_named(&out4, "blk.0.ffn_down_exps.weight.lora_a");
        let qb4 = read_named(&out4, "blk.0.ffn_down_exps.weight.lora_b");
        assert_eq!(qa4, [vec![0.0; 6], a.clone()].concat());
        assert_eq!(qb4, [vec![0.0; 8], be.clone()].concat());
        // Mixed shared + per-expert on one stack is refused (ambiguous).
        let out5 = dir.join("adap-stack-mixed.gguf");
        assert!(write_lora_adapter(&[&p, &pe], "olmoe", &counts, &out5).is_err());
        // Non-uniform rank per stack is refused.
        let pr1 = TensorPatch::lora("blk.0.ffn_down_exps.weight.E0", 1, 4.0, vec![1.0; 3], vec![1.0; 4]);
        let out6 = dir.join("adap-stack-rank.gguf");
        assert!(write_lora_adapter(&[&pe, &pr1], "olmoe", &counts, &out6).is_err());
        // Out-of-range expert index fails loudly.
        let pe9 = TensorPatch::lora("blk.0.ffn_down_exps.weight.E9", 2, 4.0, a, b);
        let out7 = dir.join("adap-stack-e9.gguf");
        assert!(write_lora_adapter(&[&pe9], "olmoe", &counts, &out7).is_err());
    }

    #[test]
    fn collect_lora_last_wins_with_log() {
        use weightsmithy_core::{ModeFile, TensorPatch};
        let m1 = ModeFile {
            name: "m1".into(),
            base_sha256: "x".into(),
            format_version: 2,
            fidelity: None,
            patches: vec![TensorPatch::lora("a", 1, 1.0, vec![1.0], vec![2.0])],
        };
        let m2 = ModeFile {
            name: "m2".into(),
            base_sha256: "x".into(),
            format_version: 2,
            fidelity: None,
            patches: vec![
                TensorPatch::lora("a", 1, 1.0, vec![9.0], vec![9.0]),
                TensorPatch::sparse("b", vec![0], vec![1.0], vec![]),
            ],
        };
        let modes_v = vec![m1, m2];
        let (loras, log) = collect_lora(&modes_v);
        assert_eq!(loras.len(), 1);
        assert_eq!(loras[0].lora.as_ref().unwrap().a, vec![9.0]);
        assert_eq!(log.len(), 1);
        assert!(log[0].contains("m2"));
    }
}

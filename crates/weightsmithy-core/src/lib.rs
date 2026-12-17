//! WeightSmithy core: format-agnostic traits, stats, and Mode v1 types.
//!
//! Design principles (enforced across crates):
//! - Base model files are NEVER modified. All edits are in-memory overlays.
//! - Modes are small, diffable, versionable sparse files over a single base.
//! - Analysis is reproducible: seeds + prompt sets are saved alongside results.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Metadata for a single weight tensor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub numel: usize,
}

/// Per-tensor weight statistics (Milestone 1.1 output).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WeightStats {
    pub tensor: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub count: usize,
    pub mean: f32,
    pub std: f32,
    pub min: f32,
    pub max: f32,
    /// Fraction of elements that are exactly 0.0.
    pub sparsity_zero: f32,
    /// Mean of |x| — useful for quantized-vs-dense comparisons.
    pub mean_abs: f32,
}

/// Read-only view over a base model's weights.
///
/// Implementors: safetensors loader (Phase 1), GGUF loader (later).
/// All returned values are dequantized to f32 for analysis so that
/// per-neuron tooling sees a uniform representation even when the
/// on-disk format is quantized (e.g. GGUF Q4_K).
pub trait BaseWeights {
    /// Stable id of the base file, e.g. `sha256:<hex>` (or `sha256:<hex>:<tensor>` for sharded).
    fn base_id(&self) -> String;
    /// Human-readable source, e.g. file path.
    fn source(&self) -> String;
    /// List all tensors.
    fn list_tensors(&self) -> Vec<TensorMeta>;
    /// Load one tensor, dequantized to f32, with its shape.
    fn get_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
}

/// Compute stats over a flat f32 slice. Returns NaN-free values for empty input.
pub fn compute_stats(tensor: &str, shape: &[usize], dtype: &str, data: &[f32]) -> WeightStats {
    let count = data.len();
    if count == 0 {
        return WeightStats {
            tensor: tensor.to_string(),
            shape: shape.to_vec(),
            dtype: dtype.to_string(),
            count: 0,
            mean: 0.0,
            std: 0.0,
            min: 0.0,
            max: 0.0,
            sparsity_zero: 0.0,
            mean_abs: 0.0,
        };
    }
    let mut sum = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut zeros = 0usize;
    for &v in data {
        // Skip non-finite defensively; count them as-is for min/max purposes.
        sum += v as f64;
        sum_abs += v.abs() as f64;
        if v == 0.0 {
            zeros += 1;
        }
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    let mean = (sum / count as f64) as f32;
    let mut var_sum = 0.0f64;
    for &v in data {
        let d = v as f64 - mean as f64;
        var_sum += d * d;
    }
    let std = (var_sum / count as f64).sqrt() as f32;
    WeightStats {
        tensor: tensor.to_string(),
        shape: shape.to_vec(),
        dtype: dtype.to_string(),
        count,
        mean,
        std,
        min,
        max,
        sparsity_zero: zeros as f32 / count as f32,
        mean_abs: (sum_abs / count as f64) as f32,
    }
}

/// sha256 hex of raw bytes — used for Mode.base_sha256 binding.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

// ---------------------------------------------------------------------------
// Modes: sparse per-neuron overlays (v1) + direction overlays (v2).
// ---------------------------------------------------------------------------

/// Current Mode file format version. v1 files (no `kind` field) load unchanged.
pub const MODE_FORMAT_VERSION: u32 = 2;
const MODE_FORMAT_MIN: u32 = 1;

/// How a patch's edit is encoded. Sparse stores the delta; direction and LoRA
/// store low-dimensional generators and materialize the delta at load.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum PatchKind {
    #[default]
    #[serde(rename = "sparse-coo")]
    Sparse,
    #[serde(rename = "direction")]
    Direction,
    #[serde(rename = "lora")]
    Lora,
}

fn default_alpha() -> f32 {
    1.0
}

/// Provenance for direction patches: how the direction was found.
/// Recorded automatically by `bake-mode --from-direction` / `--as-lora`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirectionProvenance {
    pub concept: String,
    pub method: String,
    pub mean_cosine: f32,
    pub activation_key: String,
    pub seed: u64,
}

/// Residual stream a `steer-add` patch targets. Only residual streams —
/// steering a component output (`attn_out`, `mlp_out`) is refused loudly,
/// as that changes the intervention's meaning.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Stream {
    ResidPre,
    ResidMid,
    ResidPost,
}

impl std::str::FromStr for Stream {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "resid_pre" => Ok(Stream::ResidPre),
            "resid_mid" => Ok(Stream::ResidMid),
            "resid_post" => Ok(Stream::ResidPost),
            other => anyhow::bail!(
                "unknown residual stream '{other}' (expected resid_pre, resid_mid, or resid_post)"
            ),
        }
    }
}

impl std::fmt::Display for Stream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Stream::ResidPre => "resid_pre",
            Stream::ResidMid => "resid_mid",
            Stream::ResidPost => "resid_post",
        };
        write!(f, "{s}")
    }
}

/// A runtime steering intervention extracted from steer-add modes:
/// add `alpha * vector` to `(layer, stream)` during generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Steering {
    pub layer: usize,
    pub stream: Stream,
    pub vector: Vec<f32>,
    pub alpha: f32,
}

/// Parse a steer target of the form `blocks.{layer}.{stream}`.
pub fn parse_steer_target(tensor: &str) -> Result<(usize, Stream)> {
    let rest = tensor.strip_prefix("blocks.").with_context(|| {
        format!("steer target '{tensor}' must look like blocks.{{layer}}.{{resid_pre|resid_mid|resid_post}}")
    })?;
    let (layer, stream) = rest.split_once('.').with_context(|| {
        format!("steer target '{tensor}' must look like blocks.{{layer}}.{{resid_pre|resid_mid|resid_post}}")
    })?;
    let layer: usize = layer.parse().with_context(|| {
        format!("steer target '{tensor}': '{layer}' is not a layer index")
    })?;
    Ok((layer, stream.parse()?))
}

/// Low-rank adapter payload: `delta = (alpha/rank) * B @ A` with
/// `A: (rank, in)`, `B: (out, rank)` row-major. Same math as standard LoRA,
/// applied to dequantized weights at load — works on every linear layer
/// (q/k/v/o, gate/up/down), which is the grug/caveman/swift coverage story.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoraData {
    pub rank: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// One tensor's overlay.
///
/// - `kind: sparse` (v1 shape): `indices`/`deltas` flat row-major additive
///   deltas (`patched[i] = base[i] + delta`); `zeroed` forces 0.0 ("off"
///   toggles), applied after deltas so off wins within a patch.
///   Across stacked modes, later modes win (see `apply_stack`).
/// - `kind: direction` with `rule: "biproj"` (default): `vector` (unit
///   residual-stream direction, dim = out rows) + `alpha` is materialized at
///   load as the rank-1 abliteration projection `W' = (I - alpha·r·rᵀ)W`.
///   Only residual writers (`o_proj`, `down_proj`).
/// - `kind: direction` with `rule: "steer-add"`: no weight change at all.
///   `tensor` names the activation stream (`blocks.{layer}.{resid_pre|
///   resid_mid|resid_post}`) and `alpha * vector` is added to it during
///   generation. The runtime-steering fallback for edits that must not
///   (or cannot) touch weights.
///   `indices`/`deltas`/`zeroed`/`lora` must be empty for both direction rules.
/// - `kind: lora`: `lora` payload applied as `W' = W + (alpha/rank)·B·A` at
///   load. Valid on any linear layer. Other sparse/direction fields must be
///   empty for this kind.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TensorPatch {
    pub tensor: String,
    #[serde(default)]
    pub kind: PatchKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indices: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deltas: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zeroed: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<Vec<f32>>,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<DirectionProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraData>,
}

impl TensorPatch {
    pub fn sparse(tensor: &str, indices: Vec<u64>, deltas: Vec<f32>, zeroed: Vec<u64>) -> Self {
        Self {
            tensor: tensor.to_string(),
            kind: PatchKind::Sparse,
            indices,
            deltas,
            zeroed,
            vector: None,
            alpha: 1.0,
            rule: None,
            provenance: None,
            lora: None,
        }
    }

    pub fn direction(
        tensor: &str,
        vector: Vec<f32>,
        alpha: f32,
        provenance: Option<DirectionProvenance>,
    ) -> Self {
        Self {
            tensor: tensor.to_string(),
            kind: PatchKind::Direction,
            indices: Vec::new(),
            deltas: Vec::new(),
            zeroed: Vec::new(),
            vector: Some(vector),
            alpha,
            rule: Some("biproj".to_string()),
            provenance,
            lora: None,
        }
    }

    /// Runtime-steering patch: adds `alpha * vector` to the named residual
    /// stream during generation instead of touching any weight.
    pub fn steer(tensor: &str, vector: Vec<f32>, alpha: f32, provenance: Option<DirectionProvenance>) -> Self {
        let mut p = Self::direction(tensor, vector, alpha, provenance);
        p.rule = Some("steer-add".to_string());
        p
    }

    /// True for runtime-steering patches (no weight tensor involved).
    pub fn is_steer(&self) -> bool {
        self.kind == PatchKind::Direction && self.rule.as_deref() == Some("steer-add")
    }

    pub fn lora(tensor: &str, rank: usize, alpha: f32, a: Vec<f32>, b: Vec<f32>) -> Self {
        Self {
            tensor: tensor.to_string(),
            kind: PatchKind::Lora,
            indices: Vec::new(),
            deltas: Vec::new(),
            zeroed: Vec::new(),
            vector: None,
            alpha,
            rule: None,
            provenance: None,
            lora: Some(LoraData { rank, alpha, a, b }),
        }
    }

    pub fn validate(&self, numel: usize) -> Result<()> {
        // Per-expert addressing is LoRA-only in F1 (slicing semantics for
        // sparse/direction are not defined).
        if self.kind != PatchKind::Lora && has_expert_suffix(&self.tensor) {
            anyhow::bail!(
                "patch for '{}': per-expert addressing is LoRA-only",
                self.tensor
            );
        }
        match self.kind {
            PatchKind::Sparse => {
                if self.indices.len() != self.deltas.len() {
                    anyhow::bail!(
                        "patch for '{}': indices len {} != deltas len {}",
                        self.tensor,
                        self.indices.len(),
                        self.deltas.len()
                    );
                }
                for &i in self.indices.iter().chain(self.zeroed.iter()) {
                    if (i as usize) >= numel {
                        anyhow::bail!(
                            "patch for '{}': flat index {} out of bounds (numel {})",
                            self.tensor,
                            i,
                            numel
                        );
                    }
                }
                if self.vector.is_some() || self.lora.is_some() {
                    anyhow::bail!("patch for '{}': sparse kind must not carry a vector/lora payload", self.tensor);
                }
            }
            PatchKind::Direction => {
                if !self.indices.is_empty()
                    || !self.deltas.is_empty()
                    || !self.zeroed.is_empty()
                    || self.lora.is_some()
                {
                    anyhow::bail!(
                        "patch for '{}': direction kind must not carry indices/deltas/zeroed/lora",
                        self.tensor
                    );
                }
                let v = self.vector.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("patch for '{}': direction kind needs a vector", self.tensor)
                })?;
                if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
                    anyhow::bail!("patch for '{}': direction vector must be non-empty and finite", self.tensor);
                }
                if !self.alpha.is_finite() {
                    anyhow::bail!("patch for '{}': non-finite alpha", self.tensor);
                }
                match self.rule.as_deref().unwrap_or("biproj") {
                    "biproj" => {
                        // Bakes into a weight matrix: dim must divide the tensor.
                        if numel % v.len() != 0 {
                            anyhow::bail!(
                                "patch for '{}': direction dim {} incompatible with numel {}",
                                self.tensor,
                                v.len(),
                                numel
                            );
                        }
                    }
                    "steer-add" => {
                        // No weight tensor involved; the name must parse as an
                        // activation stream. Dim is checked against the model at load.
                        parse_steer_target(&self.tensor).map(|_| ())?;
                    }
                    other => anyhow::bail!(
                        "patch for '{}': unknown direction rule '{other}' (expected 'biproj' or 'steer-add')",
                        self.tensor
                    ),
                }
            }
            PatchKind::Lora => {
                // Per-expert `.E{n}` patches validate structurally here; the
                // expert bound (idx < E) is enforced wherever slicing happens
                // (verify, GGUF patching, writer), which all know the base.
                if !self.indices.is_empty()
                    || !self.deltas.is_empty()
                    || !self.zeroed.is_empty()
                    || self.vector.is_some()
                {
                    anyhow::bail!(
                        "patch for '{}': lora kind must only carry the lora payload",
                        self.tensor
                    );
                }
                let l = self.lora.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("patch for '{}': lora kind needs a lora payload", self.tensor)
                })?;
                if l.rank == 0 {
                    anyhow::bail!("patch for '{}': lora rank must be > 0", self.tensor);
                }
                if !l.alpha.is_finite() {
                    anyhow::bail!("patch for '{}': non-finite lora alpha", self.tensor);
                }
                if l.a.len() % l.rank != 0 || l.b.len() % l.rank != 0 {
                    anyhow::bail!(
                        "patch for '{}': lora payload lens {} / {} not multiples of rank {}",
                        self.tensor,
                        l.a.len(),
                        l.b.len(),
                        l.rank
                    );
                }
                let inn = l.a.len() / l.rank;
                let out = l.b.len() / l.rank;
                // Dense case: inn*out == numel. Stacked MoE experts (one shared
                // pair over E experts, e.g. OLMoE `ffn_*_exps`): numel is an
                // integer multiple E of the per-expert slice. E == 1 is the
                // dense case, bit-identical to before.
                if inn == 0 || out == 0 || numel % (inn * out) != 0 {
                    anyhow::bail!(
                        "patch for '{}': lora shapes (out={out}, in={inn}, rank={}) incompatible with numel {numel} (dense or E-fold stacked)",
                        self.tensor,
                        l.rank
                    );
                }
            }
        }
        Ok(())
    }
}

/// A named weight mode: small diffable file applied at load time.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModeFile {
    pub name: String,
    pub base_sha256: String,
    pub format_version: u32,
    pub patches: Vec<TensorPatch>,
    /// Fidelity evidence for approximate modes (sparsified/quantized edits):
    /// proves the mode preserves behavior. Attached by `fidelity --attach`,
    /// enforced by `verify --require-fidelity`. Exact encodings may omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fidelity: Option<FidelityReport>,
}

/// Measured behavior-preservation of a mode: greedy generation agreement plus
/// perplexity drift on a calibration text, base vs patched.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FidelityReport {
    /// Prompts the agreement was measured on.
    pub prompts: usize,
    /// Mean common-prefix fraction of greedy generations (1.0 = identical).
    pub agreement: f32,
    /// Perplexity of the calibration text under base and patched weights.
    pub base_ppl: f32,
    pub patched_ppl: f32,
    /// (patched - base) / base; negative means the mode improved modeling.
    pub ppl_delta_frac: f32,
    /// Seed used for the (deterministic, greedy) comparison.
    pub seed: u64,
    pub passed: bool,
    /// Engine that produced the evidence ("candle-trace" | "llama-cpp-2").
    /// Empty for pre-provenance reports.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub backend: String,
    /// Backend library version when known (llama.cpp version string).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_version: Option<String>,
    /// `general.architecture` of the GGUF base (llama path only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf_architecture: Option<String>,
    /// Exact eval prompts used (provenance; empty on legacy reports).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_texts: Vec<String>,
    /// sha256 of the calibration text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_sha256: Option<String>,
}

impl ModeFile {
    pub fn new(name: &str, base_sha256: &str) -> Self {
        Self {
            name: name.to_string(),
            base_sha256: base_sha256.to_string(),
            format_version: MODE_FORMAT_VERSION,
            patches: Vec::new(),
            fidelity: None,
        }
    }

    pub fn validate_format(&self) -> Result<()> {
        if !(MODE_FORMAT_MIN..=MODE_FORMAT_VERSION).contains(&self.format_version) {
            anyhow::bail!(
                "unsupported mode format_version {} (expected {}..={})",
                self.format_version,
                MODE_FORMAT_MIN,
                MODE_FORMAT_VERSION
            );
        }
        if self.name.is_empty() {
            anyhow::bail!("mode name must not be empty");
        }
        Ok(())
    }
}

/// Infer a steer target layer from a weight tensor name
/// (`model.layers.{i}.*` or `blk.{i}.*`). Returns `None` when the name
/// carries no layer index — the caller should ask for an explicit layer.
pub fn steer_layer_hint(tensor: &str) -> Option<usize> {
    for prefix in ["model.layers.", "blk."] {
        if let Some(rest) = tensor.strip_prefix(prefix) {
            let idx = rest.split('.').next()?;
            if let Ok(i) = idx.parse::<usize>() {
                return Some(i);
            }
        }
    }
    None
}

/// Extract runtime-steering interventions from modes, in order.
/// Non-steer patches are ignored (they apply to weights, not activations).
pub fn extract_steering(modes: &[ModeFile]) -> Result<Vec<Steering>> {
    let mut out = Vec::new();
    for mode in modes {
        mode.validate_format()?;
        for p in &mode.patches {
            if !p.is_steer() {
                continue;
            }
            let (layer, stream) = parse_steer_target(&p.tensor)?;
            let v = p.vector.as_ref().ok_or_else(|| {
                anyhow::anyhow!("steer patch '{}' has no vector", p.tensor)
            })?;
            out.push(Steering {
                layer,
                stream,
                vector: v.clone(),
                alpha: p.alpha,
            });
        }
    }
    Ok(out)
}

/// Dense rank-1 abliteration deltas for `W` (flat row-major, `numel` entries):
/// `delta[i] = -alpha * r[i / inn] * (r^T W)[i % inn]`, where `out = dim(r)`,
/// `inn = numel / out`. Shared by baking (then sparsified) and load-time
/// materialization of `direction` patches (applied dense).
pub fn projection_deltas(weights: &[f32], direction: &[f32], alpha: f32) -> Vec<f32> {
    let out = direction.len().max(1);
    let inn = weights.len() / out;
    let mut rtw = vec![0.0f64; inn];
    for i in 0..out {
        let r = direction[i] as f64;
        if r == 0.0 {
            continue;
        }
        for j in 0..inn {
            rtw[j] += r * weights[i * inn + j] as f64;
        }
    }
    let mut deltas = vec![0.0f32; weights.len()];
    for i in 0..out {
        let r = direction[i] as f64;
        if r == 0.0 {
            continue;
        }
        for j in 0..inn {
            deltas[i * inn + j] = (-(alpha as f64) * r * rtw[j]) as f32;
        }
    }
    deltas
}

/// True for F1 per-expert tensor names (`..._exps.weight.E{idx}`).
/// Shared by the v2 stack logic: whole-stack patches broadcast, per-expert
/// patches address one expert slice (LoRA-only).
pub fn has_expert_suffix(name: &str) -> bool {
    split_expert_suffix(name).1.is_some()
}

/// Split a possible `.E{idx}` per-expert suffix: `(base_name, Some(idx))`
/// or `(name, None)`. The base name is the stacked tensor.
pub fn split_expert_suffix(name: &str) -> (String, Option<usize>) {
    if let Some(dot) = name.rfind(".E") {
        let idx = &name[dot + 2..];
        if !idx.is_empty() {
            if let Ok(e) = idx.parse::<usize>() {
                if name[..dot].ends_with("_exps.weight") {
                    return (name[..dot].to_string(), Some(e));
                }
            }
        }
    }
    (name.to_string(), None)
}

/// Row-major strides over display `dims`.
fn row_strides(dims: &[usize]) -> Vec<usize> {
    let mut stride = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * dims[i + 1];
    }
    stride
}

/// Extract one expert's slice from a stacked flat base, in (out, inn)
/// row-major order. Layout is matched by value via [`stacked_positions`].
pub fn extract_expert_slice(
    base: &[f32],
    dims: &[usize],
    inn: usize,
    out: usize,
    experts: usize,
    e: usize,
) -> Result<Vec<f32>> {
    anyhow::ensure!(e < experts, "expert index {e} out of range (experts={experts})");
    let (pi, po, pe) = stacked_positions(dims, inn, out, experts)?;
    let stride = row_strides(dims);
    let mut slice = vec![0.0f32; inn * out];
    for i in 0..out {
        for j in 0..inn {
            let mut coord = vec![0usize; dims.len()];
            coord[pi] = j;
            coord[po] = i;
            coord[pe] = e;
            let flat: usize = coord.iter().zip(stride.iter()).map(|(c, s)| c * s).sum();
            slice[i * inn + j] = base[flat];
        }
    }
    Ok(slice)
}

/// Scatter one expert's (out, inn) row-major slice into a stacked flat base.
pub fn scatter_expert_slice(
    full: &mut [f32],
    dims: &[usize],
    inn: usize,
    out: usize,
    experts: usize,
    e: usize,
    slice: &[f32],
) -> Result<()> {
    anyhow::ensure!(e < experts, "expert index {e} out of range (experts={experts})");
    anyhow::ensure!(
        slice.len() == inn * out,
        "expert slice len {} != inn {inn} * out {out}",
        slice.len()
    );
    let (pi, po, pe) = stacked_positions(dims, inn, out, experts)?;
    let stride = row_strides(dims);
    for i in 0..out {
        for j in 0..inn {
            let mut coord = vec![0usize; dims.len()];
            coord[pi] = j;
            coord[po] = i;
            coord[pe] = e;
            let flat: usize = coord.iter().zip(stride.iter()).map(|(c, s)| c * s).sum();
            full[flat] = slice[i * inn + j];
        }
    }
    Ok(())
}

/// Locate (inn-dim, out-dim, expert-dim) positions in a 3-D stacked display
/// shape by value: `dims[pi] == inn`, `dims[po] == out`, `dims[pe] == experts`.
/// The two files of the same model have been observed with different dim
/// orders (converter/quantizer-dependent), so positions are matched, never
/// assumed. Ambiguous layouts (repeated values) fail loudly.
fn stacked_positions(dims: &[usize], inn: usize, out: usize, experts: usize) -> Result<(usize, usize, usize)> {
    anyhow::ensure!(
        dims.len() == 3,
        "stacked layout {dims:?} is not 3-D (in={inn}, out={out}, experts={experts})"
    );
    // Repeated values admit multiple assignments; refuse rather than guess.
    // (All observed stacks have distinct dims.)
    anyhow::ensure!(
        inn != out && inn != experts && out != experts,
        "stacked layout {dims:?} ambiguous for (in={inn}, out={out}, experts={experts}): repeated values"
    );
    let mut pi: Option<usize> = None;
    let mut po: Option<usize> = None;
    let mut pe: Option<usize> = None;
    for (d, &n) in dims.iter().enumerate() {
        if n == inn && pi.is_none() {
            pi = Some(d);
        } else if n == out && po.is_none() {
            po = Some(d);
        } else if n == experts && pe.is_none() {
            pe = Some(d);
        } else {
            anyhow::bail!(
                "stacked layout {:?} ambiguous for (in={inn}, out={out}, experts={experts}): no unique dim assignment",
                dims
            );
        }
    }
    match (pi, po, pe) {
        (Some(pi), Some(po), Some(pe)) => Ok((pi, po, pe)),
        _ => anyhow::bail!(
            "stacked layout {:?} incompatible with (in={inn}, out={out}, experts={experts})",
            dims
        ),
    }
}

/// Dense LoRA deltas for `W` (flat row-major, `numel` entries):
/// `delta = (alpha/rank) * B @ A` with `A: (rank, in)`, `B: (out, rank)`.
/// Dense only (`numel == inn * out`); stacked MoE tensors go through
/// [`lora_deltas_stacked`], which needs the display dims to place the folds.
pub fn lora_deltas(weights_len: usize, lora: &LoraData) -> Result<Vec<f32>> {
    let r = lora.rank;
    if r == 0 {
        anyhow::bail!("lora rank must be > 0");
    }
    if lora.a.len() % r != 0 || lora.b.len() % r != 0 {
        anyhow::bail!("lora payload lens not multiples of rank {r}");
    }
    let inn = lora.a.len() / r;
    let out = lora.b.len() / r;
    if inn == 0 || out == 0 || weights_len != inn * out {
        if inn != 0 && out != 0 && weights_len % (inn * out) == 0 {
            anyhow::bail!(
                "lora shapes (out={out}, in={inn}, rank={r}) span {n}-fold stacked numel {weights_len}: use lora_deltas_stacked with explicit display dims",
                n = weights_len / (inn * out)
            );
        }
        anyhow::bail!(
            "lora shapes (out={out}, in={inn}, rank={r}) incompatible with numel {weights_len}"
        );
    }
    let scale = (lora.alpha as f64) / (r as f64);
    let mut deltas = vec![0.0f32; weights_len];
    for i in 0..out {
        for j in 0..inn {
            let mut acc = 0.0f64;
            for k in 0..r {
                acc += lora.b[i * r + k] as f64 * lora.a[k * inn + j] as f64;
            }
            deltas[i * inn + j] = (scale * acc) as f32;
        }
    }
    Ok(deltas)
}

/// Stacked-MoE LoRA deltas: the shared pair's slice delta placed per expert
/// fold of the flat row-major base, with fold positions derived from the
/// display `dims` (matched by value via [`stacked_positions`], never assumed:
/// converter/quantizer output has been observed with different dim orders).
/// `full[coord] = slice[i*inn+j]` where `coord` puts `e` on the expert dim,
/// `i` on the dim sized `out`, `j` on the dim sized `inn`. Layout assumption
/// is behavioral, not proven here — the rank-N adapter-vs-byte proof
/// (`data/olmoe-exp-proof-*`) is the certificate; if it ever fails, revisit
/// the position mapping here.
pub fn lora_deltas_stacked(weights_len: usize, dims: &[usize], lora: &LoraData) -> Result<Vec<f32>> {
    let r = lora.rank;
    if r == 0 {
        anyhow::bail!("lora rank must be > 0");
    }
    if lora.a.len() % r != 0 || lora.b.len() % r != 0 {
        anyhow::bail!("lora payload lens not multiples of rank {r}");
    }
    let inn = lora.a.len() / r;
    let out = lora.b.len() / r;
    if inn == 0 || out == 0 || weights_len % (inn * out) != 0 {
        anyhow::bail!(
            "lora shapes (out={out}, in={inn}, rank={r}) incompatible with numel {weights_len}"
        );
    }
    let experts = weights_len / (inn * out);
    anyhow::ensure!(experts > 1, "lora_deltas_stacked needs >1 fold (got 1); use lora_deltas");
    anyhow::ensure!(
        dims.iter().product::<usize>() == weights_len,
        "lora_deltas_stacked: display dims {dims:?} product != numel {weights_len}"
    );
    let (pi, po, pe) = stacked_positions(dims, inn, out, experts)?;
    // Row-major strides over display dims.
    let mut stride = [0usize; 3];
    stride[2] = 1;
    stride[1] = dims[2];
    stride[0] = dims[1] * dims[2];
    let scale = (lora.alpha as f64) / (r as f64);
    let mut deltas = vec![0.0f32; weights_len];
    for i in 0..out {
        for j in 0..inn {
            let mut acc = 0.0f64;
            for k in 0..r {
                acc += lora.b[i * r + k] as f64 * lora.a[k * inn + j] as f64;
            }
            let d = (scale * acc) as f32;
            for e in 0..experts {
                let mut coord = [0usize; 3];
                coord[pi] = j;
                coord[po] = i;
                coord[pe] = e;
                deltas[coord[0] * stride[0] + coord[1] * stride[1] + coord[2] * stride[2]] = d;
            }
        }
    }
    Ok(deltas)
}

/// E-fold of a LoRA payload over `weights_len` (1 = dense, >1 = stacked MoE
/// experts). `None` = ragged payload (validate first). Routing helper for the
/// shape-aware call sites (verify, GGUF patching): dense folds go through
/// [`lora_deltas`], stacked folds through [`lora_deltas_stacked`].
pub fn lora_folds(weights_len: usize, lora: &LoraData) -> Option<usize> {
    if lora.rank == 0 || lora.a.len() % lora.rank != 0 || lora.b.len() % lora.rank != 0 {
        return None;
    }
    let inn = lora.a.len() / lora.rank;
    let out = lora.b.len() / lora.rank;
    if inn == 0 || out == 0 || weights_len % (inn * out) != 0 {
        return None;
    }
    Some(weights_len / (inn * out))
}

/// One truncated-SVD LoRA factorization of a dense delta:
/// `delta ≈ B @ A` with `A: (rank, in)`, `B: (out, rank)` (alpha = rank at
/// the patch layer, i.e. scale 1.0 — see `TensorPatch::lora` callers).
/// `rel_err` is the estimated Frobenius residual fraction from the captured
/// singular energy (exact for exact low-rank deltas).
#[derive(Debug, Clone, PartialEq)]
pub struct LoraFit {
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rel_err: f32,
}

/// Deterministic xorshift64* PRNG (fixed seed: fits are reproducible).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        // Box-Muller (one spare discarded; determinism over speed).
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// `C = A @ B` for row-major f64 matrices (A: m×n, B: n×k).
fn matmul_f64(a: &[f64], m: usize, n: usize, b: &[f64], k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * k];
    for i in 0..m {
        let arow = &a[i * n..(i + 1) * n];
        let crow = &mut c[i * k..(i + 1) * k];
        for (j, &av) in arow.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let brow = &b[j * k..(j + 1) * k];
            for t in 0..k {
                crow[t] += av * brow[t];
            }
        }
    }
    c
}

/// `C = Aᵀ @ B` (A: m×n, B: m×k → C: n×k).
fn matmul_t_f64(a: &[f64], m: usize, n: usize, b: &[f64], k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; n * k];
    for i in 0..m {
        let arow = &a[i * n..(i + 1) * n];
        let brow = &b[i * k..(i + 1) * k];
        for j in 0..n {
            let av = arow[j];
            if av == 0.0 {
                continue;
            }
            let crow = &mut c[j * k..(j + 1) * k];
            for t in 0..k {
                crow[t] += av * brow[t];
            }
        }
    }
    c
}

/// Thin QR by modified Gram–Schmidt (twice = reorthogonalized) for a
/// row-major m×k matrix. Columns that collapse get zeroed (rank-deficient).
fn qr_thin_f64(a: &[f64], m: usize, k: usize) -> Vec<f64> {
    let mut q = vec![0.0f64; m * k];
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for col in 0..k {
        let mut v: Vec<f64> = (0..m).map(|i| a[i * k + col]).collect();
        for _pass in 0..2 {
            for prev in &cols {
                let d: f64 = v.iter().zip(prev.iter()).map(|(x, y)| x * y).sum();
                for i in 0..m {
                    v[i] -= d * prev[i];
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-14 {
            for i in 0..m {
                v[i] /= norm;
            }
        } else {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
        for i in 0..m {
            q[i * k + col] = v[i];
        }
        cols.push(v);
    }
    q
}

/// Eigendecomposition of a small symmetric PSD matrix by cyclic Jacobi.
/// Returns (eigenvalues descending, eigenvectors as columns V[row][col]).
fn jacobi_eigh_f64(g: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = g.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let idx = |i: usize, j: usize| i * n + j;
    for _sweep in 0..100 {
        let mut off = 0.0f64;
        let mut diag_max = 0.0f64;
        for i in 0..n {
            diag_max = diag_max.max(a[idx(i, i)].abs());
            for j in (i + 1)..n {
                off += a[idx(i, j)] * a[idx(i, j)];
            }
        }
        if off.sqrt() <= 1e-13 * (diag_max + 1e-300) {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[idx(p, q)];
                if apq.abs() <= 1e-16 * (a[idx(p, p)].abs() + a[idx(q, q)].abs() + 1e-300) {
                    continue;
                }
                let app = a[idx(p, p)];
                let aqq = a[idx(q, q)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                // A := Jᵀ A J (only rows/cols p,q change).
                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[idx(k, p)];
                        let akq = a[idx(k, q)];
                        a[idx(k, p)] = c * akp - s * akq;
                        a[idx(p, k)] = a[idx(k, p)];
                        a[idx(k, q)] = s * akp + c * akq;
                        a[idx(q, k)] = a[idx(k, q)];
                    }
                }
                a[idx(p, p)] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[idx(q, q)] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[idx(p, q)] = 0.0;
                a[idx(q, p)] = 0.0;
                // V := V J (columns p,q).
                for k in 0..n {
                    let vkp = v[idx(k, p)];
                    let vkq = v[idx(k, q)];
                    v[idx(k, p)] = c * vkp - s * vkq;
                    v[idx(k, q)] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[idx(y, y)].partial_cmp(&a[idx(x, x)]).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<f64> = order.iter().map(|&i| a[idx(i, i)].max(0.0)).collect();
    let mut vecs = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..n {
            vecs[row * n + new_col] = v[row * n + old_col];
        }
    }
    (vals, vecs)
}

/// Randomized truncated-SVD LoRA fits of a dense delta (`out×inn` row-major)
/// at each requested rank (capped by min(out,inn) and the sketch width).
/// Deterministic (fixed-seed sketch). Exact (rel_err < 1e-5) whenever the
/// sketch captures the column space, in particular for deltas of rank
/// ≤ max(requested ranks).
pub fn fit_lora_candidates(
    delta: &[f32],
    out: usize,
    inn: usize,
    ranks: &[usize],
) -> Result<Vec<LoraFit>> {
    anyhow::ensure!(out > 0 && inn > 0, "fit_lora_candidates: degenerate shape {out}x{inn}");
    anyhow::ensure!(delta.len() == out * inn, "fit_lora_candidates: delta len {} != {out}x{inn}", delta.len());
    let total: f64 = delta.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if total == 0.0 || ranks.is_empty() {
        return Ok(Vec::new());
    }
    let d: Vec<f64> = delta.iter().map(|&x| x as f64).collect();
    let max_rank = *ranks.iter().max().unwrap();
    let mind = out.min(inn);
    let l = (max_rank + 4).min(mind).max(max_rank.min(mind));
    // Sketch Ω (inn×l), Y = ΔΩ, one power iteration with reorthogonalization.
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let omega: Vec<f64> = (0..inn * l).map(|_| rng.gauss()).collect();
    let y = matmul_f64(&d, out, inn, &omega, l);
    let mut q = qr_thin_f64(&y, out, l);
    {
        let z = matmul_t_f64(&d, out, inn, &q, l);
        let zq = qr_thin_f64(&z, inn, l);
        let y2 = matmul_f64(&d, out, inn, &zq, l);
        q = qr_thin_f64(&y2, out, l);
    }
    // B = QᵀΔ (l×inn); Gram eigendecomposition gives singular values/vectors.
    let bqt = matmul_f64(&transpose_f64(&q, out, l), l, out, &d, inn);
    let gram = matmul_f64(&bqt, l, inn, &transpose_f64(&bqt, l, inn), l);
    let (eigvals, eigvecs) = jacobi_eigh_f64(&gram, l);
    // UtB = Vᵀ B (l×inn): rows are Σ·Vᵀ (the A factors).
    let utb = matmul_f64(&transpose_f64(&eigvecs, l, l), l, l, &bqt, inn);
    let mut fits = Vec::new();
    let mut sorted_ranks: Vec<usize> = ranks.to_vec();
    sorted_ranks.sort_unstable();
    sorted_ranks.dedup();
    for &r in &sorted_ranks {
        if r == 0 || r > l || r > mind {
            continue;
        }
        let captured: f64 = eigvals[..r].iter().sum();
        let rel = ((total - captured).max(0.0) / total).sqrt();
        // B_lora = Q · V[:, :r] (out×r).
        let vcols: Vec<f64> = (0..out * r).map(|idx| {
            let i = idx / r;
            let kk = idx % r;
            (0..l).map(|t| q[i * l + t] * eigvecs[t * l + kk]).sum::<f64>()
        }).collect();
        let a_fit: Vec<f32> = utb[..r * inn].iter().map(|&x| x as f32).collect();
        let b_fit: Vec<f32> = vcols.iter().map(|&x| x as f32).collect();
        fits.push(LoraFit { rank: r, a: a_fit, b: b_fit, rel_err: rel as f32 });
    }
    Ok(fits)
}

fn transpose_f64(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut t = vec![0.0f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            t[j * rows + i] = a[i * cols + j];
        }
    }
    t
}

/// One sparse top-k fit: largest-|Δ| entries capturing all but `rel_err`
/// (Frobenius fraction) of the delta energy. Indices sorted ascending.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseFit {
    pub indices: Vec<u64>,
    pub deltas: Vec<f32>,
    pub rel_err: f32,
}

/// Smallest top-k (by |value|) whose residual Frobenius fraction is ≤ `tol`.
/// Always exists (k = nnz gives 0); callers budget-check the size.
pub fn fit_sparse_topk(delta: &[f32], tol: f32) -> SparseFit {
    let total: f64 = delta.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if total == 0.0 || tol >= 1.0 {
        return SparseFit { indices: Vec::new(), deltas: Vec::new(), rel_err: if total == 0.0 { 0.0 } else { 1.0 } };
    }
    // u32 indices (numel > u32::MAX is out of memory long before this point).
    let mut order: Vec<u32> = delta.iter().enumerate()
        .filter(|(_, &x)| x != 0.0)
        .map(|(i, _)| i as u32)
        .collect();
    order.sort_unstable_by(|&a, &b| {
        delta[b as usize].abs().partial_cmp(&delta[a as usize].abs()).unwrap_or(std::cmp::Ordering::Equal)
    });
    let target_captured = total * (1.0 - (tol as f64) * (tol as f64));
    let mut captured = 0.0f64;
    let mut k = 0usize;
    while k < order.len() && captured < target_captured {
        let v = delta[order[k] as usize] as f64;
        captured += v * v;
        k += 1;
    }
    let mut chosen: Vec<(u64, f32)> = order[..k].iter().map(|&i| (i as u64, delta[i as usize])).collect();
    chosen.sort_by_key(|&(i, _)| i);
    let rel = ((total - captured).max(0.0) / total).sqrt();
    SparseFit {
        indices: chosen.iter().map(|&(i, _)| i).collect(),
        deltas: chosen.iter().map(|&(_, v)| v).collect(),
        rel_err: rel as f32,
    }
}

/// Materialize any patch kind into a dense delta vector over `base`.
/// Used by load-time application and by the verify gate's drift math.
pub fn materialize_deltas(base: &[f32], p: &TensorPatch, mode_name: &str) -> Result<Vec<f32>> {
    match p.kind {
        PatchKind::Sparse => {
            let mut delta = vec![0.0f32; base.len()];
            for (&idx, &d) in p.indices.iter().zip(p.deltas.iter()) {
                delta[idx as usize] += d;
            }
            for &idx in &p.zeroed {
                delta[idx as usize] = -base[idx as usize];
            }
            Ok(delta)
        }
        PatchKind::Direction => {
            if p.is_steer() {
                // Runtime steering: no weight change. Validated structurally
                // (name parses, vector/alpha finite); dim is checked by the
                // engine against its model at generation time.
                if p.vector.as_ref().map(|v| v.is_empty()).unwrap_or(true) {
                    anyhow::bail!("mode '{mode_name}': steer patch '{}' has no vector", p.tensor);
                }
                parse_steer_target(&p.tensor)?;
                return Ok(vec![0.0f32; base.len()]);
            }
            let r = p.vector.as_ref().ok_or_else(|| {
                anyhow::anyhow!("mode '{mode_name}': direction patch '{}' has no vector", p.tensor)
            })?;
            Ok(projection_deltas(base, r, p.alpha))
        }
        PatchKind::Lora => {
            let l = p.lora.as_ref().ok_or_else(|| {
                anyhow::anyhow!("mode '{mode_name}': lora patch '{}' has no payload", p.tensor)
            })?;
            if has_expert_suffix(&p.tensor) {
                anyhow::bail!(
                    "mode '{mode_name}': per-expert patch '{}' needs F1 slicing (would otherwise broadcast to all experts); use a whole-stack patch",
                    p.tensor
                );
            }
            lora_deltas(base.len(), l)
        }
    }
}

/// Materialize any patch kind over a (possibly stacked) base with explicit
/// display `dims`. Sparse is shape-agnostic; LoRA routes dense vs stacked via
/// [`lora_folds`]; non-steer direction on stacked tensors is refused (LoRA-only
/// on experts until designed). Used by the shape-aware call sites (verify,
/// GGUF byte-patching); the in-memory apply path stays dense-only.
pub fn materialize_deltas_stacked(
    base: &[f32],
    dims: &[usize],
    p: &TensorPatch,
    mode_name: &str,
) -> Result<Vec<f32>> {
    match p.kind {
        PatchKind::Sparse | PatchKind::Direction if p.is_steer() => {
            return materialize_deltas(base, p, mode_name);
        }
        PatchKind::Direction => {
            anyhow::bail!(
                "mode '{mode_name}': direction patch '{}' on stacked tensors is refused until designed (LoRA-only on experts)",
                p.tensor
            );
        }
        _ => {}
    }
    let l = p.lora.as_ref().ok_or_else(|| {
        anyhow::anyhow!("mode '{mode_name}': lora patch '{}' has no payload", p.tensor)
    })?;
    // Per-expert patch: dense slice delta for one expert, scattered into a
    // zero full-sized delta (F1 slicing).
    if let (_, Some(e)) = split_expert_suffix(&p.tensor) {
        let r = l.rank;
        anyhow::ensure!(r > 0, "lora rank must be > 0");
        let inn = l.a.len() / r;
        let out = l.b.len() / r;
        anyhow::ensure!(
            inn > 0 && out > 0 && base.len() % (inn * out) == 0,
            "mode '{mode_name}': lora patch '{}' incompatible with numel {}",
            p.tensor,
            base.len()
        );
        let experts = base.len() / (inn * out);
        stacked_positions(dims, inn, out, experts)?;
        anyhow::ensure!(e < experts, "mode '{mode_name}': expert index {e} out of range ({experts} experts)");
        let slice = lora_deltas(inn * out, l)?;
        let mut full = vec![0.0f32; base.len()];
        scatter_expert_slice(&mut full, dims, inn, out, experts, e, &slice)?;
        return Ok(full);
    }
    match lora_folds(base.len(), l) {
        Some(1) => lora_deltas(base.len(), l),
        Some(_) => lora_deltas_stacked(base.len(), dims, l),
        None => anyhow::bail!(
            "mode '{mode_name}': lora patch '{}' incompatible with numel {}",
            p.tensor,
            base.len()
        ),
    }
}

/// Apply one patch to a single resident tensor. Dense kinds (direction, LoRA)
/// materialize from the *current* weights at load time.
fn apply_patch(v: &mut [f32], p: &TensorPatch, mode_name: &str) -> Result<usize> {
    let deltas = materialize_deltas(v, p, mode_name)?;
    let touched = match p.kind {
        PatchKind::Sparse => p.indices.len() + p.zeroed.len(),
        PatchKind::Direction | PatchKind::Lora => v.len(),
    };
    for (x, d) in v.iter_mut().zip(deltas.iter()) {
        *x += d;
    }
    Ok(touched)
}

/// Apply one mode in-memory. Returns per-tensor touched counts.
/// Steer patches touch no weights (they apply at generation time);
/// they validate structurally and report 0 touched.
pub fn apply_mode(
    weights: &mut std::collections::HashMap<String, Vec<f32>>,
    mode: &ModeFile,
) -> Result<Vec<(String, usize)>> {
    mode.validate_format()?;
    let mut touched = Vec::new();
    for p in &mode.patches {
        if p.is_steer() {
            p.validate(0)?;
            touched.push((p.tensor.clone(), 0));
            continue;
        }
        let v = weights.get_mut(&p.tensor).ok_or_else(|| {
            anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
        })?;
        p.validate(v.len())?;
        touched.push((p.tensor.clone(), apply_patch(v, p, &mode.name)?));
    }
    Ok(touched)
}

/// What a stacked mode has already written to a tensor.
#[derive(Default)]
enum Written {
    #[default]
    None,
    Sparse(std::collections::HashSet<u64>),
    /// A dense patch (direction, LoRA) rewrote the whole tensor.
    Full,
}

/// Apply a stack of modes in order; later modes win on overlap.
/// Returns a conflict log describing overwritten flat indices (or whole-tensor
/// overwrites for direction patches).
pub fn apply_stack(
    weights: &mut std::collections::HashMap<String, Vec<f32>>,
    modes: &[ModeFile],
) -> Result<Vec<String>> {
    let mut log = Vec::new();
    let mut written: std::collections::HashMap<String, Written> = std::collections::HashMap::new();
    for mode in modes {
        mode.validate_format()?;
        for p in &mode.patches {
            if p.is_steer() {
                // Runtime steering: no weight write, no conflict tracking.
                // Engines apply steer patches in mode order at generation time.
                p.validate(0)?;
                continue;
            }
            let v = weights.get_mut(&p.tensor).ok_or_else(|| {
                anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
            })?;
            p.validate(v.len())?;
            let entry = written.entry(p.tensor.clone()).or_default();
            match p.kind {
                PatchKind::Sparse => {
                    let set = match entry {
                        Written::None => {
                            *entry = Written::Sparse(std::collections::HashSet::new());
                            match entry {
                                Written::Sparse(s) => s,
                                _ => unreachable!(),
                            }
                        }
                        Written::Sparse(s) => s,
                        Written::Full => {
                            log.push(format!(
                                "{}: fully overwritten by later mode '{}' (previous dense patch)",
                                p.tensor, mode.name
                            ));
                            apply_patch(v, p, &mode.name)?;
                            continue;
                        }
                    };
                    for (&idx, &delta) in p.indices.iter().zip(p.deltas.iter()) {
                        if !set.insert(idx) {
                            log.push(format!(
                                "{}: index {} overwritten by later mode '{}'",
                                p.tensor, idx, mode.name
                            ));
                        }
                        v[idx as usize] += delta;
                    }
                    for &idx in &p.zeroed {
                        if !set.insert(idx) {
                            log.push(format!(
                                "{}: index {} overwritten by later mode '{}'",
                                p.tensor, idx, mode.name
                            ));
                        }
                        v[idx as usize] = 0.0;
                    }
                }
                PatchKind::Direction | PatchKind::Lora => {
                    match entry {
                        Written::None => {}
                        Written::Sparse(s) if s.is_empty() => {}
                        _ => {
                            log.push(format!(
                                "{}: fully overwritten by later mode '{}' (dense {:?} patch)",
                                p.tensor, mode.name, p.kind
                            ));
                        }
                    }
                    apply_patch(v, p, &mode.name)?;
                    *entry = Written::Full;
                }
            }
        }
    }
    Ok(log)
}

// ---------------------------------------------------------------------------
// Phase 2: RepE direction -> weight patch baking.
// ---------------------------------------------------------------------------

/// Rank-1 LoRA factorization of an abliteration projection: returns
/// `(A_row, B_col)` with `B = r` and `A = -(r^T W)`, so that with lora
/// alpha the materialized delta equals the projection delta
/// `-alpha * r * (r^T W)`. Lets a RepE direction ship as a standard
/// rank-1 adapter instead of a sparse patch.
pub fn lora_from_projection(weights: &[f32], direction: &[f32], alpha: f32) -> (Vec<f32>, Vec<f32>) {
    let out = direction.len().max(1);
    let inn = weights.len() / out.max(1);
    let mut rtw = vec![0.0f64; inn];
    for i in 0..out {
        let r = direction[i] as f64;
        if r == 0.0 {
            continue;
        }
        for j in 0..inn {
            rtw[j] += r * weights[i * inn + j] as f64;
        }
    }
    let a: Vec<f32> = rtw.into_iter().map(|x| (-(alpha as f64) * x) as f32).collect();
    (a, direction.to_vec())
}

/// Bake a residual-stream direction into a residual-writing weight matrix.
///
/// For `W` with shape `[out, in]` (row-major flat) mapping into the residual
/// stream, and unit direction `r_hat` of dim `out`, applies the abliteration
/// projection `W' = (I - alpha * r r^T) W`, i.e.
/// `delta[i*in+j] = -alpha * r[i] * (r^T W)[j]`.
///
/// Only `|delta| >= threshold` entries are kept, so the resulting patch stays
/// small, diffable, and per-neuron sparse. `alpha=1.0` is full removal;
/// smaller values allow fluency-preserving partial edits (cf. ACT lambda).
pub fn bake_projection_patch(
    tensor: &str,
    shape: &[usize],
    weights: &[f32],
    direction: &[f32],
    alpha: f32,
    threshold: f32,
) -> Result<TensorPatch> {
    if shape.len() != 2 {
        anyhow::bail!(
            "bake_projection_patch for '{tensor}': expected 2-D [out,in], got shape {shape:?}"
        );
    }
    let (out, inn) = (shape[0], shape[1]);
    if weights.len() != out * inn {
        anyhow::bail!(
            "bake_projection_patch for '{tensor}': weights len {} != {out}x{inn}",
            weights.len()
        );
    }
    if direction.len() != out {
        anyhow::bail!(
            "bake_projection_patch for '{tensor}': direction dim {} != out_features {out}",
            direction.len()
        );
    }
    let dense = projection_deltas(weights, direction, alpha);
    let mut indices = Vec::new();
    let mut deltas = Vec::new();
    for (i, &d) in dense.iter().enumerate() {
        if (d as f64).abs() >= threshold as f64 {
            indices.push(i as u64);
            deltas.push(d);
        }
    }
    Ok(TensorPatch::sparse(tensor, indices, deltas, Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fidelity_report_roundtrips_on_mode() {
        let mut m = ModeFile::new("f", "x");
        m.fidelity = Some(FidelityReport {
            prompts: 4,
            agreement: 0.9,
            base_ppl: 5.0,
            patched_ppl: 5.1,
            ppl_delta_frac: 0.02,
            seed: 42,
            passed: true,
            backend: "llama-cpp-2".to_string(),
            backend_version: Some("0.1.161".to_string()),
            gguf_architecture: Some("olmoe".to_string()),
            prompt_texts: vec!["p1".to_string()],
            calibration_sha256: Some("ab".to_string()),
        });
        let text = serde_json::to_string(&m).unwrap();
        let back: ModeFile = serde_json::from_str(&text).unwrap();
        assert_eq!(m, back);
        // Legacy reports (no provenance fields) still parse with defaults.
        let legacy: ModeFile = serde_json::from_str(
            r#"{"name":"l","base_sha256":"x","format_version":2,"patches":[],"fidelity":{"prompts":1,"agreement":1.0,"base_ppl":2.0,"patched_ppl":2.0,"ppl_delta_frac":0.0,"seed":42,"passed":true}}"#,
        )
        .unwrap();
        let lf = legacy.fidelity.unwrap();
        assert!(lf.backend.is_empty() && lf.backend_version.is_none() && lf.prompt_texts.is_empty());
        // And files without the field (all existing v1/v2 files) still parse.
        let bare: ModeFile = serde_json::from_str(
            r#"{"name":"b","base_sha256":"x","format_version":1,"patches":[]}"#,
        )
        .unwrap();
        assert_eq!(bare.fidelity, None);
    }

    #[test]
    fn stats_basic() {
        let s = compute_stats("t", &[2, 2], "F32", &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.count, 4);
        assert!((s.mean - 2.5).abs() < 1e-6);
        assert!((s.min - 1.0).abs() < 1e-9);
        assert!((s.max - 4.0).abs() < 1e-9);
        assert_eq!(s.sparsity_zero, 0.0);
    }

    #[test]
    fn stats_empty_and_sparse() {
        let s = compute_stats("e", &[], "F32", &[]);
        assert_eq!(s.count, 0);
        let s2 = compute_stats("z", &[3], "F32", &[0.0, 0.0, 2.0]);
        assert!((s2.sparsity_zero - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn mode_apply_and_stack_conflicts() {
        let mut w = std::collections::HashMap::new();
        w.insert("a".to_string(), vec![1.0, 1.0, 1.0]);
        let m1 = ModeFile {
            name: "m1".into(),
            base_sha256: "x".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("a", vec![0], vec![1.0], vec![])],
            fidelity: None,
        };
        let m2 = ModeFile {
            name: "m2".into(),
            base_sha256: "x".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("a", vec![0], vec![10.0], vec![2])],
            fidelity: None,
        };
        let log = apply_stack(&mut w, &[m1, m2]).unwrap();
        assert_eq!(w["a"], vec![12.0, 1.0, 0.0]);
        assert_eq!(log.len(), 1);
        assert!(log[0].contains("overwritten"));
    }

    #[test]
    fn mode_rejects_bad_version_and_oob() {
        let mut w = std::collections::HashMap::new();
        w.insert("a".to_string(), vec![0.0]);
        let mut bad = ModeFile::new("bad", "x");
        bad.format_version = 999;
        assert!(apply_mode(&mut w, &bad).is_err());
        let oob = ModeFile {
            name: "o".into(),
            base_sha256: "x".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("a", vec![99], vec![1.0], vec![])],
            fidelity: None,
        };
        assert!(apply_mode(&mut w, &oob).is_err());
    }

    #[test]
    fn bake_projection_removes_direction() {
        // W = I_2, r = [1,0] -> W' rows: row0 zeroed, row1 kept.
        let w = vec![1.0, 0.0, 0.0, 1.0];
        let p = bake_projection_patch("m", &[2, 2], &w, &[1.0, 0.0], 1.0, 1e-9).unwrap();
        // delta should be [-1 at (0,0)], everything else 0 -> single entry.
        assert_eq!(p.indices, vec![0]);
        assert!((p.deltas[0] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn bake_threshold_sparsifies() {
        let w = vec![1.0, 0.0, 0.0, 1.0];
        // Huge threshold -> empty patch (still valid, zero touched).
        let p = bake_projection_patch("m", &[2, 2], &w, &[1.0, 0.0], 1.0, 10.0).unwrap();
        assert!(p.indices.is_empty());
    }

    #[test]
    fn direction_apply_matches_manual_projection() {
        // W = I_2, r = [1,0], alpha 1 -> row0 zeroed, row1 kept.
        let mut w = std::collections::HashMap::new();
        w.insert("m".to_string(), vec![1.0, 0.0, 0.0, 1.0]);
        let mode = ModeFile {
            name: "d".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::direction("m", vec![1.0, 0.0], 1.0, None)],
            fidelity: None,
        };
        let touched = apply_mode(&mut w, &mode).unwrap();
        assert_eq!(touched, vec![("m".to_string(), 4)]);
        assert_eq!(w["m"], vec![0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn direction_validates_dim_and_rule() {
        let bad_dim = TensorPatch::direction("m", vec![1.0, 0.0, 0.0], 1.0, None);
        assert!(bad_dim.validate(4).is_err());
        let mut bad_rule = TensorPatch::direction("m", vec![1.0, 0.0], 1.0, None);
        bad_rule.rule = Some("steer-add".to_string());
        assert!(bad_rule.validate(4).is_err());
        let mut mixed = TensorPatch::direction("m", vec![1.0, 0.0], 1.0, None);
        mixed.indices = vec![0];
        mixed.deltas = vec![1.0];
        assert!(mixed.validate(4).is_err());
        let ok = TensorPatch::direction("m", vec![1.0, 0.0], 0.5, None);
        assert!(ok.validate(4).is_ok());
    }

    #[test]
    fn stack_logs_full_overwrites() {
        let mut w = std::collections::HashMap::new();
        w.insert("a".to_string(), vec![1.0, 0.0, 0.0, 1.0]);
        let m1 = ModeFile {
            name: "m1".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::sparse("a", vec![0], vec![5.0], vec![])],
            fidelity: None,
        };
        let m2 = ModeFile {
            name: "m2".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::direction("a", vec![0.0, 1.0], 1.0, None)],
            fidelity: None,
        };
        let log = apply_stack(&mut w, &[m1, m2]).unwrap();
        assert_eq!(log.len(), 1);
        assert!(log[0].contains("fully overwritten") && log[0].contains("m2"));
        // Direction applied after the sparse add.
        assert!((w["a"][0] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn v1_json_loads_without_kind() {
        // A v1 file has no `kind`/`vector` fields: must parse as sparse.
        let text = r#"{"name":"v","base_sha256":"x","format_version":1,
            "patches":[{"tensor":"a","indices":[2],"deltas":[0.5]}]}"#;
        let m: ModeFile = serde_json::from_str(text).unwrap();
        assert_eq!(m.patches[0].kind, PatchKind::Sparse);
        let mut w = std::collections::HashMap::new();
        w.insert("a".to_string(), vec![1.0, 1.0, 1.0]);
        apply_mode(&mut w, &m).unwrap();
        assert_eq!(w["a"], vec![1.0, 1.0, 1.5]);
    }

    #[test]
    fn v2_direction_roundtrips() {        let m = ModeFile {
            name: "d".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::direction(
                "a",
                vec![0.0, 1.0],
                0.3,
                Some(DirectionProvenance {
                    concept: "t".into(),
                    method: "top-pc".into(),
                    mean_cosine: 0.9,
                    activation_key: "b.1".into(),
                    seed: 7,
                }),
            )],
            fidelity: None,
        };
        let text = serde_json::to_string_pretty(&m).unwrap();
        assert!(text.contains("\"direction\""));
        let back: ModeFile = serde_json::from_str(&text).unwrap();
        assert_eq!(m, back);
    }

    #[test]
    fn lora_apply_matches_hand_matmul() {
        // W = I_2, B = [[1],[0]] (out=2, r=1), A = [[2, 3]] (r=1, in=2),
        // alpha=2 -> delta = (2/1) * B@A = [[4,6],[0,0]].
        let mut w = std::collections::HashMap::new();
        w.insert("m".to_string(), vec![1.0, 0.0, 0.0, 1.0]);
        let mode = ModeFile {
            name: "l".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::lora("m", 1, 2.0, vec![2.0, 3.0], vec![1.0, 0.0])],
            fidelity: None,
        };
        let touched = apply_mode(&mut w, &mode).unwrap();
        assert_eq!(touched, vec![("m".to_string(), 4)]);
        assert_eq!(w["m"], vec![5.0, 6.0, 0.0, 1.0]);
    }

    #[test]
    fn fit_lora_recovers_exact_low_rank() {
        // Delta = B0@A0 exactly (rank 2), 6x5.
        let a0 = vec![1.0f32, 0.0, 2.0, -1.0, 0.5, 0.0, 1.0, 1.0, -2.0, 0.0];
        let b0 = vec![1.0f32, 2.0, 0.0, -1.0, 3.0, 0.0, 2.0, -1.0, 1.0, 1.0, -2.0, 0.0];
        let (out, inn) = (6usize, 5usize);
        let mut delta = vec![0.0f32; out * inn];
        for i in 0..out {
            for j in 0..inn {
                delta[i * inn + j] = b0[i * 2] * a0[j] + b0[i * 2 + 1] * a0[5 + j];
            }
        }
        let fits = fit_lora_candidates(&delta, out, inn, &[1, 2, 4]).unwrap();
        assert_eq!(fits.len(), 3);
        let total: f64 = delta.iter().map(|&x| (x as f64).powi(2)).sum();
        for f in &fits {
            // Materialize B@A (alpha=rank => scale 1) and measure exactly.
            let l = LoraData { rank: f.rank, alpha: f.rank as f32, a: f.a.clone(), b: f.b.clone() };
            let rec = lora_deltas(out * inn, &l).unwrap();
            let resid: f64 = rec.iter().zip(delta.iter()).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let exact_rel = (resid / total).sqrt() as f32;
            assert!(exact_rel <= f.rel_err + 0.05, "rank {} exact {exact_rel} vs est {}", f.rank, f.rel_err);
            if f.rank >= 2 {
                assert!(exact_rel < 1e-4, "rank {} exact rel {exact_rel}", f.rank);
            }
        }
        // Rank-1 residual must be large (delta is genuinely rank 2).
        assert!(fits[0].rel_err > 0.1);
    }

    #[test]
    fn fit_sparse_topk_captures_energy() {
        let delta = vec![3.0f32, 0.0, 4.0, 0.0, 0.0, 12.0];
        let f = fit_sparse_topk(&delta, 0.6);
        // Energies: 9+16+144=169. k=1 (12) -> resid sqrt(25/169)=0.385 <= 0.6.
        assert_eq!(f.indices, vec![5]);
        assert_eq!(f.deltas, vec![12.0]);
        assert!((f.rel_err - 0.3846).abs() < 0.01);
        let f0 = fit_sparse_topk(&delta, 0.0);
        assert_eq!(f0.indices.len(), 3);
        assert_eq!(f0.rel_err, 0.0);
        let fz = fit_sparse_topk(&[0.0, 0.0], 0.1);
        assert!(fz.indices.is_empty() && fz.rel_err == 0.0);
    }

    #[test]
    fn lora_stacked_broadcast_follows_display_dims() {
        // in=3, out=4, rank 2, alpha 1, E=2 experts.
        // A rows [1,0,0],[0,1,0]; B rows [1,2],[3,4],[5,6],[7,8].
        // Slice delta = B@A = [[1,2,0],[3,4,0],[5,6,0],[7,8,0]] (row-major S).
        let a = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let lora = LoraData { rank: 2, alpha: 2.0, a, b };
        let s = vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 5.0, 6.0, 0.0, 7.0, 8.0, 0.0];
        assert_eq!(lora_folds(24, &lora), Some(2));
        assert_eq!(lora_folds(12, &lora), Some(1));
        assert_eq!(lora_deltas(12, &lora).unwrap(), s);
        // [in, out, E] order (expert fastest): S[i][j] at flat j*8+i*2+e.
        let d1 = lora_deltas_stacked(24, &[3, 4, 2], &lora).unwrap();
        let mut expect = vec![0.0f32; 24];
        for i in 0..4 {
            for j in 0..3 {
                let v = s[i * 3 + j];
                expect[j * 8 + i * 2] = v;
                expect[j * 8 + i * 2 + 1] = v;
            }
        }
        assert_eq!(d1, expect);
        // [E, out, in] order (expert slowest): full[e*12 + k] = S[k].
        let d2 = lora_deltas_stacked(24, &[2, 4, 3], &lora).unwrap();
        let mut expect2 = vec![0.0f32; 24];
        for e in 0..2 {
            for (k, &v) in s.iter().enumerate() {
                expect2[e * 12 + k] = v;
            }
        }
        assert_eq!(d2, expect2);
        // Ambiguous (repeated values), non-3-D, and E==1 all fail loudly.
        assert!(lora_deltas_stacked(8, &[2, 2, 2], &lora).is_err());
        assert!(lora_deltas_stacked(24, &[3, 4], &lora).is_err());
        assert!(lora_deltas_stacked(12, &[3, 4, 1], &lora).is_err());
        // Dense entry point directs stacked shapes to the stacked variant.
        assert!(lora_deltas(24, &lora).is_err());
        assert!(lora_deltas(7, &lora).is_err());
    }

    #[test]
    fn expert_suffix_detected_and_routed() {
        assert!(has_expert_suffix("blk.5.ffn_down_exps.weight.E17"));
        assert!(has_expert_suffix("blk.0.ffn_gate_exps.weight.E0"));
        assert!(!has_expert_suffix("blk.5.ffn_down_exps.weight"));
        assert!(!has_expert_suffix("blk.5.ffn_down.weight"));
        assert!(!has_expert_suffix("blk.5.ffn_down_exps.weight.Ex"));
        assert!(!has_expert_suffix("blk.5.ffn_gate.weight.E1"));
        let (base, idx) = split_expert_suffix("blk.5.ffn_down_exps.weight.E17");
        assert_eq!((base.as_str(), idx), ("blk.5.ffn_down_exps.weight", Some(17)));
        assert_eq!(split_expert_suffix("blk.5.ffn_down.weight"), ("blk.5.ffn_down.weight".to_string(), None));
        // .E patches validate structurally (E-bound enforced at slicing).
        let p = TensorPatch::lora("blk.5.ffn_down_exps.weight.E17", 2, 1.0, vec![0.5; 4], vec![0.5; 4]);
        assert!(p.validate(134217728).is_ok());
        // Dense materialize refuses .E (would broadcast); stacked materialize
        // places one expert's slice. Case: in=3, out=4, rank=1, E=2,
        // dims [3,4,2], A=[1,0,0], B=[1,0,0,0], alpha=2
        // -> slice [[2,0,0],[0,0,0],[0,0,0],[0,0,0]] at expert 1 (flat index 1).
        let q = TensorPatch::lora("blk.0.ffn_down_exps.weight.E1", 1, 2.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0, 0.0]);
        let zero24 = vec![0.0f32; 24];
        assert!(materialize_deltas(&zero24, &q, "m").is_err());
        let d = materialize_deltas_stacked(&zero24, &[3, 4, 2], &q, "m").unwrap();
        let mut expect = vec![0.0f32; 24];
        expect[1] = 2.0;
        assert_eq!(d, expect);
        // Out-of-range expert index fails loudly.
        let bad = TensorPatch::lora("blk.0.ffn_down_exps.weight.E9", 1, 2.0, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0, 0.0]);
        assert!(materialize_deltas_stacked(&zero24, &[3, 4, 2], &bad, "m").is_err());
    }

    #[test]
    fn lora_validates_shapes() {
        let good = TensorPatch::lora("m", 2, 1.0, vec![1.0; 2 * 3], vec![1.0; 4 * 2]);
        assert!(good.validate(4 * 3).is_ok());
        let mut bad_rank = TensorPatch::lora("m", 0, 1.0, vec![], vec![]);
        assert!(bad_rank.validate(4).is_err());
        bad_rank.lora.as_mut().unwrap().rank = 2;
        let bad_len = TensorPatch::lora("m", 2, 1.0, vec![1.0; 5], vec![1.0; 8]);
        assert!(bad_len.validate(12).is_err());
        let bad_numel = TensorPatch::lora("m", 2, 1.0, vec![1.0; 6], vec![1.0; 8]);
        assert!(bad_numel.validate(10).is_err()); // 3*4=12 != 10
        let mut mixed = TensorPatch::lora("m", 1, 1.0, vec![1.0], vec![1.0]);
        mixed.indices = vec![0];
        assert!(mixed.validate(1).is_err());
    }

    #[test]
    fn lora_stack_conflicts_as_full() {
        let mut w = std::collections::HashMap::new();
        w.insert("a".to_string(), vec![1.0, 0.0, 0.0, 1.0]);
        let m1 = ModeFile {
            name: "m1".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::lora("a", 1, 1.0, vec![1.0, 0.0], vec![0.0, 1.0])],
            fidelity: None,
        };
        let m2 = ModeFile {
            name: "m2".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::sparse("a", vec![0], vec![9.0], vec![])],
            fidelity: None,
        };
        let log = apply_stack(&mut w, &[m1, m2]).unwrap();
        assert_eq!(log.len(), 1);
        assert!(log[0].contains("fully overwritten") && log[0].contains("m2"));
    }

    #[test]
    fn lora_json_roundtrips_with_kind() {
        let m = ModeFile {
            name: "l".into(),
            base_sha256: "x".into(),
            format_version: 2,
            patches: vec![TensorPatch::lora("a", 2, 16.0, vec![0.5; 4], vec![0.5; 6])],
            fidelity: None,
        };
        let text = serde_json::to_string_pretty(&m).unwrap();
        assert!(text.contains("\"lora\""));
        let back: ModeFile = serde_json::from_str(&text).unwrap();
        assert_eq!(m, back);
        assert_eq!(back.patches[0].kind, PatchKind::Lora);
    }

    #[test]
    fn steer_target_parses_and_rejects() {
        let (l, s) = parse_steer_target("blocks.5.resid_post").unwrap();
        assert_eq!(l, 5);
        assert_eq!(s, Stream::ResidPost);
        assert!(parse_steer_target("blocks.x.resid_post").is_err());
        assert!(parse_steer_target("model.layers.5.weight").is_err());
        assert!(parse_steer_target("blocks.5.attn_out").is_err());
    }

    #[test]
    fn steer_validate_needs_no_numel() {
        // numel is irrelevant for steer (activation stream, not a weight).
        let p = TensorPatch::steer("blocks.2.resid_mid", vec![0.1, -0.2], 1.5, None);
        assert!(p.is_steer());
        assert!(p.validate(0).is_ok());
        assert!(p.validate(999).is_ok());
        let mut bad = TensorPatch::steer("blocks.2.resid_mid", vec![], 1.5, None);
        assert!(bad.validate(0).is_err());
        bad = TensorPatch::steer("nope", vec![1.0], 1.5, None);
        assert!(bad.validate(0).is_err());
        bad = TensorPatch::steer("blocks.2.resid_mid", vec![f32::NAN], 1.5, None);
        assert!(bad.validate(0).is_err());
        // Non-steer direction still needs a compatible numel.
        let d = TensorPatch::direction("w", vec![1.0, 0.0], 1.0, None);
        assert!(!d.is_steer());
        assert!(d.validate(4).is_ok());
        assert!(d.validate(3).is_err());
    }

    #[test]
    fn extract_steering_filters_and_orders() {
        let m = ModeFile {
            name: "m".into(),
            base_sha256: "x".into(),
            format_version: 2,
            fidelity: None,
            patches: vec![
                TensorPatch::sparse("w", vec![0], vec![1.0], vec![]),
                TensorPatch::steer("blocks.1.resid_post", vec![0.5; 4], 2.0, None),
                TensorPatch::direction("w2", vec![1.0, 0.0], 1.0, None),
            ],
        };
        let s = extract_steering(&[m]).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].layer, 1);
        assert_eq!(s[0].stream, Stream::ResidPost);
        assert_eq!(s[0].vector, vec![0.5; 4]);
        assert_eq!(s[0].alpha, 2.0);
    }
}

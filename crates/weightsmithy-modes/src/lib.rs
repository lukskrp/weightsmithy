//! Modes system: create, save, load, stack named weight states.
//! Files are JSON (diffable, versionable). Applied in-memory only.
//!
//! Phase 2 adds fluency-gated verification: every mode must pass base-id
//! binding, bounds checks, and drift budgets before it is accepted.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use weightsmithy_core::ModeFile;

pub fn save(mode: &ModeFile, path: &Path) -> Result<()> {
    mode.validate_format()?;
    let json = serde_json::to_string_pretty(mode).context("serializing mode")?;
    std::fs::write(path, json).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

pub fn load(path: &Path) -> Result<ModeFile> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mode: ModeFile = serde_json::from_str(&text).context("parsing mode JSON")?;
    mode.validate_format()?;
    Ok(mode)
}

/// Verify a mode targets the given base id. Comparison is exact;
/// callers pass `weights.base_id()`.
pub fn verify_base(mode: &ModeFile, base_id: &str) -> Result<()> {
    if mode.base_sha256 != base_id && mode.base_sha256 != strip_prefix(base_id) {
        anyhow::bail!(
            "mode '{}' targets base '{}' but loaded base is '{}'",
            mode.name,
            mode.base_sha256,
            base_id
        );
    }
    Ok(())
}

fn strip_prefix(s: &str) -> &str {
    s.strip_prefix("sha256:").unwrap_or(s)
}

/// Fluency / safety budgets for `verify`. Tuned for tiny models; real
/// models get stricter budgets per tensor in a later milestone.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifyBudgets {
    /// Max fraction of a tensor's elements a sparse mode may touch.
    /// Dense kinds (direction, LoRA) are exempt — judged by bytes + drift.
    pub max_touched_fraction: f32,
    /// Max absolute single-element delta.
    pub max_abs_delta: f32,
    /// Max relative L2 norm drift per tensor (|W'-W| / |W|).
    pub max_norm_drift: f32,
    /// Max mode file size in bytes. `None` disables (in-memory checks).
    /// This is the colleague-test budget: no mode may approach model size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
}

impl Default for VerifyBudgets {
    fn default() -> Self {
        Self { max_touched_fraction: 0.5, max_abs_delta: 5.0, max_norm_drift: 0.5, max_bytes: None }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifyReport {
    pub mode: String,
    pub base_id: String,
    pub tensors: Vec<VerifyTensor>,
    pub passed: bool,
    /// On-disk size that was checked against `max_bytes` (`None` = not checked).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_bytes: Option<u64>,
    /// File-level failures (e.g. byte budget). Per-tensor reasons live below.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_reasons: Vec<String>,
}

/// Common-prefix fraction of two greedy token streams: 1.0 = identical.
/// Late-diverging generations (the surgical-edit signature) score high;
/// early divergence scores low.
pub fn token_agreement(a: &[u32], b: &[u32]) -> f32 {
    let n = a.len().max(b.len());
    if n == 0 {
        return 1.0;
    }
    let mut same = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        if x != y {
            break;
        }
        same += 1;
    }
    same as f32 / n as f32
}

/// Verify a mode file on disk: base binding, per-tensor budgets, file size.
pub fn verify_file(
    path: &Path,
    base_id: &str,
    weights: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    budgets: &VerifyBudgets,
) -> Result<VerifyReport> {
    let bytes = std::fs::metadata(path)
        .with_context(|| format!("statting {}", path.display()))?
        .len();
    let mode = load(path)?;
    let mut rep = verify(&mode, base_id, weights, budgets)?;
    rep.file_bytes = Some(bytes);
    if let Some(max) = budgets.max_bytes {
        if bytes > max {
            rep.file_reasons.push(format!("file_bytes {bytes} > budget {max}"));
            rep.passed = false;
        }
    }
    Ok(rep)
}

/// Import a standard PEFT LoRA adapter into `lora` patches (rank taken from
/// each A matrix, alpha passed in — usually the adapter's `lora_alpha`).
/// Accepts keys like `model.layers.0.self_attn.q_proj.lora_A.weight`, with or
/// without a `base_model.model.` prefix. The `.lora_A` / `.lora_B` infix is
/// stripped, leaving the full base tensor name (`...q_proj.weight`), which is
/// what the base weight map is keyed by. Every A must have its B and vice
/// versa; ranks must be consistent per tensor (PEFT uses one global rank,
/// but this is checked per tensor so mixed-rank adapters fail loudly).
pub fn import_lora(
    adapter: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    lora_alpha: f32,
) -> Result<Vec<weightsmithy_core::TensorPatch>> {
    use std::collections::BTreeMap;
    use weightsmithy_core::TensorPatch;
    if !lora_alpha.is_finite() || lora_alpha == 0.0 {
        anyhow::bail!("lora alpha must be finite and non-zero, got {lora_alpha}");
    }
    // (base tensor name) -> (A, B) slots.
    let mut grouped: BTreeMap<String, (Option<(Vec<usize>, Vec<f32>)>, Option<(Vec<usize>, Vec<f32>)>)> =
        BTreeMap::new();
    for (name, (shape, data)) in adapter {
        let stripped = name.strip_prefix("base_model.model.").unwrap_or(name);
        // Strip the LoRA infix but keep the trailing `.weight`: base weight
        // maps are keyed by full tensor names (`...q_proj.weight`).
        let (base, is_a) = if let Some(b) = stripped.strip_suffix(".lora_A.weight") {
            (format!("{b}.weight"), true)
        } else if let Some(b) = stripped.strip_suffix(".lora_B.weight") {
            (format!("{b}.weight"), false)
        } else {
            anyhow::bail!(
                "adapter key '{name}' is not a LoRA A/B weight (expected '*.lora_A.weight' / '*.lora_B.weight')"
            );
        };
        let entry = grouped.entry(base).or_insert((None, None));
        let slot = if is_a { &mut entry.0 } else { &mut entry.1 };
        if slot.is_some() {
            anyhow::bail!("duplicate LoRA slot for '{name}'");
        }
        *slot = Some((shape.clone(), data.clone()));
    }
    if grouped.is_empty() {
        anyhow::bail!("adapter contains no lora_A/lora_B weights");
    }
    let mut patches = Vec::new();
    for (tensor, (a, b)) in grouped {
        let (a_shape, a_data) =
            a.with_context(|| format!("tensor '{tensor}': lora_A missing its lora_B"))?;
        let (b_shape, b_data) =
            b.with_context(|| format!("tensor '{tensor}': lora_B missing its lora_A"))?;
        if a_shape.len() != 2 || b_shape.len() != 2 {
            anyhow::bail!(
                "tensor '{tensor}': LoRA factors must be 2-D, got A={a_shape:?} B={b_shape:?}"
            );
        }
        let (r, inn) = (a_shape[0], a_shape[1]);
        let out = b_shape[0];
        if r == 0 || inn == 0 || out == 0 {
            anyhow::bail!("tensor '{tensor}': degenerate LoRA shapes A={a_shape:?} B={b_shape:?}");
        }
        if b_shape[1] != r {
            anyhow::bail!(
                "tensor '{tensor}': B inner dim {} != rank {r} (A says rank {r})",
                b_shape[1]
            );
        }
        patches.push(TensorPatch::lora(&tensor, r, lora_alpha, a_data, b_data));
    }
    Ok(patches)
}

/// Map a base tensor name to the GGUF name llama.cpp expects in adapter files.
/// HF Llama names (`model.layers.{i}.*`) map to GGUF names (`blk.{i}.*`);
/// anything else passes through unchanged (works when modes were baked
/// against a GGUF base, and fails loudly inside llama.cpp otherwise).
pub fn gguf_adapter_name(name: &str) -> String {
    // model.layers.{i}.self_attn.{q,k,v,o}_proj.weight -> blk.{i}.attn_{q,k,v,output}.weight
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let mut it = rest.splitn(2, '.');
        if let (Some(idx), Some(tail)) = (it.next(), it.next()) {
            let mapped = match tail {
                "self_attn.q_proj.weight" => Some(format!("blk.{idx}.attn_q.weight")),
                "self_attn.k_proj.weight" => Some(format!("blk.{idx}.attn_k.weight")),
                "self_attn.v_proj.weight" => Some(format!("blk.{idx}.attn_v.weight")),
                "self_attn.o_proj.weight" => Some(format!("blk.{idx}.attn_output.weight")),
                "self_attn.q_norm.weight" => Some(format!("blk.{idx}.attn_q_norm.weight")),
                "self_attn.k_norm.weight" => Some(format!("blk.{idx}.attn_k_norm.weight")),
                "mlp.gate_proj.weight" => Some(format!("blk.{idx}.ffn_gate.weight")),
                "mlp.up_proj.weight" => Some(format!("blk.{idx}.ffn_up.weight")),
                "mlp.down_proj.weight" => Some(format!("blk.{idx}.ffn_down.weight")),
                "mlp.gate.weight" => Some(format!("blk.{idx}.ffn_gate_inp.weight")),
                "input_layernorm.weight" => Some(format!("blk.{idx}.attn_norm.weight")),
                "post_attention_layernorm.weight" => Some(format!("blk.{idx}.ffn_norm.weight")),
                _ => None,
            };
            if let Some(m) = mapped {
                return m;
            }
            // MoE per-expert linears (e.g. OLMoE): one HF tensor per expert,
            // one stacked GGUF tensor per layer. Forward maps to the stacked
            // name with the F1 per-expert suffix:
            // model.layers.{i}.mlp.experts.{e}.down_proj.weight
            //   -> blk.{i}.ffn_down_exps.weight.E{e}
            if let Some(exp_rest) = tail.strip_prefix("mlp.experts.") {
                let mut eit = exp_rest.splitn(2, '.');
                if let (Some(e), Some(leaf)) = (eit.next(), eit.next()) {
                    if e.parse::<usize>().is_ok() {
                        let stack = match leaf {
                            "gate_proj.weight" => Some("ffn_gate_exps"),
                            "up_proj.weight" => Some("ffn_up_exps"),
                            "down_proj.weight" => Some("ffn_down_exps"),
                            _ => None,
                        };
                        if let Some(s) = stack {
                            return format!("blk.{idx}.{s}.weight.E{e}");
                        }
                    }
                }
            }
        }
    }
    if name == "model.embed_tokens.weight" {
        return "token_embd.weight".to_string();
    }
    if name == "model.norm.weight" {
        return "output_norm.weight".to_string();
    }
    if name == "lm_head.weight" {
        return "output.weight".to_string();
    }
    name.to_string()
}

/// Inverse of [`gguf_adapter_name`]: GGUF adapter tensor base name back to the
/// HF name v2 modes use. Returns `None` for names with no HF counterpart
/// (already-GGUF or unknown names pass through unchanged by the caller).
pub fn gguf_to_hf_adapter_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let mut it = rest.splitn(2, '.');
        if let (Some(idx), Some(tail)) = (it.next(), it.next()) {
            let mapped = match tail {
                "attn_q.weight" => Some(format!("model.layers.{idx}.self_attn.q_proj.weight")),
                "attn_k.weight" => Some(format!("model.layers.{idx}.self_attn.k_proj.weight")),
                "attn_v.weight" => Some(format!("model.layers.{idx}.self_attn.v_proj.weight")),
                "attn_output.weight" => Some(format!("model.layers.{idx}.self_attn.o_proj.weight")),
                "attn_q_norm.weight" => Some(format!("model.layers.{idx}.self_attn.q_norm.weight")),
                "attn_k_norm.weight" => Some(format!("model.layers.{idx}.self_attn.k_norm.weight")),
                "ffn_gate.weight" => Some(format!("model.layers.{idx}.mlp.gate_proj.weight")),
                "ffn_up.weight" => Some(format!("model.layers.{idx}.mlp.up_proj.weight")),
                "ffn_down.weight" => Some(format!("model.layers.{idx}.mlp.down_proj.weight")),
                "ffn_gate_inp.weight" => Some(format!("model.layers.{idx}.mlp.gate.weight")),
                "attn_norm.weight" => Some(format!("model.layers.{idx}.input_layernorm.weight")),
                "ffn_norm.weight" => {
                    Some(format!("model.layers.{idx}.post_attention_layernorm.weight"))
                }
                // Stacked expert tensors are one-to-many (one GGUF stack =
                // N HF per-expert tensors): no single HF counterpart.
                // Per-expert F1 suffixes below map back individually.
                "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => None,
                _ => None,
            };
            if mapped.is_some() {
                return mapped;
            }
            // F1 per-expert suffix: blk.{i}.ffn_down_exps.weight.E{e} ->
            // model.layers.{i}.mlp.experts.{e}.down_proj.weight
            for (stack, leaf) in [
                ("ffn_gate_exps", "gate_proj"),
                ("ffn_up_exps", "up_proj"),
                ("ffn_down_exps", "down_proj"),
            ] {
                let prefix = format!("{stack}.weight.E");
                if let Some(e) = tail.strip_prefix(prefix.as_str()) {
                    if e.parse::<usize>().is_ok() {
                        return Some(format!(
                            "model.layers.{idx}.mlp.experts.{e}.{leaf}.weight"
                        ));
                    }
                    return None;
                }
            }
        }
    }
    if name == "token_embd.weight" {
        return Some("model.embed_tokens.weight".to_string());
    }
    if name == "output_norm.weight" {
        return Some("model.norm.weight".to_string());
    }
    if name == "output.weight" {
        return Some("lm_head.weight".to_string());
    }
    None
}

/// True for MoE router tensors (`mlp.gate` / `ffn_gate_inp`), in either naming.
/// Router edits are refused (policy): routing is a different intervention
/// class from editing experts — same reasoning as the component-output
/// steering refusal. Callers refuse at load/import time with a clear error.
pub fn is_router_tensor(name: &str) -> bool {
    name.ends_with("mlp.gate.weight") || name.ends_with("ffn_gate_inp.weight")
}

/// Import a standard llama.cpp GGUF LoRA adapter (`general.type = "adapter"`,
/// `adapter.type = "lora"`) into `lora` patches — the inverse of the export
/// side, which emits exactly this layout.
///
/// `adapter` maps tensor name -> (logical shape, flat f32) as the GGUF loader
/// reports them. 2-D pairs are plain LoRA: `{base}.lora_a` with
/// `(rank, in)` and `{base}.lora_b` with `(out, rank)`. 3-D pairs are MoE
/// expert tensors: logical `(E, rank, in)` / `(E, out, rank)` — one shared or
/// per-expert pair per expert, exactly what the writer emits (see
/// `write_lora_adapter`); uniform stacks fold back to a single whole-stack
/// patch, varying experts become `.E{n}` per-expert patches.
/// `file_alpha` is the file-level `adapter.lora.alpha` (llama.cpp applies
/// `file_alpha/rank` at apply time, so each patch takes `alpha = file_alpha`
/// and the math matches exactly). A missing alpha (`0.0`, i.e. no such
/// metadata) means "no file scaling", so each patch takes `alpha = rank`
/// (scale 1.0). Patch tensor names keep the GGUF `{base}` form; the caller
/// remaps to HF names when the base is a safetensors model
/// (see [`gguf_to_hf_adapter_name`]).
pub fn import_gguf_lora(
    adapter: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    file_alpha: f32,
) -> Result<Vec<weightsmithy_core::TensorPatch>> {
    use std::collections::BTreeMap;
    use weightsmithy_core::TensorPatch;
    if file_alpha != 0.0 && !file_alpha.is_finite() {
        anyhow::bail!("adapter alpha must be finite or 0.0 (missing), got {file_alpha}");
    }
    // (base tensor name) -> (A, B) slots.
    let mut grouped: BTreeMap<String, (Option<(Vec<usize>, Vec<f32>)>, Option<(Vec<usize>, Vec<f32>)>)> =
        BTreeMap::new();
    let mut skipped_norm = 0usize;
    for (name, (shape, data)) in adapter {
        // llama.cpp itself ignores `*_norm.weight` entries in adapter files.
        if name.ends_with("_norm.weight") {
            skipped_norm += 1;
            continue;
        }
        let (base, is_a) = if let Some(b) = name.strip_suffix(".lora_a") {
            (b.to_string(), true)
        } else if let Some(b) = name.strip_suffix(".lora_b") {
            (b.to_string(), false)
        } else {
            anyhow::bail!(
                "adapter key '{name}' is not a LoRA A/B tensor (expected '{{tensor}}.lora_a' / '{{tensor}}.lora_b')"
            );
        };
        if base.is_empty() {
            anyhow::bail!("adapter key '{name}' has an empty base tensor name");
        }
        let entry = grouped.entry(base).or_insert((None, None));
        let slot = if is_a { &mut entry.0 } else { &mut entry.1 };
        if slot.is_some() {
            anyhow::bail!("duplicate LoRA slot for '{name}'");
        }
        *slot = Some((shape.clone(), data.clone()));
    }
    if grouped.is_empty() {
        anyhow::bail!("adapter contains no .lora_a/.lora_b tensors");
    }
    let _ = skipped_norm;
    let mut patches = Vec::new();
    for (tensor, (a, b)) in grouped {
        let (a_shape, a_data) =
            a.with_context(|| format!("tensor '{tensor}': lora_a missing its lora_b"))?;
        let (b_shape, b_data) =
            b.with_context(|| format!("tensor '{tensor}': lora_b missing its lora_a"))?;
        if a_shape.len() != b_shape.len() || (a_shape.len() != 2 && a_shape.len() != 3) {
            anyhow::bail!(
                "tensor '{tensor}': LoRA factors must be 2-D or 3-D (experts), got A={a_shape:?} B={b_shape:?}"
            );
        }
        if a_shape.len() == 3 {
            // MoE stacked pair: logical (E, r, in) / (E, out, r).
            let (experts, r, inn) = (a_shape[0], a_shape[1], a_shape[2]);
            let (eb, out, rb) = (b_shape[0], b_shape[1], b_shape[2]);
            if experts == 0 || experts != eb || r == 0 || r != rb || inn == 0 || out == 0 {
                anyhow::bail!("tensor '{tensor}': degenerate MoE LoRA shapes A={a_shape:?} B={b_shape:?}");
            }
            let alpha = if file_alpha == 0.0 { r as f32 } else { file_alpha };
            // Per-expert slices; uniform stacks fold to one whole-stack patch.
            // All-zero slices are dropped (they contribute exactly nothing,
            // and our writer emits exact zeros for untouched experts).
            let mut uniform = true;
            let mut slices: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
            for e in 0..experts {
                let a0 = e * r * inn;
                let b0 = e * out * r;
                let sa = a_data[a0..a0 + r * inn].to_vec();
                let sb = b_data[b0..b0 + out * r].to_vec();
                if e > 0 && (sa != slices[0].0 || sb != slices[0].1) {
                    uniform = false;
                }
                slices.push((sa, sb));
            }
            if uniform {
                let (sa, sb) = slices.into_iter().next().unwrap();
                patches.push(TensorPatch::lora(&tensor, r, alpha, sa, sb));
            } else {
                let before = patches.len();
                for (e, (sa, sb)) in slices.into_iter().enumerate() {
                    if sa.iter().all(|&x| x == 0.0) && sb.iter().all(|&x| x == 0.0) {
                        continue;
                    }
                    patches.push(TensorPatch::lora(&format!("{tensor}.E{e}"), r, alpha, sa, sb));
                }
                if patches.len() == before {
                    anyhow::bail!("tensor '{tensor}': adapter is all zeros");
                }
            }
            continue;
        }
        let (r, inn) = (a_shape[0], a_shape[1]);
        let (out, rb) = (b_shape[0], b_shape[1]);
        if r == 0 || inn == 0 || out == 0 {
            anyhow::bail!("tensor '{tensor}': degenerate LoRA shapes A={a_shape:?} B={b_shape:?}");
        }
        if rb != r {
            anyhow::bail!(
                "tensor '{tensor}': B inner dim {rb} != rank {r} (A says rank {r})"
            );
        }
        let alpha = if file_alpha == 0.0 { r as f32 } else { file_alpha };
        patches.push(TensorPatch::lora(&tensor, r, alpha, a_data, b_data));
    }
    Ok(patches)
}

// ---------------------------------------------------------------------------
// diff-recipe: original -> finetune recipe (Phase 3)
// ---------------------------------------------------------------------------

/// Options for `diff_slice` / the `diff-recipe` command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiffOptions {
    /// Target residual fraction ||Δ−fit|| / ||Δ|| per tensor.
    pub max_rel_err: f32,
    /// LoRA ranks to try, in ascending order (best meeting tol wins by size).
    pub ranks: Vec<usize>,
    /// Total estimated mode bytes budget (JSON-estimate based).
    pub max_bytes: u64,
    /// Noise-floor multiplier: skip tensors whose Δ is within this multiple
    /// of the estimated requant/roundtrip noise (see `quant_noise_rel`).
    pub noise_mult: f32,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self { max_rel_err: 0.05, ranks: vec![1, 2, 4, 8], max_bytes: 100_000_000, noise_mult: 1.0 }
    }
}

/// Per-tensor outcome row of a diff recipe.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiffTensorReport {
    /// Patch tensor name (base naming; `.E{n}` for per-expert slices).
    pub tensor: String,
    /// Grouping name (stack name for expert slices, else the tensor itself).
    pub group: String,
    /// "lora" | "sparse" | "unchanged" | "refused".
    pub kind: String,
    pub rank: Option<usize>,
    /// Exact residual fraction ||Δ−fit|| / ||Δ|| (1.0 = emitted nothing).
    pub rel_err: f32,
    /// ||Δ|| / ||base|| for this slice.
    pub delta_rel_base: f32,
    /// Estimated requant/roundtrip noise floor (relative), for honesty.
    pub noise_rel: f32,
    /// Estimated serialized patch bytes (JSON estimate, budget accounting).
    pub bytes_est: u64,
    pub within_tol: bool,
    pub passed: bool,
    pub note: String,
}

/// Whole-recipe report emitted by `diff-recipe`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiffRecipeReport {
    pub mode: String,
    pub base_id: String,
    pub tuned_id: String,
    pub tensors: Vec<DiffTensorReport>,
    /// Tensors present on only one side (or unresolvable layouts).
    pub unmatched: Vec<String>,
    pub passed: bool,
    pub refused: usize,
    pub total_bytes_est: u64,
}

/// One slice-aligned unit of work for the CLI executor: fetch both slices,
/// fit, done. `*_expert` is `Some(e)` when the fetch tensor is a stacked
/// GGUF tensor that must be sliced; `None` when the fetch tensor already
/// is the slice.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffSlice {
    pub patch_name: String,
    pub group: String,
    pub base_tensor: String,
    pub tuned_tensor: String,
    pub base_expert: Option<usize>,
    pub tuned_expert: Option<usize>,
    pub base_dims: Vec<usize>,
    pub tuned_dims: Vec<usize>,
    pub out: usize,
    pub inn: usize,
    pub experts: usize,
    pub base_dtype: String,
    pub tuned_dtype: String,
}

/// Heuristic requant/roundtrip noise floor (relative L2) by dtype name, as
/// reported by the loaders (`F32`, `BF16`, `Q8_0`, `Q4K`, ...). This is an
/// honesty yardstick ("Δ smaller than this is shimmer"), not a guarantee.
pub fn quant_noise_rel(dtype: &str) -> f32 {
    let d = dtype.to_ascii_uppercase();
    if d == "F32" {
        0.0
    } else if d.contains("BF16") {
        0.004
    } else if d.contains("F16") {
        0.001
    } else if d.contains("Q8") {
        0.004
    } else if d.contains("Q4") || d.contains("Q5") {
        0.02
    } else if d.contains('K') {
        0.03
    } else if d.starts_with('Q') {
        0.01
    } else {
        0.0
    }
}

fn est_lora_bytes(rank: usize, inn: usize, out: usize) -> u64 {
    // JSON floats run ~18 bytes each serialized (measured: 4.0M floats ->
    // 67.6 MB mode file); conservative on purpose.
    (rank * (inn + out)) as u64 * 18 + 256
}
fn est_sparse_bytes(k: usize) -> u64 {
    k as u64 * 24 + 256
}

/// Fit one dense slice (Δ = tuned − base, `out×inn` row-major): choose the
/// smallest representation meeting `max_rel_err` (LoRA-SVD or sparse top-k),
/// else the best approximate fit within `remaining_bytes`, else refuse.
/// Per-expert (`.E`) slices are LoRA-only (sparse `.E` is out of scope).
pub fn diff_slice(
    patch_name: &str,
    group: &str,
    base: &[f32],
    tuned: &[f32],
    out: usize,
    inn: usize,
    base_dtype: &str,
    tuned_dtype: &str,
    opts: &DiffOptions,
    remaining_bytes: u64,
) -> Result<(Option<weightsmithy_core::TensorPatch>, DiffTensorReport)> {
    use weightsmithy_core::TensorPatch;
    anyhow::ensure!(base.len() == tuned.len(), "diff_slice: base/tuned length mismatch");
    anyhow::ensure!(base.len() == out * inn, "diff_slice: slice len {} != {out}x{inn}", base.len());
    let delta: Vec<f32> = tuned.iter().zip(base.iter()).map(|(t, b)| t - b).collect();
    let base_norm: f64 = base.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let delta_norm: f64 = delta.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let delta_rel_base = if delta_norm == 0.0 {
        0.0
    } else if base_norm == 0.0 {
        f32::INFINITY
    } else {
        (delta_norm / base_norm) as f32
    };
    let noise_rel = (quant_noise_rel(base_dtype).powi(2) + quant_noise_rel(tuned_dtype).powi(2)).sqrt();
    let mk = |kind: &str, rank: Option<usize>, rel_err: f32, bytes_est: u64, within_tol: bool, passed: bool, note: &str| {
        DiffTensorReport {
            tensor: patch_name.to_string(),
            group: group.to_string(),
            kind: kind.to_string(),
            rank,
            rel_err,
            delta_rel_base,
            noise_rel,
            bytes_est,
            within_tol,
            passed,
            note: note.to_string(),
        }
    };
    if delta_norm == 0.0 {
        return Ok((None, mk("unchanged", None, 0.0, 0, true, true, "identical")));
    }
    if noise_rel > 0.0 && delta_rel_base <= noise_rel * opts.noise_mult {
        return Ok((None, mk("unchanged", None, 1.0, 0, true, true, "below quant noise floor")));
    }
    // Router edits are refused (policy): routing is a different intervention
    // class from editing experts.
    if is_router_tensor(patch_name) {
        return Ok((None, mk("refused", None, 1.0, 0, false, false, "router tensor refused by policy")));
    }
    let per_expert = weightsmithy_core::split_expert_suffix(patch_name).1.is_some();
    let fits = weightsmithy_core::fit_lora_candidates(&delta, out, inn, &opts.ranks)?;
    let meeting = fits.iter().find(|f| f.rel_err <= opts.max_rel_err).cloned();
    // Sparse candidate: skip the sort when a meeting LoRA is clearly cheaper
    // than any plausible sparse encoding (nnz lower bound).
    let nnz = delta.iter().filter(|&&x| x != 0.0).count();
    let sparse = if !per_expert {
        let need = match &meeting {
            Some(m) => est_sparse_bytes(nnz) < est_lora_bytes(m.rank, inn, out),
            None => true,
        };
        if need {
            Some(weightsmithy_core::fit_sparse_topk(&delta, opts.max_rel_err))
        } else {
            None
        }
    } else {
        None
    };
    // Candidate pool: (patch, est_bytes, rel_err_exact_or_est, within_tol).
    struct Cand {
        patch: TensorPatch,
        est: u64,
        rel: f32,
        within: bool,
        kind: &'static str,
        rank: Option<usize>,
    }
    let mut cands: Vec<Cand> = Vec::new();
    let make_lora_cand = |f: &weightsmithy_core::LoraFit, within: bool| -> Cand {
        let est = est_lora_bytes(f.rank, inn, out);
        // Exact residual for honest reporting.
        let l = weightsmithy_core::LoraData { rank: f.rank, alpha: f.rank as f32, a: f.a.clone(), b: f.b.clone() };
        let rec = weightsmithy_core::lora_deltas(out * inn, &l).unwrap_or_default();
        let resid: f64 = rec.iter().zip(delta.iter()).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let exact = if delta_norm > 0.0 { (resid.sqrt() / delta_norm) as f32 } else { 0.0 };
        Cand {
            patch: TensorPatch::lora(patch_name, f.rank, f.rank as f32, f.a.clone(), f.b.clone()),
            est,
            rel: exact,
            within: within && exact <= opts.max_rel_err,
            kind: "lora",
            rank: Some(f.rank),
        }
    };
    if let Some(m) = &meeting {
        cands.push(make_lora_cand(m, true));
    }
    if let Some(s) = &sparse {
        cands.push(Cand {
            patch: TensorPatch::sparse(patch_name, s.indices.clone(), s.deltas.clone(), Vec::new()),
            est: est_sparse_bytes(s.indices.len()),
            rel: s.rel_err,
            within: s.rel_err <= opts.max_rel_err,
            kind: "sparse",
            rank: None,
        });
    }
    if meeting.is_none() {
        if let Some(best) = fits.iter().max_by_key(|f| f.rank) {
            cands.push(make_lora_cand(best, false));
        }
    }
    cands.retain(|c| c.est <= remaining_bytes);
    if cands.is_empty() {
        return Ok((None, mk("refused", None, 1.0, 0, false, false, "no representation fits the byte budget (dense fallback refused)")));
    }
    // Prefer within-tolerance smallest — unless it costs >4x the cheapest
    // approximate fit, in which case the premium would starve the global
    // byte budget (a 14 MB sparse fill vs a 200 KB rank-8 LoRA); take the
    // approximate fit and mark it honestly. The report's per-tensor rel_err
    // is the receipt either way.
    let cheapest_overall = cands.iter().min_by_key(|c| c.est).unwrap();
    let within: Vec<&Cand> = cands.iter().filter(|c| c.within).collect();
    let chosen = match within.iter().min_by_key(|c| c.est) {
        Some(w) if w.est <= 4 * cheapest_overall.est || std::ptr::eq(*w, cheapest_overall) => *w,
        Some(_) => cheapest_overall,
        None => cheapest_overall,
    };
    let (patch, rep) = (
        chosen.patch.clone(),
        mk(
            chosen.kind,
            chosen.rank,
            chosen.rel,
            chosen.est,
            chosen.within,
            chosen.within,
            if chosen.within { "within tolerance" } else { "approximate (exceeds tolerance)" },
        ),
    );
    Ok((Some(patch), rep))
}

#[derive(Debug, Clone, PartialEq)]
enum Classified {
    Dense(String),
    StackWhole(String),
    StackSlice(String, usize),
}

fn classify_tensor(meta: &weightsmithy_core::TensorMeta) -> Classified {
    let name = &meta.name;
    if meta.shape.len() == 3 && name.ends_with("_exps.weight") {
        return Classified::StackWhole(name.clone());
    }
    let g = gguf_adapter_name(name);
    let (stack, expert) = weightsmithy_core::split_expert_suffix(&g);
    if let Some(e) = expert {
        if stack.ends_with("_exps.weight") {
            return Classified::StackSlice(stack, e);
        }
    }
    let canonical = if name.starts_with("blk.") || name == "token_embd.weight" || name == "output_norm.weight" || name == "output.weight" {
        gguf_to_hf_adapter_name(name).unwrap_or_else(|| name.clone())
    } else {
        name.clone()
    };
    Classified::Dense(canonical)
}

fn hidden_dim(metas: &[weightsmithy_core::TensorMeta]) -> Option<usize> {
    for m in metas {
        if (m.name == "token_embd.weight" || m.name == "model.embed_tokens.weight") && m.shape.len() == 2 {
            return Some(m.shape[1]);
        }
    }
    None
}

fn router_experts(stack: &str, metas: &[weightsmithy_core::TensorMeta], hidden: Option<usize>) -> Option<usize> {
    // Layer token is the second dot-segment in both namings (blk.{i}.* /
    // model.layers.{i}.*).
    let layer = stack.split('.').nth(1)?;
    for m in metas {
        let is_router = m.name.ends_with("ffn_gate_inp.weight") || m.name.ends_with("mlp.gate.weight");
        if !is_router || m.shape.len() != 2 {
            continue;
        }
        let mlayer = m.name.split('.').nth(1).or_else(|| m.name.split('.').nth(2));
        // GGUF: blk.{i}... (nth(1)=i). HF: model.layers.{i}... (nth(2)=i).
        let same = m.name.starts_with("blk.") && mlayer == Some(layer)
            || m.name.starts_with("model.layers.") && m.name.split('.').nth(2) == Some(layer);
        if same {
            if let Some(h) = hidden {
                for &d in &m.shape {
                    if d != h {
                        return Some(d);
                    }
                }
            }
            return Some(*m.shape.iter().min().unwrap_or(&0));
        }
    }
    None
}

/// Plan slice-aligned diff units from base/tuned tensor metadata.
/// Returns (slices, unmatched descriptions). Patch names use base naming:
/// GGUF stacked slices become `.E{n}`, HF slices keep HF names, dense
/// tensors keep the base name.
pub fn plan_diff_slices(
    base_metas: &[weightsmithy_core::TensorMeta],
    tuned_metas: &[weightsmithy_core::TensorMeta],
) -> Result<(Vec<DiffSlice>, Vec<String>)> {
    use std::collections::{BTreeMap, HashMap};
    #[derive(Default)]
    struct StackGroup {
        base_whole: Option<weightsmithy_core::TensorMeta>,
        tuned_whole: Option<weightsmithy_core::TensorMeta>,
        base_slices: BTreeMap<usize, weightsmithy_core::TensorMeta>,
        tuned_slices: BTreeMap<usize, weightsmithy_core::TensorMeta>,
    }
    let mut dense: HashMap<String, (Option<weightsmithy_core::TensorMeta>, Option<weightsmithy_core::TensorMeta>)> = HashMap::new();
    let mut stacks: BTreeMap<String, StackGroup> = BTreeMap::new();
    for side in 0..2 {
        let (metas, is_base) = if side == 0 { (base_metas, true) } else { (tuned_metas, false) };
        for m in metas {
            match classify_tensor(m) {
                Classified::Dense(key) => {
                    let e = dense.entry(key).or_insert((None, None));
                    if is_base { e.0 = Some(m.clone()); } else { e.1 = Some(m.clone()); }
                }
                Classified::StackWhole(stack) => {
                    let g = stacks.entry(stack).or_default();
                    if is_base { g.base_whole = Some(m.clone()); } else { g.tuned_whole = Some(m.clone()); }
                }
                Classified::StackSlice(stack, e) => {
                    let g = stacks.entry(stack).or_default();
                    if is_base { g.base_slices.insert(e, m.clone()); } else { g.tuned_slices.insert(e, m.clone()); }
                }
            }
        }
    }
    let mut slices = Vec::new();
    let mut unmatched = Vec::new();
    // Dense.
    let mut dense_keys: Vec<String> = dense.keys().cloned().collect();
    dense_keys.sort();
    for key in dense_keys {
        let (b, t) = dense.get(&key).unwrap().clone();
        match (b, t) {
            (Some(bm), Some(tm)) => {
                if bm.numel != tm.numel {
                    unmatched.push(format!("{key}: numel mismatch base {} vs tuned {}", bm.numel, tm.numel));
                    continue;
                }
                let (out, inn) = if bm.shape.len() >= 2 {
                    (bm.shape[0], bm.numel / bm.shape[0].max(1))
                } else {
                    (bm.numel, 1)
                };
                slices.push(DiffSlice {
                    patch_name: bm.name.clone(),
                    group: bm.name.clone(),
                    base_tensor: bm.name.clone(),
                    tuned_tensor: tm.name.clone(),
                    base_expert: None,
                    tuned_expert: None,
                    base_dims: bm.shape.clone(),
                    tuned_dims: tm.shape.clone(),
                    out,
                    inn,
                    experts: 1,
                    base_dtype: bm.dtype.clone(),
                    tuned_dtype: tm.dtype.clone(),
                });
            }
            (Some(bm), None) => unmatched.push(format!("{}: only in base", bm.name)),
            (None, Some(tm)) => unmatched.push(format!("{}: only in tuned", tm.name)),
            (None, None) => {}
        }
    }
    // Stacked.
    let hidden = hidden_dim(base_metas).or_else(|| hidden_dim(tuned_metas));
    for (stack, g) in &stacks {
        // inn/out from any HF slice shape.
        let slice_shape = g.base_slices.values().next().or_else(|| g.tuned_slices.values().next())
            .map(|m| m.shape.clone()).filter(|s| s.len() == 2);
        let experts: Option<usize> = {
            let mut mx: Option<usize> = None;
            for e in g.base_slices.keys().chain(g.tuned_slices.keys()) {
                mx = Some(mx.map_or(*e + 1, |m: usize| m.max(*e + 1)));
            }
            mx.or_else(|| router_experts(stack, base_metas, hidden))
                .or_else(|| router_experts(stack, tuned_metas, hidden))
                .or_else(|| {
                    // Smallest-dim heuristic (expert counts are the small dim
                    // in every observed family).
                    let whole = g.base_whole.as_ref().or(g.tuned_whole.as_ref());
                    whole.and_then(|m| m.shape.iter().min().copied())
                })
        };
        let (inn, out) = match (&slice_shape, experts) {
            (Some(s), _) => (s[1], s[0]),
            (None, Some(e)) => {
                let whole = g.base_whole.as_ref().or(g.tuned_whole.as_ref());
                match whole {
                    Some(w) if w.shape.len() == 3 => {
                        let mut rest: Vec<usize> = w.shape.clone();
                        if let Some(pos) = rest.iter().position(|&d| d == e) {
                            rest.remove(pos);
                        }
                        if rest.len() != 2 {
                            unmatched.push(format!("{stack}: cannot resolve stacked dims {rest:?}"));
                            continue;
                        }
                        match hidden {
                            Some(h) if stack.contains("down_exps") && rest.contains(&h) => {
                                (rest.iter().find(|&&d| d != h).copied().unwrap_or(rest[0]), h)
                            }
                            Some(h) if !stack.contains("down_exps") && rest.contains(&h) => {
                                (h, rest.iter().find(|&&d| d != h).copied().unwrap_or(rest[0]))
                            }
                            _ => {
                                unmatched.push(format!("{stack}: cannot resolve in/out from dims {:?} (hidden={hidden:?})", w.shape));
                                continue;
                            }
                        }
                    }
                    _ => {
                        unmatched.push(format!("{stack}: cannot resolve stacked dims"));
                        continue;
                    }
                }
            }
            (None, None) => {
                unmatched.push(format!("{stack}: cannot resolve expert count"));
                continue;
            }
        };
        let experts = experts.unwrap();
        let _ = (inn, out);
        for e in 0..experts {
            let (base_tensor, base_expert, base_dims) = match (&g.base_whole, g.base_slices.get(&e)) {
                (Some(w), _) => (w.name.clone(), Some(e), w.shape.clone()),
                (None, Some(s)) => (s.name.clone(), None, s.shape.clone()),
                (None, None) => {
                    unmatched.push(format!("{stack}.E{e}: no base slice"));
                    continue;
                }
            };
            let (tuned_tensor, tuned_expert, tuned_dims) = match (&g.tuned_whole, g.tuned_slices.get(&e)) {
                (Some(w), _) => (w.name.clone(), Some(e), w.shape.clone()),
                (None, Some(s)) => (s.name.clone(), None, s.shape.clone()),
                (None, None) => {
                    unmatched.push(format!("{stack}.E{e}: no tuned slice"));
                    continue;
                }
            };
            let patch_name = if g.base_whole.is_some() {
                format!("{stack}.E{e}")
            } else {
                base_tensor.clone()
            };
            slices.push(DiffSlice {
                patch_name,
                group: stack.clone(),
                base_tensor,
                tuned_tensor,
                base_expert,
                tuned_expert,
                base_dims,
                tuned_dims,
                out,
                inn,
                experts,
                base_dtype: g.base_whole.as_ref().map(|m| m.dtype.clone())
                    .or_else(|| g.base_slices.get(&e).map(|m| m.dtype.clone())).unwrap_or_default(),
                tuned_dtype: g.tuned_whole.as_ref().map(|m| m.dtype.clone())
                    .or_else(|| g.tuned_slices.get(&e).map(|m| m.dtype.clone())).unwrap_or_default(),
            });
        }
    }
    slices.sort_by(|a, b| a.patch_name.cmp(&b.patch_name));
    Ok((slices, unmatched))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifyTensor {
    pub tensor: String,
    pub numel: usize,
    pub touched: usize,
    pub touched_fraction: f32,
    pub max_abs_delta: f32,
    pub norm_drift: f32,
    pub passed: bool,
    pub reasons: Vec<String>,
}

/// Full verification: base binding + bounds + fluency budgets.
/// `weights` maps tensor name -> (shape, base flat f32).
pub fn verify(
    mode: &ModeFile,
    base_id: &str,
    weights: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    budgets: &VerifyBudgets,
) -> Result<VerifyReport> {
    verify_base(mode, base_id)?;
    let mut tensors = Vec::new();
    let mut all_ok = true;
    for p in &mode.patches {
        // Steer patches name activation streams, not weights: no lookup,
        // no drift math. What verify checks: the name parses, the vector is
        // finite, the scale is sane (max |alpha*v| as the "delta").
        if p.is_steer() {
            p.validate(0)?;
            let v = p.vector.as_ref().unwrap();
            let max_d = v.iter().fold(0.0f32, |a, &x| a.max((x * p.alpha).abs()));
            let mut reasons = Vec::new();
            if max_d > budgets.max_abs_delta {
                reasons.push(format!("max_abs_delta {max_d:.4} > budget {:.4}", budgets.max_abs_delta));
            }
            let passed = reasons.is_empty();
            all_ok &= passed;
            tensors.push(VerifyTensor {
                tensor: p.tensor.clone(),
                numel: v.len(),
                touched: 0,
                touched_fraction: 0.0,
                max_abs_delta: max_d,
                norm_drift: 0.0,
                passed,
                reasons,
            });
            continue;
        }
        // Per-expert names address slices of a stacked base tensor.
        let (lookup, expert) = weightsmithy_core::split_expert_suffix(&p.tensor);
        let (shape, base) = weights.get(&lookup).ok_or_else(|| {
            anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
        })?;
        let numel = base.len();
        p.validate(numel)?;
        // LoRA fold count (1 = dense). Needed for stacked routing and the
        // per-expert bound check below.
        let folds: Option<usize> = match (&p.kind, &p.lora) {
            (weightsmithy_core::PatchKind::Lora, Some(l)) => {
                weightsmithy_core::lora_folds(numel, l)
            }
            _ => None,
        };
        if let Some(e) = expert {
            let f = folds.with_context(|| {
                format!("mode '{}': per-expert patch '{}' has a ragged LoRA payload", mode.name, p.tensor)
            })?;
            anyhow::ensure!(
                e < f,
                "mode '{}': expert index {e} out of range ({f} folds in '{}')",
                mode.name,
                lookup
            );
        }
        // Materialize the dense delta (shared with load-time application):
        // direction/LoRA patches are inherently dense, so they are judged on
        // bytes + drift, never on touched fraction. Stacked MoE LoRA needs
        // the display dims to place the expert folds.
        let stacked = matches!(folds, Some(n) if n > 1);
        let deltas: Vec<f64> = if stacked {
            weightsmithy_core::materialize_deltas_stacked(base, shape, p, &mode.name)?
        } else {
            weightsmithy_core::materialize_deltas(base, p, &mode.name)?
        }
        .into_iter()
        .map(|d| d as f64)
        .collect();
        // Per-expert stats run on the slice (whole-tensor drift would dilute
        // one expert ~E-fold and hide blowups).
        let (stat_numel, stat_base, stat_deltas): (usize, Vec<f32>, Vec<f64>) = match expert {
            Some(e) => {
                let l = p.lora.as_ref().unwrap();
                let r = l.rank.max(1);
                let (inn, out) = (l.a.len() / r, l.b.len() / r);
                let f = folds.unwrap();
                let sb = weightsmithy_core::extract_expert_slice(base, shape, inn, out, f, e)?;
                let sd_all: Vec<f32> = deltas.iter().map(|&d| d as f32).collect();
                let sd = weightsmithy_core::extract_expert_slice(&sd_all, shape, inn, out, f, e)?;
                (inn * out, sb, sd.into_iter().map(|d| d as f64).collect())
            }
            None => (numel, base.clone(), deltas),
        };
        let mut max_d = 0.0f32;
        let mut sum_sq_base = 0.0f64;
        let mut sum_sq_delta = 0.0f64;
        for (b, d) in stat_base.iter().zip(stat_deltas.iter()) {
            sum_sq_base += (*b as f64) * (*b as f64);
            sum_sq_delta += d * d;
            let a = d.abs() as f32;
            if a > max_d {
                max_d = a;
            }
        }
        let norm_drift = if sum_sq_delta < 1e-18 {
            // No (measurable) change: no drift, even against a zero base.
            0.0
        } else if sum_sq_base < 1e-18 {
            f32::INFINITY
        } else {
            (sum_sq_delta.sqrt() / sum_sq_base.sqrt()) as f32
        };
        let (touched, frac) = match p.kind {
            weightsmithy_core::PatchKind::Sparse => {
                let t = p.indices.len() + p.zeroed.len();
                (t, t as f32 / stat_numel.max(1) as f32)
            }
            // Inherently dense: report full coverage, exempt from the fraction budget.
            // (Per-expert reports its slice.)
            weightsmithy_core::PatchKind::Direction | weightsmithy_core::PatchKind::Lora => (stat_numel, 0.0),
        };
        let mut reasons = Vec::new();
        if matches!(p.kind, weightsmithy_core::PatchKind::Sparse)
            && frac > budgets.max_touched_fraction
        {
            reasons.push(format!("touched_fraction {frac:.4} > budget {:.4}", budgets.max_touched_fraction));
        }
        if max_d > budgets.max_abs_delta {
            reasons.push(format!("max_abs_delta {max_d:.4} > budget {:.4}", budgets.max_abs_delta));
        }
        if norm_drift > budgets.max_norm_drift {
            reasons.push(format!("norm_drift {norm_drift:.4} > budget {:.4}", budgets.max_norm_drift));
        }
        // Non-finite deltas always fail.
        if stat_deltas.iter().any(|d| !d.is_finite()) {
            reasons.push("non-finite delta".to_string());
        }
        let passed = reasons.is_empty();
        all_ok &= passed;
        tensors.push(VerifyTensor {
            tensor: p.tensor.clone(),
            numel: stat_numel,
            touched,
            touched_fraction: frac,
            max_abs_delta: max_d,
            norm_drift,
            passed,
            reasons,
        });
    }
    Ok(VerifyReport { mode: mode.name.clone(), base_id: base_id.to_string(), tensors, passed: all_ok, file_bytes: None, file_reasons: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use weightsmithy_core::TensorPatch;

    #[test]
    fn roundtrip() {
        let dir = std::env::temp_dir().join("weightsmithy-mode-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("terse.json");
        let m = ModeFile {
            name: "terse".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("w", vec![1], vec![0.5], vec![2])],
            fidelity: None,
        };
        save(&m, &p).unwrap();
        let back = load(&p).unwrap();
        assert_eq!(m, back);
        assert!(verify_base(&back, "sha256:abc").is_ok());
        assert!(verify_base(&back, "sha256:other").is_err());
    }

    fn gguf_adapter_map_3d(vary_second: bool) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        // Logical (E=2, r=2, in=3) / (E=2, out=4, r=2), alpha 1.0 file.
        let a0 = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let b0 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (mut a1, b1) = (a0.clone(), b0.clone());
        if vary_second {
            a1[0] = 9.0;
        }
        let mut m = HashMap::new();
        m.insert("blk.0.ffn_down_exps.weight.lora_a".to_string(), (vec![2, 2, 3], [a0, a1].concat()));
        m.insert("blk.0.ffn_down_exps.weight.lora_b".to_string(), (vec![2, 4, 2], [b0, b1].concat()));
        m
    }

    #[test]
    fn import_gguf_lora_3d_folds_uniform_splits_varying() {
        // Uniform stack folds to one whole-stack patch (exact roundtrip shape).
        let patches = import_gguf_lora(&gguf_adapter_map_3d(false), 1.0).unwrap();
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].tensor, "blk.0.ffn_down_exps.weight");
        assert_eq!(patches[0].lora.as_ref().unwrap().rank, 2);
        assert_eq!(patches[0].lora.as_ref().unwrap().alpha, 1.0);
        // Varying experts become one .E patch each.
        let patches2 = import_gguf_lora(&gguf_adapter_map_3d(true), 1.0).unwrap();
        assert_eq!(patches2.len(), 2);
        let names: Vec<_> = patches2.iter().map(|p| p.tensor.as_str()).collect();
        assert!(names.contains(&"blk.0.ffn_down_exps.weight.E0"));
        assert!(names.contains(&"blk.0.ffn_down_exps.weight.E1"));
        // Missing file alpha means per-tensor rank.
        let patches3 = import_gguf_lora(&gguf_adapter_map_3d(false), 0.0).unwrap();
        assert_eq!(patches3[0].lora.as_ref().unwrap().alpha, 2.0);
        // Mismatched expert counts fail loudly.
        let mut bad = gguf_adapter_map_3d(false);
        bad.insert("blk.0.ffn_down_exps.weight.lora_b".to_string(), (vec![3, 4, 2], vec![0.0; 24]));
        assert!(import_gguf_lora(&bad, 1.0).is_err());
    }

    #[test]
    fn verify_per_expert_reports_slice_drift() {
        // Stacked base (F16-style [E, out, in] = [2, 4, 3]), per-expert patch
        // on expert 1: drift is computed against the slice only.
        let mode = ModeFile {
            name: "e".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 2,
            fidelity: None,
            patches: vec![TensorPatch::lora(
                "blk.0.ffn_down_exps.weight.E1",
                1,
                1.0,
                vec![0.1, 0.1, 0.1],
                vec![0.1, 0.1, 0.1, 0.1],
            )],
        };
        let mut w = HashMap::new();
        w.insert("blk.0.ffn_down_exps.weight".to_string(), (vec![2, 4, 3], vec![1.0; 24]));
        let rep = verify(&mode, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(rep.passed, "{:?}", rep.tensors[0].reasons);
        // Slice-scoped reporting, not whole-tensor.
        assert_eq!(rep.tensors[0].numel, 12);
        assert_eq!(rep.tensors[0].touched, 12);
        // Unknown expert index fails loudly with the stacked base present.
        let mut bad = mode.clone();
        bad.name = "bad".into();
        bad.patches = vec![TensorPatch::lora(
            "blk.0.ffn_down_exps.weight.E9",
            1,
            1.0,
            vec![0.1, 0.1, 0.1],
            vec![0.1, 0.1, 0.1],
        )];
        assert!(verify(&bad, "sha256:abc", &w, &VerifyBudgets::default()).is_err());
    }

    #[test]
    fn diff_slice_recovers_exact_lora_and_sparse() {
        // Rank-1 delta on 4x3: LoRA must win (exact, small).
        let base = vec![0.5f32; 12];
        let a0 = vec![1.0f32, 2.0, -1.0];
        let b0 = vec![1.0f32, 0.0, 2.0, -1.0];
        let tuned: Vec<f32> = base.iter().enumerate().map(|(idx, &b)| {
            let (i, j) = (idx / 3, idx % 3);
            b + b0[i] * a0[j]
        }).collect();
        let opts = DiffOptions { max_rel_err: 0.01, ranks: vec![1, 2, 4, 8], max_bytes: 1_000_000, noise_mult: 1.0 };
        let (patch, rep) = diff_slice("w", "w", &base, &tuned, 4, 3, "F32", "F32", &opts, 1_000_000).unwrap();
        assert_eq!(rep.kind, "lora");
        assert_eq!(rep.rank, Some(1));
        assert!(rep.rel_err < 1e-4, "rel {}", rep.rel_err);
        assert!(patch.is_some());
        // Sparse delta: 2 nonzeros -> sparse wins over LoRA rank 8.
        let mut tuned2 = base.clone();
        tuned2[3] += 2.0;
        tuned2[10] += -1.0;
        let (patch2, rep2) = diff_slice("w", "w", &base, &tuned2, 4, 3, "F32", "F32", &opts, 1_000_000).unwrap();
        assert_eq!(rep2.kind, "sparse");
        assert_eq!(patch2.unwrap().indices.len(), 2);
        // Identical slices: unchanged.
        let (p3, r3) = diff_slice("w", "w", &base, &base, 4, 3, "F32", "F32", &opts, 100).unwrap();
        assert!(p3.is_none() && r3.kind == "unchanged");
        // Tiny budget refuses dense fallback.
        let (p4, r4) = diff_slice("w", "w", &base, &tuned, 4, 3, "F32", "F32", &opts, 10).unwrap();
        assert!(p4.is_none() && r4.kind == "refused");
        // Budget-preservation: a within-tolerance sparse fill costing >4x the
        // cheapest approximate LoRA must not starve the global budget.
        {
            let mut state = 0x12345678u32;
            let mut next = move || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state as f32 / u32::MAX as f32) - 0.5
            };
            let big_base = vec![0.0f32; 128 * 128];
            let big_tuned: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
            let o2 = DiffOptions { max_rel_err: 0.05, ranks: vec![8], max_bytes: 10_000_000, noise_mult: 1.0 };
            let (p6, r6) = diff_slice("big", "big", &big_base, &big_tuned, 128, 128, "F32", "F32", &o2, 10_000_000).unwrap();
            assert_eq!(r6.kind, "lora", "expected approximate lora over huge sparse fill: {r6:?}");
            assert!(!r6.within_tol && p6.is_some());
        }
        // Router tensors are refused regardless of delta.
        let (p5, r5) = diff_slice("blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp.weight", &base, &tuned, 4, 3, "F32", "F32", &opts, 1_000_000).unwrap();
        assert!(p5.is_none() && r5.kind == "refused");
    }

    #[test]
    fn plan_diff_slices_aligns_mixed_formats() {
        use weightsmithy_core::TensorMeta;
        let meta = |name: &str, shape: Vec<usize>| TensorMeta {
            name: name.to_string(), shape, dtype: "F32".to_string(), numel: 1,
        };
        // Base GGUF (stacked + dense), tuned HF (per-expert slices + dense).
        let base = vec![
            meta("blk.0.ffn_down_exps.weight", vec![2, 4, 3]),
            meta("blk.0.attn_q.weight", vec![4, 3]),
            meta("token_embd.weight", vec![12, 3]),
        ];
        let tuned = vec![
            meta("model.layers.0.mlp.experts.0.down_proj.weight", vec![4, 3]),
            meta("model.layers.0.mlp.experts.1.down_proj.weight", vec![4, 3]),
            meta("model.layers.0.self_attn.q_proj.weight", vec![4, 3]),
            meta("model.embed_tokens.weight", vec![12, 3]),
        ];
        let (slices, unmatched) = plan_diff_slices(&base, &tuned).unwrap();
        assert!(unmatched.is_empty(), "{unmatched:?}");
        let names: Vec<_> = slices.iter().map(|s| s.patch_name.clone()).collect();
        assert!(names.contains(&"blk.0.ffn_down_exps.weight.E0".to_string()));
        assert!(names.contains(&"blk.0.ffn_down_exps.weight.E1".to_string()));
        assert!(names.contains(&"blk.0.attn_q.weight".to_string()));
        assert!(names.contains(&"token_embd.weight".to_string()));
        let e0 = slices.iter().find(|s| s.patch_name.ends_with(".E0")).unwrap();
        assert_eq!((e0.out, e0.inn, e0.experts), (4, 3, 2));
        assert_eq!(e0.base_expert, Some(0));
        assert_eq!(e0.tuned_expert, None);
    }

    #[test]
    fn verify_budgets_catch_blowup() {
        let mode = ModeFile {
            name: "big".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("w", vec![0, 1, 2, 3], vec![100.0, 100.0, 100.0, 100.0], vec![])],
            fidelity: None,
        };
        let mut w = HashMap::new();
        w.insert("w".to_string(), (vec![4], vec![1.0, 1.0, 1.0, 1.0]));
        let rep = verify(&mode, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(!rep.passed);
        assert!(!rep.tensors[0].reasons.is_empty());
    }

    #[test]
    fn verify_passes_small_patch() {
        let mode = ModeFile {
            name: "small".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("w", vec![0], vec![0.1], vec![])],
            fidelity: None,
        };
        let mut w = HashMap::new();
        w.insert("w".to_string(), (vec![4], vec![1.0, 1.0, 1.0, 1.0]));
        let rep = verify(&mode, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(rep.passed);
    }

    #[test]
    fn verify_lora_small_passes_blowup_fails() {
        // Rank-1 on 4-elem tensor (out=2, in=2): tiny factors pass.
        let small = ModeFile {
            name: "ls".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 2,
            patches: vec![TensorPatch::lora("w", 1, 1.0, vec![0.1, 0.1], vec![0.1, 0.1])],
            fidelity: None,
        };
        let mut w = HashMap::new();
        w.insert("w".to_string(), (vec![4], vec![1.0, 1.0, 1.0, 1.0]));
        let rep = verify(&small, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(rep.passed, "{:?}", rep.tensors[0].reasons);
        // Same shape, huge factors -> norm drift + max delta fail.
        let big = ModeFile {
            name: "lb".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 2,
            patches: vec![TensorPatch::lora("w", 1, 1.0, vec![10.0, 10.0], vec![10.0, 10.0])],
            fidelity: None,
        };
        let rep2 = verify(&big, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(!rep2.passed);
    }

    #[test]
    fn verify_steer_skips_weights_but_checks_magnitude() {
        use weightsmithy_core::TensorPatch;
        // No weight named blocks.* exists — verify must not require one.
        let mode = ModeFile {
            name: "s".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 2,
            patches: vec![TensorPatch::steer("blocks.3.resid_post", vec![0.1; 16], 1.0, None)],
            fidelity: None,
        };
        let w = HashMap::new(); // empty base: steer needs no weights
        let rep = verify(&mode, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(rep.passed, "{:?}", rep.tensors[0].reasons);
        assert_eq!(rep.tensors[0].numel, 16);
        assert_eq!(rep.tensors[0].touched, 0);
        // Oversized steering fails the magnitude budget like any other patch.
        let mut big = mode.clone();
        big.name = "big".into();
        big.patches = vec![TensorPatch::steer("blocks.0.resid_pre", vec![100.0; 8], 1.0, None)];
        let rep2 = verify(&big, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(!rep2.passed);
    }

    #[test]
    fn token_agreement_prefix_fraction() {
        assert!((token_agreement(&[1, 2, 3], &[1, 2, 3]) - 1.0).abs() < 1e-6);
        assert!((token_agreement(&[1, 2, 3, 4], &[1, 2, 9, 9]) - 0.5).abs() < 1e-6);
        assert!((token_agreement(&[1], &[2]) - 0.0).abs() < 1e-6);
        assert!((token_agreement(&[], &[]) - 1.0).abs() < 1e-6);
        assert!((token_agreement(&[1], &[]) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn verify_file_enforces_byte_budget() {
        let dir = std::env::temp_dir().join("weightsmithy-verify-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let mode = ModeFile {
            name: "m".into(),
            base_sha256: "sha256:abc".into(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("w", vec![0], vec![0.1], vec![])],
            fidelity: None,
        };
        let p = dir.join("m.json");
        save(&mode, &p).unwrap();
        let mut w = HashMap::new();
        w.insert("w".to_string(), (vec![4], vec![1.0, 1.0, 1.0, 1.0]));
        // No budget: passes, size recorded.
        let budgets = VerifyBudgets::default();
        let rep = verify_file(&p, "sha256:abc", &w, &budgets).unwrap();
        assert!(rep.passed);
        assert!(rep.file_bytes.unwrap() > 0);
        // Absurdly small budget: fails on bytes with a file-level reason.
        let tight = VerifyBudgets { max_bytes: Some(10), ..Default::default() };
        let rep2 = verify_file(&p, "sha256:abc", &w, &tight).unwrap();
        assert!(!rep2.passed);
        assert!(rep2.file_reasons.iter().any(|r| r.contains("file_bytes")));
    }

    fn peft_map() -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        // Real PEFT naming, mixed prefixed and bare keys.
        let mut m = HashMap::new();
        m.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
            (vec![8, 576], vec![0.01; 8 * 576]),
        );
        m.insert(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
            (vec![576, 8], vec![0.01; 576 * 8]),
        );
        m.insert(
            "model.layers.1.mlp.down_proj.lora_A.weight".to_string(),
            (vec![8, 1536], vec![0.02; 8 * 1536]),
        );
        m.insert(
            "model.layers.1.mlp.down_proj.lora_B.weight".to_string(),
            (vec![576, 8], vec![0.02; 576 * 8]),
        );
        m
    }

    #[test]
    fn import_lora_maps_peft_naming() {
        let patches = import_lora(&peft_map(), 16.0).unwrap();
        assert_eq!(patches.len(), 2);
        assert_eq!(patches[0].tensor, "model.layers.0.self_attn.q_proj.weight");
        assert_eq!(patches[0].kind, weightsmithy_core::PatchKind::Lora);
        assert_eq!(patches[0].lora.as_ref().unwrap().rank, 8);
        assert_eq!(patches[0].lora.as_ref().unwrap().alpha, 16.0);
        assert_eq!(patches[1].tensor, "model.layers.1.mlp.down_proj.weight");
        // Every imported patch must validate against a matching base numel.
        assert!(patches[0].validate(576 * 576).is_ok());
        assert!(patches[1].validate(576 * 1536).is_ok());
    }

    #[test]
    fn import_lora_rejects_broken_adapters() {
        // Missing B.
        let mut m = HashMap::new();
        m.insert("w.lora_A.weight".to_string(), (vec![2, 4], vec![0.0; 8]));
        assert!(import_lora(&m, 1.0).is_err());
        // Non-LoRA key.
        let mut m2 = HashMap::new();
        m2.insert("w.weight".to_string(), (vec![4], vec![0.0; 4]));
        assert!(import_lora(&m2, 1.0).is_err());
        // Zero alpha.
        assert!(import_lora(&peft_map(), 0.0).is_err());
        // Empty adapter.
        assert!(import_lora(&HashMap::new(), 16.0).is_err());
        // Base names carry the .weight suffix, matching base weight maps.
        let patches = import_lora(&peft_map(), 16.0).unwrap();
        assert!(patches.iter().all(|p| p.tensor.ends_with(".weight")));
    }

    fn gguf_adapter_map() -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        // Layout as the export side writes it: {base}.lora_a (rank, in),
        // {base}.lora_b (out, rank), logical shapes as the loader reports.
        let mut m = HashMap::new();
        m.insert(
            "blk.0.ffn_down.weight.lora_a".to_string(),
            (vec![2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        );
        m.insert(
            "blk.0.ffn_down.weight.lora_b".to_string(),
            (vec![4, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        );
        m
    }

    #[test]
    fn import_gguf_lora_pairs_and_scales() {
        let patches = import_gguf_lora(&gguf_adapter_map(), 1.0).unwrap();
        assert_eq!(patches.len(), 1);
        let p = &patches[0];
        assert_eq!(p.tensor, "blk.0.ffn_down.weight");
        assert_eq!(p.kind, weightsmithy_core::PatchKind::Lora);
        let l = p.lora.as_ref().unwrap();
        assert_eq!(l.rank, 2);
        // File alpha becomes the patch alpha (llama.cpp applies alpha/rank).
        assert_eq!(l.alpha, 1.0);
        assert_eq!(l.a, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert_eq!(l.b.len(), 8);
        // Validates against the matching base numel (4x3).
        assert!(p.validate(12).is_ok());
        assert!(p.validate(10).is_err());
    }

    #[test]
    fn import_gguf_lora_missing_alpha_means_rank() {
        // No adapter.lora.alpha metadata (0.0): alpha = rank -> scale 1.0.
        let patches = import_gguf_lora(&gguf_adapter_map(), 0.0).unwrap();
        assert_eq!(patches[0].lora.as_ref().unwrap().alpha, 2.0);
    }

    #[test]
    fn import_gguf_lora_rejects_broken_adapters() {
        // Missing B.
        let mut m = HashMap::new();
        m.insert("w.lora_a".to_string(), (vec![2, 4], vec![0.0; 8]));
        assert!(import_gguf_lora(&m, 1.0).is_err());
        // Non-LoRA key.
        let mut m2 = HashMap::new();
        m2.insert("w.weight".to_string(), (vec![4], vec![0.0; 4]));
        assert!(import_gguf_lora(&m2, 1.0).is_err());
        // Rank mismatch between A and B.
        let mut m3 = HashMap::new();
        m3.insert("w.lora_a".to_string(), (vec![2, 4], vec![0.0; 8]));
        m3.insert("w.lora_b".to_string(), (vec![4, 3], vec![0.0; 12]));
        assert!(import_gguf_lora(&m3, 1.0).is_err());
        // Non-finite alpha.
        assert!(import_gguf_lora(&gguf_adapter_map(), f32::NAN).is_err());
        // Empty adapter.
        assert!(import_gguf_lora(&HashMap::new(), 1.0).is_err());
        // PEFT-style keys are not GGUF adapter keys.
        assert!(import_gguf_lora(&peft_map(), 1.0).is_err());
    }

    #[test]
    fn adapter_names_roundtrip_both_ways() {
        let cases = [
            ("model.layers.5.self_attn.q_proj.weight", "blk.5.attn_q.weight"),
            ("model.layers.0.self_attn.k_proj.weight", "blk.0.attn_k.weight"),
            ("model.layers.1.self_attn.v_proj.weight", "blk.1.attn_v.weight"),
            ("model.layers.2.self_attn.o_proj.weight", "blk.2.attn_output.weight"),
            ("model.layers.0.mlp.gate_proj.weight", "blk.0.ffn_gate.weight"),
            ("model.layers.0.mlp.up_proj.weight", "blk.0.ffn_up.weight"),
            ("model.layers.0.mlp.down_proj.weight", "blk.0.ffn_down.weight"),
            ("model.layers.2.self_attn.q_norm.weight", "blk.2.attn_q_norm.weight"),
            ("model.layers.2.self_attn.k_norm.weight", "blk.2.attn_k_norm.weight"),
            ("model.layers.4.mlp.gate.weight", "blk.4.ffn_gate_inp.weight"),
            ("model.layers.12.input_layernorm.weight", "blk.12.attn_norm.weight"),
            (
                "model.layers.3.post_attention_layernorm.weight",
                "blk.3.ffn_norm.weight",
            ),
            ("model.embed_tokens.weight", "token_embd.weight"),
            ("model.norm.weight", "output_norm.weight"),
            ("lm_head.weight", "output.weight"),
        ];
        for (hf, gguf) in cases {
            assert_eq!(gguf_adapter_name(hf), gguf, "forward {hf}");
            assert_eq!(gguf_to_hf_adapter_name(gguf).as_deref(), Some(hf), "reverse {gguf}");
        }
        // MoE per-expert linears map to the stacked name with the F1 suffix,
        // and back individually.
        let exp_cases = [
            ("model.layers.5.mlp.experts.0.gate_proj.weight", "blk.5.ffn_gate_exps.weight.E0"),
            ("model.layers.5.mlp.experts.17.up_proj.weight", "blk.5.ffn_up_exps.weight.E17"),
            ("model.layers.0.mlp.experts.63.down_proj.weight", "blk.0.ffn_down_exps.weight.E63"),
        ];
        for (hf, gguf) in exp_cases {
            assert_eq!(gguf_adapter_name(hf), gguf, "forward {hf}");
            assert_eq!(gguf_to_hf_adapter_name(gguf).as_deref(), Some(hf), "reverse {gguf}");
        }
        // Stacked expert tensors are one-to-many: no single HF counterpart.
        assert_eq!(gguf_to_hf_adapter_name("blk.5.ffn_down_exps.weight"), None);
        assert_eq!(gguf_to_hf_adapter_name("blk.5.ffn_gate_exps.weight"), None);
        assert_eq!(gguf_to_hf_adapter_name("blk.5.ffn_up_exps.weight"), None);
        // Non-numeric expert indices are not names.
        assert_eq!(gguf_adapter_name("model.layers.5.mlp.experts.x.down_proj.weight"), "model.layers.5.mlp.experts.x.down_proj.weight");
        assert_eq!(gguf_to_hf_adapter_name("blk.5.ffn_down_exps.weight.Ex"), None);
        // Passthrough names have no HF counterpart.
        assert_eq!(
            gguf_to_hf_adapter_name("blk.3.attn_k.weight").as_deref(),
            Some("model.layers.3.self_attn.k_proj.weight")
        );
        assert_eq!(gguf_to_hf_adapter_name("blk.3.foo.weight"), None);
        assert_eq!(gguf_to_hf_adapter_name("other.weight"), None);
    }

    #[test]
    fn router_tensors_detected_in_both_namings() {
        assert!(is_router_tensor("model.layers.5.mlp.gate.weight"));
        assert!(is_router_tensor("blk.5.ffn_gate_inp.weight"));
        assert!(!is_router_tensor("model.layers.5.mlp.experts.5.gate_proj.weight"));
        assert!(!is_router_tensor("blk.5.ffn_gate_exps.weight"));
        assert!(!is_router_tensor("blk.5.ffn_gate_exps.weight.E5"));
        assert!(!is_router_tensor("blk.5.ffn_gate.weight"));
        assert!(!is_router_tensor("output.weight"));
    }
}

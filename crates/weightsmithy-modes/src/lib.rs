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
        let (shape, base) = weights.get(&p.tensor).ok_or_else(|| {
            anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
        })?;
        let numel = base.len();
        p.validate(numel)?;
        let _ = shape;
        // Materialize the dense delta (shared with load-time application):
        // direction/LoRA patches are inherently dense, so they are judged on
        // bytes + drift, never on touched fraction.
        let deltas: Vec<f64> = weightsmithy_core::materialize_deltas(base, p, &mode.name)?
            .into_iter()
            .map(|d| d as f64)
            .collect();
        let mut max_d = 0.0f32;
        let mut sum_sq_base = 0.0f64;
        let mut sum_sq_delta = 0.0f64;
        for (b, d) in base.iter().zip(deltas.iter()) {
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
                (t, t as f32 / numel.max(1) as f32)
            }
            // Inherently dense: report full coverage, exempt from the fraction budget.
            weightsmithy_core::PatchKind::Direction | weightsmithy_core::PatchKind::Lora => (numel, 0.0),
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
        if deltas.iter().any(|d| !d.is_finite()) {
            reasons.push("non-finite delta".to_string());
        }
        let passed = reasons.is_empty();
        all_ok &= passed;
        tensors.push(VerifyTensor {
            tensor: p.tensor.clone(),
            numel,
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
}

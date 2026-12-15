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
    /// Max fraction of a tensor's elements a mode may touch.
    pub max_touched_fraction: f32,
    /// Max absolute single-element delta.
    pub max_abs_delta: f32,
    /// Max relative L2 norm drift per tensor (|W'-W| / |W|).
    pub max_norm_drift: f32,
}

impl Default for VerifyBudgets {
    fn default() -> Self {
        Self { max_touched_fraction: 0.5, max_abs_delta: 5.0, max_norm_drift: 0.5 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifyReport {
    pub mode: String,
    pub base_id: String,
    pub tensors: Vec<VerifyTensor>,
    pub passed: bool,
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
        let (shape, base) = weights.get(&p.tensor).ok_or_else(|| {
            anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
        })?;
        let numel = base.len();
        p.validate(numel)?;
        let _ = shape;
        let mut max_d = 0.0f32;
        let mut sum_sq_base = 0.0f64;
        let mut sum_sq_delta = 0.0f64;
        // Build sparse delta map for norm math.
        let mut delta = vec![0.0f64; numel];
        for (idx, d) in p.indices.iter().zip(p.deltas.iter()) {
            delta[*idx as usize] += *d as f64;
            if d.abs() > max_d {
                max_d = d.abs();
            }
            if d.abs() > budgets.max_abs_delta {
                // collected below as failure
            }
        }
        for idx in &p.zeroed {
            let d = -(base[*idx as usize] as f64);
            delta[*idx as usize] = d;
            if (d as f32).abs() > max_d {
                max_d = d as f32;
            }
        }
        for (b, d) in base.iter().zip(delta.iter()) {
            sum_sq_base += (*b as f64) * (*b as f64);
            sum_sq_delta += d * d;
        }
        let norm_drift = if sum_sq_base < 1e-18 {
            if sum_sq_delta > 1e-18 { f32::INFINITY } else { 0.0 }
        } else {
            (sum_sq_delta.sqrt() / sum_sq_base.sqrt()) as f32
        };
        let touched = p.indices.len() + p.zeroed.len();
        let frac = touched as f32 / numel.max(1) as f32;
        let mut reasons = Vec::new();
        if frac > budgets.max_touched_fraction {
            reasons.push(format!("touched_fraction {frac:.4} > budget {:.4}", budgets.max_touched_fraction));
        }
        if max_d > budgets.max_abs_delta {
            reasons.push(format!("max_abs_delta {max_d:.4} > budget {:.4}", budgets.max_abs_delta));
        }
        if norm_drift > budgets.max_norm_drift {
            reasons.push(format!("norm_drift {norm_drift:.4} > budget {:.4}", budgets.max_norm_drift));
        }
        // Non-finite deltas always fail.
        if p.deltas.iter().any(|d| !d.is_finite()) {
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
    Ok(VerifyReport { mode: mode.name.clone(), base_id: base_id.to_string(), tensors, passed: all_ok })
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
            patches: vec![TensorPatch {
                tensor: "w".into(),
                indices: vec![1],
                deltas: vec![0.5],
                zeroed: vec![2],
            }],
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
            patches: vec![TensorPatch {
                tensor: "w".into(),
                indices: vec![0, 1, 2, 3],
                deltas: vec![100.0, 100.0, 100.0, 100.0],
                zeroed: vec![],
            }],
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
            patches: vec![TensorPatch {
                tensor: "w".into(),
                indices: vec![0],
                deltas: vec![0.1],
                zeroed: vec![],
            }],
        };
        let mut w = HashMap::new();
        w.insert("w".to_string(), (vec![4], vec![1.0, 1.0, 1.0, 1.0]));
        let rep = verify(&mode, "sha256:abc", &w, &VerifyBudgets::default()).unwrap();
        assert!(rep.passed);
    }
}

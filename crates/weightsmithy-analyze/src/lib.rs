//! Analysis: weight stats + prompt-diff methodology data structures.
//!
//! Prompt-diff methodology (per brief):
//! - Run prompts that keep one constant theme while varying the rest.
//! - Diff activation/weight-state data between runs to isolate
//!   weights/neurons correlated with specific behaviors.
//! - Surface via matrix comparison, per-layer views, neuron activation maps.
//!
//! Phase 2 adds the RepE-aligned path: contrastive captures (N pairs),
//! LAT-style direction extraction (`repe`), baking into weight patches,
//! and fluency-gated verification. See `repe` module.

pub mod repe;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use weightsmithy_core::{BaseWeights, WeightStats, compute_stats};

/// A reproducible prompt set: constant theme + varied prompts + seed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PromptSet {
    pub theme: String,
    pub prompts: Vec<PromptCase>,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PromptCase {
    pub id: String,
    pub prompt: String,
}

/// Per-tensor delta between two runs/snapshots.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TensorDiff {
    pub tensor: String,
    pub count_a: usize,
    pub count_b: usize,
    pub mean_abs_delta: f32,
    pub max_abs_delta: f32,
    pub changed_fraction: f32,
}

/// Side-by-side diff report (activations today, weights now).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiffReport {
    pub theme: String,
    pub seed: u64,
    pub run_a: String,
    pub run_b: String,
    pub threshold: f32,
    pub tensors: Vec<TensorDiff>,
}

/// Dump per-layer stats for a model (Milestone 1.1).
pub fn stats_report<W: BaseWeights + ?Sized>(w: &W) -> Result<Vec<WeightStats>> {
    let mut out = Vec::new();
    for meta in w.list_tensors() {
        let (shape, data) = w.get_f32(&meta.name)?;
        out.push(compute_stats(&meta.name, &shape, &meta.dtype, &data));
    }
    out.sort_by(|a, b| a.tensor.cmp(&b.tensor));
    Ok(out)
}

/// Diff two in-memory weight snapshots (flat f32 per tensor).
/// Same struct will carry activation diffs once tracing lands.
pub fn diff_snapshots(
    _theme: &str,
    _seed: u64,
    _run_a: &str,
    _run_b: &str,
    a: &HashMap<String, Vec<f32>>,
    b: &HashMap<String, Vec<f32>>,
    threshold: f32,
) -> Vec<TensorDiff> {
    let mut names: Vec<&String> = a.keys().chain(b.keys()).collect();
    names.sort();
    names.dedup();
    let mut out = Vec::new();
    for name in names {
        let va = a.get(name);
        let vb = b.get(name);
        match (va, vb) {
            (Some(x), Some(y)) if x.len() == y.len() => {
                let mut max_d = 0.0f32;
                let mut sum_d = 0.0f64;
                let mut changed = 0usize;
                for (px, py) in x.iter().zip(y.iter()) {
                    let d = (px - py).abs();
                    sum_d += d as f64;
                    if d > max_d {
                        max_d = d;
                    }
                    if d > threshold {
                        changed += 1;
                    }
                }
                let n = x.len().max(1) as f32;
                out.push(TensorDiff {
                    tensor: name.clone(),
                    count_a: x.len(),
                    count_b: y.len(),
                    mean_abs_delta: (sum_d / x.len().max(1) as f64) as f32,
                    max_abs_delta: max_d,
                    changed_fraction: changed as f32 / n,
                });
            }
            _ => out.push(TensorDiff {
                tensor: name.clone(),
                count_a: va.map(|v| v.len()).unwrap_or(0),
                count_b: vb.map(|v| v.len()).unwrap_or(0),
                mean_abs_delta: f32::NAN,
                max_abs_delta: f32::NAN,
                changed_fraction: f32::NAN,
            }),
        }
    }
    out
}

pub fn diff_report(
    set: &PromptSet,
    run_a: &str,
    run_b: &str,
    a: &HashMap<String, Vec<f32>>,
    b: &HashMap<String, Vec<f32>>,
    threshold: f32,
) -> DiffReport {
    DiffReport {
        theme: set.theme.clone(),
        seed: set.seed,
        run_a: run_a.to_string(),
        run_b: run_b.to_string(),
        threshold,
        tensors: diff_snapshots(&set.theme, set.seed, run_a, run_b, a, b, threshold),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_detects_sparse_change() {
        let a: HashMap<String, Vec<f32>> =
            [("w".to_string(), vec![1.0, 1.0, 1.0, 1.0])].into();
        let b: HashMap<String, Vec<f32>> =
            [("w".to_string(), vec![1.0, 2.0, 1.0, 1.0])].into();
        let d = diff_snapshots("t", 7, "a", "b", &a, &b, 1e-6);
        assert_eq!(d.len(), 1);
        assert!((d[0].mean_abs_delta - 0.25).abs() < 1e-6);
        assert!((d[0].max_abs_delta - 1.0).abs() < 1e-6);
        assert!((d[0].changed_fraction - 0.25).abs() < 1e-6);
    }

    #[test]
    fn diff_missing_tensor_is_nan() {
        let a: HashMap<String, Vec<f32>> = [("w".to_string(), vec![1.0])].into();
        let b: HashMap<String, Vec<f32>> = Default::default();
        let d = diff_snapshots("t", 0, "a", "b", &a, &b, 0.0);
        assert!(d[0].mean_abs_delta.is_nan());
    }
}

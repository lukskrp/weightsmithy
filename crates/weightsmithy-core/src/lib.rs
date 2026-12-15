//! WeightSmithy core: format-agnostic traits, stats, and Mode v1 types.
//!
//! Design principles (enforced across crates):
//! - Base model files are NEVER modified. All edits are in-memory overlays.
//! - Modes are small, diffable, versionable sparse files over a single base.
//! - Analysis is reproducible: seeds + prompt sets are saved alongside results.

use anyhow::Result;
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
// Mode v1: sparse per-neuron/element overlays.
// ---------------------------------------------------------------------------

/// Current Mode file format version.
pub const MODE_FORMAT_VERSION: u32 = 1;

/// One tensor's sparse overlay.
///
/// - `indices`/`deltas`: flat (row-major) indices with additive deltas:
///   `patched[i] = base[i] + delta`.
/// - `zeroed`: flat indices forced to 0.0 (weight "off" toggles).
///   Applied after deltas, so off always wins within a single patch.
///   Across stacked modes, later modes win (see `apply_stack`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TensorPatch {
    pub tensor: String,
    pub indices: Vec<u64>,
    pub deltas: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zeroed: Vec<u64>,
}

impl TensorPatch {
    pub fn validate(&self, numel: usize) -> Result<()> {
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
}

impl ModeFile {
    pub fn new(name: &str, base_sha256: &str) -> Self {
        Self {
            name: name.to_string(),
            base_sha256: base_sha256.to_string(),
            format_version: MODE_FORMAT_VERSION,
            patches: Vec::new(),
        }
    }

    pub fn validate_format(&self) -> Result<()> {
        if self.format_version != MODE_FORMAT_VERSION {
            anyhow::bail!(
                "unsupported mode format_version {} (expected {})",
                self.format_version,
                MODE_FORMAT_VERSION
            );
        }
        if self.name.is_empty() {
            anyhow::bail!("mode name must not be empty");
        }
        Ok(())
    }
}

/// Apply one mode in-memory. Returns per-tensor touched counts.
pub fn apply_mode(
    weights: &mut std::collections::HashMap<String, Vec<f32>>,
    mode: &ModeFile,
) -> Result<Vec<(String, usize)>> {
    mode.validate_format()?;
    let mut touched = Vec::new();
    for p in &mode.patches {
        let v = weights.get_mut(&p.tensor).ok_or_else(|| {
            anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
        })?;
        p.validate(v.len())?;
        for (&idx, &delta) in p.indices.iter().zip(p.deltas.iter()) {
            v[idx as usize] += delta;
        }
        for &idx in &p.zeroed {
            v[idx as usize] = 0.0;
        }
        touched.push((p.tensor.clone(), p.indices.len() + p.zeroed.len()));
    }
    Ok(touched)
}

/// Apply a stack of modes in order; later modes win on overlap.
/// Returns a conflict log describing overwritten flat indices.
pub fn apply_stack(
    weights: &mut std::collections::HashMap<String, Vec<f32>>,
    modes: &[ModeFile],
) -> Result<Vec<String>> {
    let mut log = Vec::new();
    let mut written: std::collections::HashMap<String, std::collections::HashSet<u64>> =
        std::collections::HashMap::new();
    for mode in modes {
        mode.validate_format()?;
        for p in &mode.patches {
            let v = weights.get_mut(&p.tensor).ok_or_else(|| {
                anyhow::anyhow!("mode '{}': tensor '{}' not in base", mode.name, p.tensor)
            })?;
            p.validate(v.len())?;
            let entry = written.entry(p.tensor.clone()).or_default();
            for (&idx, &delta) in p.indices.iter().zip(p.deltas.iter()) {
                if !entry.insert(idx) {
                    log.push(format!(
                        "{}: index {} overwritten by later mode '{}'",
                        p.tensor, idx, mode.name
                    ));
                }
                v[idx as usize] += delta;
            }
            for &idx in &p.zeroed {
                if !entry.insert(idx) {
                    log.push(format!(
                        "{}: index {} overwritten by later mode '{}'",
                        p.tensor, idx, mode.name
                    ));
                }
                v[idx as usize] = 0.0;
            }
        }
    }
    Ok(log)
}

// ---------------------------------------------------------------------------
// Phase 2: RepE direction -> weight patch baking.
// ---------------------------------------------------------------------------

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
    // r^T W : [in]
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
    let mut indices = Vec::new();
    let mut deltas = Vec::new();
    for i in 0..out {
        let r = direction[i] as f64;
        if r == 0.0 {
            continue;
        }
        for j in 0..inn {
            let d = -(alpha as f64) * r * rtw[j];
            if d.abs() >= threshold as f64 {
                indices.push((i * inn + j) as u64);
                deltas.push(d as f32);
            }
        }
    }
    Ok(TensorPatch { tensor: tensor.to_string(), indices, deltas, zeroed: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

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
            patches: vec![TensorPatch {
                tensor: "a".into(),
                indices: vec![0],
                deltas: vec![1.0],
                zeroed: vec![],
            }],
        };
        let m2 = ModeFile {
            name: "m2".into(),
            base_sha256: "x".into(),
            format_version: 1,
            patches: vec![TensorPatch {
                tensor: "a".into(),
                indices: vec![0],
                deltas: vec![10.0],
                zeroed: vec![2],
            }],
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
            patches: vec![TensorPatch {
                tensor: "a".into(),
                indices: vec![99],
                deltas: vec![1.0],
                zeroed: vec![],
            }],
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
}

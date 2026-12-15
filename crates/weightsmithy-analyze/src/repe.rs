//! RepE-aligned direction extraction (Phase 2).
//!
//! Pipeline (per Zou et al. LAT, CAA, ITI lineage):
//! 1. Contrastive capture: N pairs (T+, T-) differing only in target concept,
//!    same theme otherwise. Recorded per-layer residual vectors.
//! 2. Difference vectors d_i = plus_i - minus_i.
//! 3. Reading vector = mean(d_i) normalized.
//!    Contrast vector = TopPC(d_i) — first principal component.
//! 4. That direction is baked into weights via rank-1 projection
//!    (see `weightsmithy_core::bake_projection_patch`), then sparsified
//!    into a Mode v1 patch. Never hand-pick per-neuron deltas.

use serde::{Deserialize, Serialize};

/// One contrastive pair for a single activation key (e.g. one layer's residual).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContrastPair {
    pub id: String,
    pub plus: Vec<f32>,
    pub minus: Vec<f32>,
}

/// Capture file: N pairs for one activation key + reproducibility metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContrastCapture {
    pub concept: String,
    pub activation_key: String,
    pub dim: usize,
    pub seed: u64,
    pub pairs: Vec<ContrastPair>,
}

/// Extracted steering direction with method provenance.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Direction {
    pub concept: String,
    pub activation_key: String,
    pub method: String,
    pub dim: usize,
    pub n_pairs: usize,
    pub vector: Vec<f32>,
    /// Mean cosine of per-pair diffs to final vector — separability signal.
    pub mean_cosine: f32,
    #[serde(default)]
    pub seed: u64,
}

impl ContrastCapture {
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.pairs.is_empty() {
            anyhow::bail!("capture '{}': no pairs", self.concept);
        }
        if self.dim == 0 {
            anyhow::bail!("capture '{}': dim is 0", self.concept);
        }
        for p in &self.pairs {
            if p.plus.len() != self.dim || p.minus.len() != self.dim {
                anyhow::bail!(
                    "pair '{}': expected dim {}, got plus={} minus={}",
                    p.id,
                    self.dim,
                    p.plus.len(),
                    p.minus.len()
                );
            }
        }
        Ok(())
    }

    pub fn diffs(&self) -> Vec<Vec<f32>> {
        self.pairs
            .iter()
            .map(|p| {
                p.plus
                    .iter()
                    .zip(p.minus.iter())
                    .map(|(a, b)| a - b)
                    .collect()
            })
            .collect()
    }
}

pub fn normalize(v: &[f32]) -> Vec<f32> {
    let n = (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>()).sqrt().max(1e-12);
    v.iter().map(|x| (*x as f64 / n) as f32).collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
    let na = a.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    (dot / (na * nb)) as f32
}

fn mean_vec(diffs: &[Vec<f32>]) -> Vec<f32> {
    let dim = diffs[0].len();
    let n = diffs.len() as f64;
    let mut m = vec![0.0f64; dim];
    for d in diffs {
        for (i, v) in d.iter().enumerate() {
            m[i] += *v as f64;
        }
    }
    m.iter().map(|x| (x / n) as f32).collect()
}

/// Top principal component via power iteration on the covariance of diffs.
/// No external linalg dep; deterministic with fixed iters + seed vector.
pub fn top_pc(diffs: &[Vec<f32>], iters: usize) -> Vec<f32> {
    let dim = diffs[0].len();
    // Center the diffs.
    let m = mean_vec(diffs);
    let centered: Vec<Vec<f32>> = diffs
        .iter()
        .map(|d| d.iter().zip(m.iter()).map(|(x, mu)| x - mu).collect())
        .collect();
    // Power iteration: v <- C v / |C v|, C = X^T X / N (never materialized).
    let mut v = vec![1.0f32 / (dim as f32).sqrt(); dim];
    for _ in 0..iters.max(1) {
        // w = X v
        let mut xv = vec![0.0f64; centered.len()];
        for (i, row) in centered.iter().enumerate() {
            xv[i] = row.iter().zip(v.iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
        }
        // v_new = X^T w / N
        let mut nv = vec![0.0f64; dim];
        for (i, row) in centered.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                nv[j] += (*x as f64) * xv[i];
            }
        }
        let n = centered.len() as f64;
        for x in nv.iter_mut() {
            *x /= n;
        }
        let norm = nv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        v = nv.iter().map(|x| (x / norm) as f32).collect();
    }
    // Sign-align with mean diff so +alpha amplifies the concept.
    let mu = mean_vec(diffs);
    if v.iter().zip(mu.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() < 0.0 {
        v = v.iter().map(|x| -x).collect();
    }
    v
}

/// Extract a normalized direction. method: "mean" (reading vector) or "top-pc" (contrast vector).
pub fn extract_direction(cap: &ContrastCapture, method: &str) -> anyhow::Result<Direction> {
    cap.validate()?;
    let diffs = cap.diffs();
    let raw = match method {
        "mean" => mean_vec(&diffs),
        "top-pc" => top_pc(&diffs, 200),
        _ => anyhow::bail!("unknown method '{method}' (expected 'mean' or 'top-pc')"),
    };
    let vector = normalize(&raw);
    let mean_cosine = diffs.iter().map(|d| cosine(&normalize(d), &vector)).sum::<f32>()
        / diffs.len().max(1) as f32;
    Ok(Direction {
        concept: cap.concept.clone(),
        activation_key: cap.activation_key.clone(),
        method: method.to_string(),
        dim: cap.dim,
        n_pairs: diffs.len(),
        vector,
        mean_cosine,
        seed: cap.seed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap() -> ContrastCapture {
        // All diffs point mostly +x with small noise -> direction ~ [1,0].
        ContrastCapture {
            concept: "terse".into(),
            activation_key: "resid.l1".into(),
            dim: 2,
            seed: 7,
            pairs: vec![
                ContrastPair { id: "a".into(), plus: vec![2.0, 0.1], minus: vec![0.0, 0.0] },
                ContrastPair { id: "b".into(), plus: vec![1.0, -0.1], minus: vec![0.0, 0.0] },
                ContrastPair { id: "c".into(), plus: vec![3.0, 0.0], minus: vec![1.0, 0.05] },
            ],
        }
    }

    #[test]
    fn mean_points_concept() {
        let d = extract_direction(&cap(), "mean").unwrap();
        assert!(d.vector[0] > 0.99);
        assert!(d.n_pairs == 3);
        assert!(d.mean_cosine > 0.9);
    }

    #[test]
    fn top_pc_points_concept() {
        let d = extract_direction(&cap(), "top-pc").unwrap();
        assert!(d.vector[0] > 0.99, "got {:?}", d.vector);
    }

    #[test]
    fn rejects_bad_dim() {
        let mut c = cap();
        c.dim = 2;
        c.pairs[0].plus = vec![1.0];
        assert!(extract_direction(&c, "mean").is_err());
    }
}

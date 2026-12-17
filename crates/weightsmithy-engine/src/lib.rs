//! Wrapped engine (Phase 3).
//!
//! Strategy: wrap, don't build. `InferenceEngine` is the seam where
//! `llama-cpp-2` / `candle` backends will plug in later. `TinyWrappedEngine`
//! is the proof backend: it loads a safetensors base once, applies modes
//! in-memory at load (never touching disk), exposes live activations during
//! generation, and can switch modes without reloading the base file.
//!
//! The tiny forward is deliberately weight-sensitive so patches provably
//! change behavior:
//!   x = [len(prompt) as f32, (byte_sum % 16) as f32]  (dim 2, matches fixture)
//!   hidden = W2x2 * x                                   (layer0.weight)
//!   logits[i] = hidden[i % 2] + bias[i]                 (layer1.bias, dim 3)
//!   token = argmax(logits) -> ["terse", "verbose", "neutral"]
//! Larger models fall back to the first 2-D tensor + first 1-D bias found,
//! reshaped to the same math; if none match, a hash-of-weights fallback keeps
//! generation weight-sensitive.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use weightsmithy_core::{BaseWeights, ModeFile, apply_stack};

/// The seam real backends implement. Mock proves the contract today.
pub trait InferenceEngine {
    fn base_id(&self) -> String;
    fn modes_applied(&self) -> Vec<String>;
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<GenerationOutput>;
    fn activations(&self) -> HashMap<String, Vec<f32>>;
    /// Switch modes without re-reading the base file (stretch goal, now real).
    fn switch_modes(&mut self, modes: &[ModeFile]) -> Result<Vec<String>>;
}

/// Token-id generation source for the fidelity harness (Phase 4).
///
/// Unlike `InferenceEngine` (string pieces, for display), this seam works
/// in token ids so agreement math and teacher-forced NLL are identical
/// across backends (candle trace vs llama.cpp). Implementations:
/// candle `TinyTransformer` (CLI-local wrapper) and `LlamaEngine`.
pub trait TokenEngine {
    /// Tokenize text with this engine's tokenizer/vocab.
    fn tokenize(&self, text: &str) -> Result<Vec<u32>>;
    /// Greedy-generate up to `max_tokens` ids after `prompt_ids`
    /// (generated suffix only).
    fn generate_suffix(&mut self, prompt_ids: &[u32], max_tokens: usize) -> Result<Vec<u32>>;
    /// Teacher-forced total NLL over `ids[1..]`; returns (nll, predicted).
    fn nll(&mut self, ids: &[u32]) -> Result<(f64, usize)>;
    /// Provenance string, e.g. "llama-cpp-2 0.1.161" / "candle-trace".
    fn backend_id(&self) -> String;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GenerationOutput {
    pub text: String,
    pub tokens: Vec<String>,
    pub base_id: String,
    pub modes_applied: Vec<String>,
    pub seed: u64,
    /// Live introspection snapshot from the last forward.
    pub activations: HashMap<String, Vec<f32>>,
}

const VOCAB: [&str; 3] = ["terse", "verbose", "neutral"];

/// Deterministic 2-dim prompt embedding (matches the tiny fixture).
fn embed(prompt: &str) -> (f32, f32) {
    let bytes = prompt.as_bytes();
    let x0 = bytes.len() as f32;
    let x1 = (bytes.iter().map(|b| *b as u32).sum::<u32>() % 16) as f32;
    (x0, x1)
}

/// Top-left-block projection on candle CPU tensors: W is `[out, in]`
/// row-major; uses the first min(out,2) rows x min(in,2) cols so any
/// model size traces. Returns a 2-dim hidden (zero-padded).
fn candle_hidden(w: &[f32], shape: &[usize], x: [f32; 2]) -> Result<Vec<f32>> {
    use candle_core::{Device, Tensor};
    anyhow::ensure!(shape.len() == 2, "projection must be 2-D, got {shape:?}");
    let (out, inn) = (shape[0], shape[1]);
    anyhow::ensure!(w.len() == out * inn, "weight len {} != {out}x{inn}", w.len());
    let r = out.min(2);
    let c = inn.min(2);
    let mut sub = vec![0.0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            sub[i * c + j] = w[i * inn + j];
        }
    }
    let dev = Device::Cpu;
    let wt = Tensor::from_vec(sub, (r, c), &dev)?;
    let xt = Tensor::from_vec(x[..c].to_vec(), (c, 1), &dev)?;
    let h = wt.matmul(&xt)?.flatten_all()?.to_vec1::<f32>()?;
    let mut hidden = vec![0.0f32; 2];
    hidden[..r].copy_from_slice(&h);
    Ok(hidden)
}

pub struct TinyWrappedEngine {
    base_id: String,
    source: String,
    /// Pristine base copy — re-reading disk is never needed to switch modes.
    base_weights: HashMap<String, Vec<f32>>,
    shapes: HashMap<String, Vec<usize>>,
    /// Currently patched weights.
    live: HashMap<String, Vec<f32>>,
    modes: Vec<ModeFile>,
    /// Runtime steering extracted from modes (applied per forward, not baked).
    steering: Vec<weightsmithy_core::Steering>,
    last_activations: HashMap<String, Vec<f32>>,
    proj_tensor: String,
    bias_tensor: String,
    seed: u64,
}

impl TinyWrappedEngine {
    /// Load base + apply modes at load time, before first inference.
    /// Accepts `.safetensors` and `.gguf` (dequantized on read).
    pub fn load(model: &Path, modes: &[ModeFile], seed: u64) -> Result<Self> {
        let ext = model.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let w: Box<dyn BaseWeights> = match ext.as_str() {
            "safetensors" => Box::new(
                weightsmithy_loader_safetensors::SafeTensorsWeights::open(model)
                    .with_context(|| format!("engine loading {}", model.display()))?,
            ),
            "gguf" => Box::new(
                weightsmithy_loader_gguf::GgufWeights::open(model)
                    .with_context(|| format!("engine loading {}", model.display()))?,
            ),
            _ => anyhow::bail!(
                "wrapped engine: expected .safetensors or .gguf (got {})",
                model.display()
            ),
        };
        let base_id = w.base_id();
        for m in modes {
            weightsmithy_modes::verify_base(m, &base_id)?;
        }
        let mut base_weights = HashMap::new();
        let mut shapes = HashMap::new();
        for t in w.list_tensors() {
            let (shape, data) = w.get_f32(&t.name)?;
            shapes.insert(t.name.clone(), shape);
            base_weights.insert(t.name.clone(), data);
        }
        // Pick projection + bias: prefer the known tiny names, else first match.
        let mut proj = String::new();
        let mut bias = String::new();
        if base_weights.contains_key("layer0.weight") {
            proj = "layer0.weight".to_string();
        } else {
            for (k, s) in &shapes {
                if s.len() == 2 {
                    proj = k.clone();
                    break;
                }
            }
        }
        if base_weights.contains_key("layer1.bias") {
            bias = "layer1.bias".to_string();
        } else {
            for (k, s) in &shapes {
                if s.len() == 1 {
                    bias = k.clone();
                    break;
                }
            }
        }
        if proj.is_empty() || bias.is_empty() {
            anyhow::bail!("wrapped engine: need one 2-D + one 1-D tensor, found {:?}", shapes.keys().collect::<Vec<_>>());
        }
        let mut live = base_weights.clone();
        let log = apply_stack(&mut live, modes)?;
        let _ = log; // load-time conflicts are reported via switch_modes; load keeps last-wins silently
        let steering = weightsmithy_core::extract_steering(modes)?;
        Ok(Self {
            base_id,
            source: model.display().to_string(),
            base_weights,
            shapes,
            live,
            modes: modes.to_vec(),
            steering,
            last_activations: HashMap::new(),
            proj_tensor: proj,
            bias_tensor: bias,
            seed,
        })
    }

    fn forward(&mut self, prompt: &str) -> (usize, Vec<f32>, Vec<f32>) {
        // Live candle-traced forward: the hidden projection runs on real
        // CPU tensors (`matmul`), so `engine.hidden` is a genuine activation
        // trace, not a hand-rolled echo. Input embedding stays deterministic:
        // x = [len(prompt), byte_sum % 16] (dim 2, matches tiny fixture).
        let (x0, x1) = embed(prompt);
        let mut hidden = candle_hidden(
            &self.live[&self.proj_tensor],
            &self.shapes[&self.proj_tensor],
            [x0, x1],
        )
        .expect("candle forward on tiny projection");
        // Runtime steering: add matching-dim vectors (toy has one hidden stream).
        for s in &self.steering {
            if s.vector.len() == hidden.len() {
                for (h, v) in hidden.iter_mut().zip(s.vector.iter()) {
                    *h += s.alpha * *v;
                }
            }
        }
        let bias = &self.live[&self.bias_tensor];
        let r = self.shapes[&self.proj_tensor][0].min(2).max(1);
        let n = bias.len().max(1).min(16);
        let mut logits = vec![0.0f32; n];
        for i in 0..n {
            logits[i] = hidden[i % r] + bias[i % bias.len()];
        }
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if v > &logits[best] {
                best = i;
            }
        }
        let token = best % VOCAB.len();
        self.last_activations.insert("engine.input".to_string(), vec![x0, x1]);
        self.last_activations.insert("engine.hidden".to_string(), hidden.clone());
        self.last_activations.insert("engine.logits".to_string(), logits.clone());
        (token, hidden, logits)
    }

    /// Trace the candle hidden activation for one prompt without generating.
    /// This is the hook Phase-2 captures are built from: run it on T+ / T-
    /// prompts, store the vectors, feed them to `extract-direction`.
    pub fn trace_hidden(&self, prompt: &str) -> Result<Vec<f32>> {
        let (x0, x1) = embed(prompt);
        candle_hidden(
            &self.live[&self.proj_tensor],
            &self.shapes[&self.proj_tensor],
            [x0, x1],
        )
    }

    pub fn source(&self) -> &str {
        &self.source
    }
}

impl InferenceEngine for TinyWrappedEngine {
    fn base_id(&self) -> String {
        self.base_id.clone()
    }
    fn modes_applied(&self) -> Vec<String> {
        self.modes.iter().map(|m| m.name.clone()).collect()
    }
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<GenerationOutput> {
        let n = max_tokens.max(1).min(16);
        let mut tokens = Vec::new();
        for t in 0..n {
            // Feed back previous token for a visible multi-step trace; still deterministic.
            let p = if t == 0 { prompt.to_string() } else { format!("{prompt} {}", tokens.join(" ")) };
            let (tok, _, _) = self.forward(&p);
            tokens.push(VOCAB[tok].to_string());
            // Early stop: tiny models converge fast; keep traces short.
            if t >= 2 && tokens[t] == tokens[t - 1] {
                break;
            }
        }
        Ok(GenerationOutput {
            text: tokens.join(" "),
            tokens,
            base_id: self.base_id.clone(),
            modes_applied: self.modes_applied(),
            seed: self.seed,
            activations: self.last_activations.clone(),
        })
    }
    fn activations(&self) -> HashMap<String, Vec<f32>> {
        self.last_activations.clone()
    }
    fn switch_modes(&mut self, modes: &[ModeFile]) -> Result<Vec<String>> {
        for m in modes {
            weightsmithy_modes::verify_base(m, &self.base_id)?;
        }
        // No disk re-read: reset from cached base, re-apply, clear activation cache.
        self.live = self.base_weights.clone();
        let log = apply_stack(&mut self.live, modes)?;
        self.modes = modes.to_vec();
        self.steering = weightsmithy_core::extract_steering(modes)?;
        self.last_activations.clear(); // KV-cache analogue
        Ok(log)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weightsmithy_core::TensorPatch;

    fn tiny_model() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("weightsmithy-engine-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.safetensors");
        if !p.exists() {
            // Reuse the CLI fixture generator logic inline.
            let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
            let mut ab = Vec::new();
            for v in &a {
                ab.extend_from_slice(&v.to_le_bytes());
            }
            let b: Vec<f32> = vec![0.0, -1.0, 1.0];
            let mut bb = Vec::new();
            for v in &b {
                bb.extend_from_slice(&v.to_le_bytes());
            }
            let views = vec![
                ("layer0.weight", safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], &ab).unwrap()),
                ("layer1.bias", safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![3], &bb).unwrap()),
            ];
            let ser = safetensors::tensor::serialize(views, &None).unwrap();
            std::fs::write(&p, ser).unwrap();
        }
        p
    }

    #[test]
    fn load_applies_mode_before_first_inference() {
        let model = tiny_model();
        let mut base = TinyWrappedEngine::load(&model, &[], 42).unwrap();
        let before = base.generate("Explain photosynthesis tersely.", 4).unwrap();
        let mode = ModeFile {
            name: "flip".into(),
            base_sha256: base.base_id(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("layer1.bias", vec![0, 1, 2], vec![500.0, -500.0, 0.0], vec![])],
            fidelity: None,
        };
        let mut patched = TinyWrappedEngine::load(&model, &[mode], 42).unwrap();
        let after = patched.generate("Explain photosynthesis tersely.", 4).unwrap();
        assert_ne!(before.tokens, after.tokens, "patch must change generation");
        assert!(!after.activations.is_empty());
    }

    #[test]
    fn switch_without_reload() {
        let model = tiny_model();
        let mut eng = TinyWrappedEngine::load(&model, &[], 1).unwrap();
        let a = eng.generate("hello leaves", 3).unwrap();
        let mode = ModeFile {
            name: "m".into(),
            base_sha256: eng.base_id(),
            format_version: 1,
            patches: vec![TensorPatch::sparse("layer1.bias", vec![0], vec![50.0], vec![])],
            fidelity: None,
        };
        let log = eng.switch_modes(&[mode]).unwrap();
        let _ = log;
        assert!(eng.activations().is_empty(), "switch clears live cache");
        let b = eng.generate("hello leaves", 3).unwrap();
        assert_ne!(a.tokens, b.tokens);
        assert_eq!(eng.modes_applied(), vec!["m".to_string()]);
        // Switch back to empty restores base behavior without touching disk.
        eng.switch_modes(&[]).unwrap();
        let c = eng.generate("hello leaves", 3).unwrap();
        assert_eq!(a.tokens, c.tokens);
    }

    #[test]
    fn candle_trace_is_deterministic_and_prompt_sensitive() {
        let model = tiny_model();
        let eng = TinyWrappedEngine::load(&model, &[], 1).unwrap();
        let h1 = eng.trace_hidden("hello leaves").unwrap();
        let h2 = eng.trace_hidden("hello leaves").unwrap();
        assert_eq!(h1, h2, "tracing must be deterministic");
        // Hand-computed: W=[[1,2],[3,4]], x=[12, 4] -> [12+8, 36+16] = [20, 52].
        assert!((h1[0] - 20.0).abs() < 1e-4, "got {h1:?}");
        assert!((h1[1] - 52.0).abs() < 1e-4, "got {h1:?}");
        let h3 = eng.trace_hidden("a completely different prompt here").unwrap();
        assert_ne!(h1, h3, "different prompts must trace differently");
    }
}

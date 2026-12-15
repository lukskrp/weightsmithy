use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::path::PathBuf;
use weightsmithy_core::BaseWeights;

#[derive(Parser)]
#[command(name = "weightsmithy", about = "WeightSmithy: analyze and patch model weights via swappable modes")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Dump per-layer weight stats (Milestone 1.1). safetensors first; GGUF errors loudly.
    Stats {
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Diff two weight snapshots saved as JSON {tensor: [f32...]} (proves diff machinery).
    DiffWeights {
        a: PathBuf,
        b: PathBuf,
        #[arg(long, default_value = "diff")]
        theme: String,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 1e-6)]
        threshold: f32,
    },
    /// Apply one mode to a base model in-memory and report touched counts (PoC path).
    Apply {
        model: PathBuf,
        mode: PathBuf,
    },
    /// Apply a stack of modes in order; later modes win. Prints conflict log.
    ApplyStack {
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        modes: Vec<PathBuf>,
    },
    /// Extract a RepE direction from a contrastive capture file (Phase 2).
    ExtractDirection {
        captures: PathBuf,
        #[arg(long, default_value = "top-pc", value_parser = ["mean", "top-pc"])]
        method: String,
        out: PathBuf,
    },
    /// Bake a direction into a sparse Mode patch via rank-1 projection (Phase 2).
    BakeMode {
        model: PathBuf,
        direction: PathBuf,
        /// Weight tensor to edit, e.g. layer0.weight ([out,in] row-major).
        #[arg(long)]
        tensor: String,
        #[arg(long, default_value_t = 1.0)]
        alpha: f32,
        #[arg(long, default_value_t = 1e-6)]
        threshold: f32,
        #[arg(long)]
        name: String,
        out: PathBuf,
    },
    /// Verify a mode: base binding + bounds + fluency budgets (Phase 2 gate).
    Verify {
        model: PathBuf,
        mode: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        max_touched_fraction: f32,
        #[arg(long, default_value_t = 5.0)]
        max_abs_delta: f32,
        #[arg(long, default_value_t = 0.5)]
        max_norm_drift: f32,
    },
    /// Generate with modes applied at load (Phase 3 wrapped engine proof).
    Generate {
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, value_delimiter = ',')]
        modes: Vec<PathBuf>,
        #[arg(long, default_value_t = 4)]
        max_tokens: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Inspect live activations during generation (Phase 3 introspection).
    Inspect {
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, value_delimiter = ',')]
        modes: Vec<PathBuf>,
    },
    /// Trace a real candle transformer: dump per-layer hooks for one prompt.
    Trace {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 2)]
        layers: usize,
        #[arg(long, default_value_t = 16)]
        dim: usize,
    },
    /// Build RepE contrast captures from live candle traces (plus/minus pairs).
    TraceCaptures {
        #[arg(long)]
        concept: String,
        #[arg(long, value_delimiter = ',')]
        plus: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        minus: Vec<String>,
        #[arg(long, default_value = "resid_post")]
        stream: String,
        /// Layer index, or "all" for a per-layer sweep.
        #[arg(long, default_value = "all")]
        layer: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        out: PathBuf,
    },
    /// Autoregressive generation with RoPE + KV-cache (Phase A).
    GenerateTrace {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn open_any(path: &PathBuf) -> Result<Box<dyn BaseWeights>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    if ext == "safetensors" {
        let w = weightsmithy_loader_safetensors::SafeTensorsWeights::open(path)?;
        Ok(Box::new(w))
    } else if ext == "gguf" {
        let w = weightsmithy_loader_gguf::GgufWeights::open(path)?;
        Ok(Box::new(w))
    } else {
        anyhow::bail!("unsupported model extension for '{}' (expected .safetensors or .gguf)", path.display())
    }
}

fn load_base_map(w: &dyn BaseWeights) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
    let mut mem = HashMap::new();
    for t in w.list_tensors() {
        let (shape, data) = w.get_f32(&t.name)?;
        mem.insert(t.name, (shape, data));
    }
    Ok(mem)
}

/// Insert `.suffix` before the file extension: `caps.json` -> `caps.layer1.json`.
fn suffixed(path: &PathBuf, suffix: &str) -> PathBuf {
    match path.file_stem().and_then(|s| s.to_str()) {
        Some(stem) => {
            let mut name = format!("{stem}.{suffix}");
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                name.push('.');
                name.push_str(ext);
            }
            path.with_file_name(name)
        }
        None => path.clone(),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Stats { model, json } => {
            let w = open_any(&model)?;
            let report = weightsmithy_analyze::stats_report(w.as_ref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("base: {}  source: {}", w.base_id(), w.source());
                println!(
                    "{:<48} {:>12} {:>12} {:>12} {:>12} {:>12} {:>10}",
                    "tensor", "mean", "std", "min", "max", "mean|.|", "sparsity"
                );
                for s in &report {
                    println!(
                        "{:<48} {:>12.6} {:>12.6} {:>12.6} {:>12.6} {:>12.6} {:>10.4}",
                        s.tensor, s.mean, s.std, s.min, s.max, s.mean_abs, s.sparsity_zero
                    );
                }
            }
            Ok(())
        }
        Cmd::DiffWeights { a, b, theme, seed, threshold } => {
            let read = |p: &PathBuf| -> Result<HashMap<String, Vec<f32>>> {
                let t = std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?;
                Ok(serde_json::from_str(&t).context("parsing snapshot JSON")?)
            };
            let sa = read(&a)?;
            let sb = read(&b)?;
            let diffs = weightsmithy_analyze::diff_snapshots(&theme, seed, "a", "b", &sa, &sb, threshold);
            println!("{}", serde_json::to_string_pretty(&diffs)?);
            Ok(())
        }
        Cmd::Apply { model, mode } => {
            let w = open_any(&model)?;
            let m = weightsmithy_modes::load(&mode)?;
            weightsmithy_modes::verify_base(&m, &w.base_id())?;
            let base = load_base_map(w.as_ref())?;
            let mut mem: HashMap<String, Vec<f32>> =
                base.into_iter().map(|(k, (_, v))| (k, v)).collect();
            let touched = weightsmithy_core::apply_mode(&mut mem, &m)?;
            println!("applied mode '{}' to {}", m.name, w.base_id());
            for (t, n) in touched {
                println!("  {t}: {n} elements touched");
            }
            Ok(())
        }
        Cmd::ApplyStack { model, modes } => {
            let w = open_any(&model)?;
            let mut loaded = Vec::new();
            for p in &modes {
                let m = weightsmithy_modes::load(p)?;
                weightsmithy_modes::verify_base(&m, &w.base_id())?;
                loaded.push(m);
            }
            let base = load_base_map(w.as_ref())?;
            let mut mem: HashMap<String, Vec<f32>> =
                base.into_iter().map(|(k, (_, v))| (k, v)).collect();
            let log = weightsmithy_core::apply_stack(&mut mem, &loaded)?;
            println!("applied stack of {} modes to {}", loaded.len(), w.base_id());
            if log.is_empty() {
                println!("no conflicts");
            } else {
                println!("conflicts (later wins):");
                for line in log {
                    println!("  {line}");
                }
            }
            Ok(())
        }
        Cmd::ExtractDirection { captures, method, out } => {
            let text = std::fs::read_to_string(&captures)
                .with_context(|| format!("reading {}", captures.display()))?;
            let cap: weightsmithy_analyze::repe::ContrastCapture =
                serde_json::from_str(&text).context("parsing captures JSON")?;
            let dir = weightsmithy_analyze::repe::extract_direction(&cap, &method)?;
            std::fs::write(&out, serde_json::to_string_pretty(&dir)?)
                .with_context(|| format!("writing {}", out.display()))?;
            println!(
                "extracted {} direction dim={} n={} mean_cosine={:.4} -> {}",
                dir.method,
                dir.dim,
                dir.n_pairs,
                dir.mean_cosine,
                out.display()
            );
            Ok(())
        }
        Cmd::BakeMode { model, direction, tensor, alpha, threshold, name, out } => {
            let w = open_any(&model)?;
            let text = std::fs::read_to_string(&direction)
                .with_context(|| format!("reading {}", direction.display()))?;
            let dir: weightsmithy_analyze::repe::Direction =
                serde_json::from_str(&text).context("parsing direction JSON")?;
            let (shape, base) = w.get_f32(&tensor)
                .with_context(|| format!("tensor '{tensor}' not in base"))?;
            let patch = weightsmithy_core::bake_projection_patch(
                &tensor, &shape, &base, &dir.vector, alpha, threshold,
            )?;
            let touched = patch.indices.len();
            let mut mode = weightsmithy_core::ModeFile::new(&name, &w.base_id());
            mode.patches.push(patch);
            weightsmithy_modes::save(&mode, &out)?;
            println!(
                "baked mode '{name}' from {} (alpha={alpha} threshold={threshold}) -> {} ({touched} sparse entries)",
                direction.display(),
                out.display()
            );
            Ok(())
        }
        Cmd::Verify { model, mode, max_touched_fraction, max_abs_delta, max_norm_drift } => {
            let w = open_any(&model)?;
            let m = weightsmithy_modes::load(&mode)?;
            let base = load_base_map(w.as_ref())?;
            let budgets = weightsmithy_modes::VerifyBudgets {
                max_touched_fraction,
                max_abs_delta,
                max_norm_drift,
            };
            let rep = weightsmithy_modes::verify(&m, &w.base_id(), &base, &budgets)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.passed {
                anyhow::bail!("verify FAILED for mode '{}'", m.name);
            }
            println!("verify PASSED for mode '{}'", m.name);
            Ok(())
        }
        Cmd::Generate { model, prompt, modes, max_tokens, seed } => {
            use weightsmithy_engine::{InferenceEngine, TinyWrappedEngine};
            let mut loaded = Vec::new();
            for p in &modes {
                loaded.push(weightsmithy_modes::load(p)?);
            }
            let mut eng = TinyWrappedEngine::load(&model, &loaded, seed)?;
            let out = eng.generate(&prompt, max_tokens)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Cmd::Inspect { model, prompt, modes } => {
            use weightsmithy_engine::{InferenceEngine, TinyWrappedEngine};
            let mut loaded = Vec::new();
            for p in &modes {
                loaded.push(weightsmithy_modes::load(p)?);
            }
            let mut eng = TinyWrappedEngine::load(&model, &loaded, 42)?;
            let out = eng.generate(&prompt, 3)?;
            println!("prompt: {prompt}");
            println!("tokens: {}", out.text);
            println!("modes: {:?}", out.modes_applied);
            for (k, v) in &out.activations {
                println!("  {k}: {v:?}");
            }
            Ok(())
        }
        Cmd::Trace { prompt, layers, dim } => {
            use weightsmithy_trace::{TinyTransformer, TraceConfig};
            anyhow::ensure!(dim % 4 == 0, "dim must split across 4 heads");
            let m = TinyTransformer::new(TraceConfig { layers, dim, ..Default::default() })?;
            let tr = m.forward(&prompt, None, None)?;
            println!("{}", serde_json::to_string_pretty(&tr)?);
            println!("top next byte: {}", m.top_byte(&prompt)?);
            Ok(())
        }
        Cmd::TraceCaptures { concept, plus, minus, stream, layer, seed, out } => {
            use weightsmithy_trace::{TinyTransformer, TraceConfig, build_all_layers, build_capture};
            anyhow::ensure!(plus.len() == minus.len() && !plus.is_empty(), "need N>0 matched plus/minus pairs");
            let pairs: Vec<(String, String)> =
                plus.into_iter().zip(minus.into_iter()).collect();
            let m = TinyTransformer::new(TraceConfig { seed, ..Default::default() })?;
            if layer == "all" {
                let caps = build_all_layers(&concept, &stream, seed, &m, &pairs)?;
                let mut keys: Vec<_> = caps.keys().collect();
                keys.sort();
                for l in keys {
                    let p = suffixed(&out, &format!("layer{l}"));
                    std::fs::write(&p, serde_json::to_string_pretty(&caps[l])?)?;
                    println!("wrote {}", p.display());
                }
            } else {
                let l: usize = layer.parse().context("layer must be an index or 'all'")?;
                let cap = build_capture(&concept, l, &stream, seed, &m, &pairs)?;
                std::fs::write(&out, serde_json::to_string_pretty(&cap)?)?;
                println!("wrote {}", out.display());
            }
            Ok(())
        }
        Cmd::GenerateTrace { prompt, max_tokens, temperature, seed } => {
            use weightsmithy_trace::{TinyTransformer, TraceConfig};
            let m = TinyTransformer::new(TraceConfig { seed, ..Default::default() })?;
            let out = m.generate(&prompt, max_tokens, temperature, seed, None)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
    }
}

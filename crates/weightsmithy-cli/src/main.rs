use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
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
    /// Bake a direction into a Mode patch (Phase 2 sparsifies; M1 stores it directly).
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
        /// Store the direction itself (v2) instead of sparsifying it.
        #[arg(long, default_value_t = false)]
        from_direction: bool,
        /// Store a rank-1 LoRA factorization of the projection (v2, works on
        /// every linear layer). Exclusive with --from-direction.
        #[arg(long, default_value_t = false)]
        as_lora: bool,
        /// Store a runtime steering patch instead of a weight patch: adds
        /// alpha*v to a residual stream during generation. The tensor names
        /// the layer to steer (e.g. model.layers.5.mlp.down_proj).
        #[arg(long, default_value_t = false)]
        as_steer: bool,
        /// Residual stream to steer with --as-steer.
        #[arg(long, default_value = "resid_post")]
        stream: String,
        #[arg(long)]
        name: String,
        out: PathBuf,
    },
    /// Verify a mode: base binding + bounds + fluency budgets (Phase 2 gate, M4 file gate).
    Verify {
        model: PathBuf,
        mode: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        max_touched_fraction: f32,
        #[arg(long, default_value_t = 5.0)]
        max_abs_delta: f32,
        #[arg(long, default_value_t = 0.5)]
        max_norm_drift: f32,
        /// Max mode file size in bytes (the colleague-test budget). Default 100 MB.
        #[arg(long, default_value_t = 100_000_000)]
        max_bytes: u64,
        /// Fail closed unless the mode file carries a fidelity report (see `fidelity --attach`).
        #[arg(long, default_value_t = false)]
        require_fidelity: bool,
    },
    /// Import a standard LoRA adapter file as a v2 lora mode.
    /// Two formats: PEFT safetensors (`*.lora_A/B.weight` + `--alpha` or
    /// `--adapter-config`) and standard llama.cpp GGUF adapters
    /// (`{tensor}.lora_a/b` + in-file `adapter.lora.alpha`, overridable
    /// with `--alpha`). GGUF tensor names are remapped to HF names when the
    /// base is a safetensors model.
    ImportLora {
        #[arg(long)]
        adapter: PathBuf,
        /// adapter_config.json (provides lora_alpha unless --alpha is given).
        #[arg(long)]
        adapter_config: Option<PathBuf>,
        #[arg(long)]
        base: PathBuf,
        /// LoRA alpha (PEFT scaling = alpha/rank). Overrides adapter_config.json.
        #[arg(long)]
        alpha: Option<f32>,
        #[arg(long)]
        name: String,
        out: PathBuf,
    },
    /// Diff a finetune against its original: emit a v2 mode (per-tensor best
    /// representation: LoRA-SVD / sparse / refused) plus a reconstruction
    /// report. The mode binds to --base. Supports safetensors and GGUF on
    /// either side (mixed formats align by name normalization).
    DiffRecipe {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        tuned: PathBuf,
        #[arg(long)]
        name: String,
        /// Target residual fraction ||Δ−fit|| / ||Δ|| per tensor.
        #[arg(long, default_value_t = 0.05)]
        max_rel_err: f32,
        /// Largest LoRA rank tried (candidates 1,2,4,8 up to this).
        #[arg(long, default_value_t = 8)]
        max_rank: usize,
        /// Total estimated mode bytes budget (JSON estimate).
        #[arg(long, default_value_t = 100_000_000)]
        max_bytes: u64,
        /// Noise-floor multiplier: skip tensors whose delta is within this
        /// multiple of the estimated requant noise (0 = never skip).
        #[arg(long, default_value_t = 1.0)]
        noise_mult: f32,
        /// Only diff tensors whose patch/group name contains one of these
        /// substrings (comma-separated). Default: all.
        #[arg(long, value_delimiter = ',')]
        tensors: Vec<String>,
        /// Also write a reproduce script pinning base/mode/commands.
        #[arg(long)]
        emit_script: Option<PathBuf>,
        /// HF repo id to fetch --base from in the reproduce script.
        #[arg(long)]
        base_repo: Option<String>,
        /// HF repo id to fetch --tuned from in the reproduce script.
        #[arg(long)]
        tuned_repo: Option<String>,
        /// Emit JSONL progress events on stderr (progress/refused/unmatched/done).
        #[arg(long)]
        progress: bool,
        /// Plan only: print the slice plan as JSON and exit (no fitting, no writes).
        #[arg(long)]
        dry_run: bool,
        out: PathBuf,
    },
    /// Export LoRA mode(s) as a standard llama.cpp GGUF adapter
    /// (`general.type=adapter`), loadable by any llama.cpp consumer.
    /// Inverse of `import-lora` on a GGUF adapter. Needs `--features llama`.
    ExportLora {
        /// GGUF base (provides `general.architecture` + the mode's base id).
        #[arg(long)]
        base: PathBuf,
        #[arg(long, value_delimiter = ',')]
        modes: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Load once, generate with modes A, switch to modes B in place, generate
    /// again. Exercises LlamaEngine::reload live (adapter switches need no
    /// model reload; byte-path switches rematerialize). Reports timings.
    LlamaSwitch {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        modes_a: Vec<PathBuf>,
        #[arg(long, value_delimiter = ',')]
        modes_b: Vec<PathBuf>,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// GPU layers to offload (llama backend; needs a CUDA build). 0 = CPU.
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: u32,
    },
    /// Measure a mode's behavior preservation: greedy agreement + perplexity drift (M4).
    /// Backend: candle (needs --config/--tokenizer) or llama (GGUF, no config needed).
    Fidelity {
        #[arg(long)]
        model: PathBuf,
        /// candle (default for safetensors) or llama (default for .gguf).
        #[arg(long)]
        backend: Option<String>,
        /// Required for the candle backend.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Required for the candle backend.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        mode: PathBuf,
        /// Comma-separated eval prompts.
        #[arg(long, value_delimiter = ',')]
        prompts: Vec<String>,
        #[arg(long, default_value = "Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into oxygen and glucose.")]
        calibration: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Max allowed (patched-base)/base perplexity fraction.
        #[arg(long, default_value_t = 0.10)]
        max_ppl_delta_frac: f32,
        /// Min allowed mean greedy-agreement.
        #[arg(long, default_value_t = 0.5)]
        min_agreement: f32,
        /// Write the report into the mode file (enables `verify --require-fidelity`).
        #[arg(long, default_value_t = false)]
        attach: bool,
        /// GPU layers to offload (llama backend; needs a CUDA build). 0 = CPU.
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: u32,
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
    /// Default: byte-level toy model. With --model/--config/--tokenizer:
    /// real pretrained Llama-family model + HF tokenizer.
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
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Autoregressive generation with RoPE + KV-cache (Phase A).
    GenerateTrace {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate with a real pretrained Llama-family model (Phase B).
    /// --backend candle (default): full hooks + any format. --backend llama
    /// (needs --features llama): llama.cpp on a GGUF file, F32/F16 patching.
    GenerateReal {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        prompt: String,
        #[arg(long, value_delimiter = ',')]
        modes: Vec<PathBuf>,
        #[arg(long, default_value = "candle")]
        backend: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// GPU layers to offload (llama backend; needs a CUDA build). 0 = CPU.
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: u32,
    },
    /// Perplexity of a text under a real model (Phase B eval gate).
    Perplexity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        text: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
    },
}

fn open_any(path: &PathBuf) -> Result<Box<dyn BaseWeights>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if path.is_dir() || ext == "safetensors" || fname.ends_with(".safetensors.index.json") {
        let w = weightsmithy_loader_safetensors::SafeTensorsWeights::open(path)?;
        Ok(Box::new(w))
    } else if ext == "gguf" {
        let w = weightsmithy_loader_gguf::GgufWeights::open(path)?;
        Ok(Box::new(w))
    } else {
        anyhow::bail!("unsupported model extension for '{}' (expected .safetensors or .gguf)", path.display())
    }
}

/// Fetch one aligned diff slice: whole tensor when `expert` is `None`,
/// else one expert slice of the (cached) stacked whole tensor.
fn fetch_diff_slice(
    w: &dyn BaseWeights,
    tensor: &str,
    expert: Option<usize>,
    dims: &[usize],
    inn: usize,
    out: usize,
    experts: usize,
    cache: &mut Option<(String, Vec<usize>, Vec<f32>)>,
) -> Result<Vec<f32>> {
    match expert {
        None => Ok(w.get_f32(tensor)?.1),
        Some(e) => {
            let hit = cache.as_ref().is_some_and(|(n, _, _)| n == tensor);
            if !hit {
                let (shape, data) = w.get_f32(tensor)?;
                *cache = Some((tensor.to_string(), shape, data));
            }
            let (_, _, whole) = cache.as_ref().unwrap();
            weightsmithy_core::extract_expert_slice(whole, dims, inn, out, experts, e)
        }
    }
}

/// Fidelity measurement (agreement, base_ppl, patched_ppl, backend_id, arch).
/// Candle path: exact pre-Phase-4 behavior (TinyTransformer pair).
fn fidelity_candle(
    model: &Path,
    config: &Path,
    tokenizer: &Path,
    mode: &weightsmithy_core::ModeFile,
    prompts: &[String],
    calibration: &str,
    max_tokens: usize,
    seed: u64,
) -> Result<(f32, f32, f32, String, Option<String>)> {
    let (weights, tc, tok) = load_real_parts(&model.to_path_buf(), &config.to_path_buf(), &tokenizer.to_path_buf())?;
    weightsmithy_modes::verify_base(mode, &{
        let w = open_any(&model.to_path_buf())?;
        w.base_id()
    })?;
    let base_eng = weightsmithy_trace::TinyTransformer::from_llama_map(&weights, tc)?;
    let mut flat: HashMap<String, Vec<f32>> =
        weights.iter().map(|(k, (_, v))| (k.clone(), v.clone())).collect();
    let _ = weightsmithy_core::apply_stack(&mut flat, &[mode.clone()])?;
    let shapes: HashMap<String, Vec<usize>> =
        weights.iter().map(|(k, (s, _))| (k.clone(), s.clone())).collect();
    let patched_map: HashMap<String, (Vec<usize>, Vec<f32>)> = flat
        .into_iter()
        .map(|(k, v)| (k.clone(), (shapes.get(&k).cloned().unwrap_or_default(), v)))
        .collect();
    let patched_eng = weightsmithy_trace::TinyTransformer::from_llama_map(&patched_map, tc)?;
    let steering = weightsmithy_core::extract_steering(&[mode.clone()])?;
    if !steering.is_empty() {
        println!("applying {} steer intervention(s) at generation time", steering.len());
    }
    let enc = |s: &str| -> Result<Vec<u32>> {
        Ok(tok.encode(s, true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec())
    };
    let mut agreements = Vec::new();
    for p in prompts {
        let ids = enc(p)?;
        let a = base_eng.generate_ids(&ids, max_tokens, 0.0, 0, seed, None, &[])?;
        let b = patched_eng.generate_ids(&ids, max_tokens, 0.0, 0, seed, None, &steering)?;
        let ga = &a.tokens[ids.len().min(a.tokens.len())..];
        let gb = &b.tokens[ids.len().min(b.tokens.len())..];
        agreements.push(weightsmithy_modes::token_agreement(ga, gb));
    }
    let agreement = agreements.iter().sum::<f32>() / agreements.len().max(1) as f32;
    let cal_ids = enc(calibration)?;
    let (nll_b, _) = base_eng.nll(&cal_ids, &[])?;
    let (nll_p, _) = patched_eng.nll(&cal_ids, &steering)?;
    let base_ppl = ((nll_b / (cal_ids.len().saturating_sub(1).max(1)) as f64).exp()) as f32;
    let patched_ppl = ((nll_p / (cal_ids.len().saturating_sub(1).max(1)) as f64).exp()) as f32;
    Ok((agreement, base_ppl, patched_ppl, "candle-trace".to_string(), None))
}

/// Fidelity measurement via llama.cpp (GGUF bases, incl. MoE). One engine:
/// measure base, switch_modes to the patched set, measure again.
#[cfg(feature = "llama")]
fn fidelity_llama(
    model: &Path,
    mode: &weightsmithy_core::ModeFile,
    prompts: &[String],
    calibration: &str,
    max_tokens: usize,
    seed: u64,
    n_gpu_layers: u32,
) -> Result<(f32, f32, f32, String, Option<String>)> {
    use weightsmithy_engine::{InferenceEngine, TokenEngine};
    let arch = weightsmithy_llama::gguf_arch(model).ok();
    let mut eng = weightsmithy_llama::LlamaEngine::load_with_gpu(model, &[], seed, 2048, n_gpu_layers)?;
    let backend_id = eng.backend_id();
    let mut base_outs = Vec::new();
    for p in prompts {
        let ids = eng.tokenize(p)?;
        base_outs.push(eng.generate_suffix(&ids, max_tokens)?);
    }
    let cal_ids = eng.tokenize(calibration)?;
    let (nll_b, n_b) = eng.nll(&cal_ids)?;
    let _ = eng.switch_modes(&[mode.clone()])?;
    let mut agreements = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let ids = eng.tokenize(p)?;
        let patched = eng.generate_suffix(&ids, max_tokens)?;
        agreements.push(weightsmithy_modes::token_agreement(&base_outs[i], &patched));
    }
    let (nll_p, _) = eng.nll(&cal_ids)?;
    let agreement = agreements.iter().sum::<f32>() / agreements.len().max(1) as f32;
    let denom = n_b.max(1) as f64;
    let base_ppl = (nll_b / denom).exp() as f32;
    let patched_ppl = (nll_p / denom).exp() as f32;
    Ok((agreement, base_ppl, patched_ppl, backend_id, arch))
}

#[cfg(not(feature = "llama"))]
fn fidelity_llama(
    _model: &Path,
    _mode: &weightsmithy_core::ModeFile,
    _prompts: &[String],
    _calibration: &str,
    _max_tokens: usize,
    _seed: u64,
    _n_gpu_layers: u32,
) -> Result<(f32, f32, f32, String, Option<String>)> {
    anyhow::bail!("fidelity --backend llama requires building with --features llama (pulls the C++ toolchain)")
}

fn cmd_diff_recipe(
    base: PathBuf,
    tuned: PathBuf,
    name: String,
    max_rel_err: f32,
    max_rank: usize,
    max_bytes: u64,
    noise_mult: f32,
    tensors: Vec<String>,
    emit_script: Option<PathBuf>,
    base_repo: Option<String>,
    tuned_repo: Option<String>,
    progress: bool,
    dry_run: bool,
    out: PathBuf,
) -> Result<()> {
    // Architecture guard when both sides are GGUF (same check as
    // adapter import: fail fast with a wrong-base-model message).
    let bext = base.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let text_ext = tuned.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if bext == "gguf" && text_ext == "gguf" {
        let ba = weightsmithy_loader_gguf::read_general_arch(&base)?;
        let ta = weightsmithy_loader_gguf::read_general_arch(&tuned)?;
        if let (Some(x), Some(y)) = (&ba, &ta) {
            if x != y {
                anyhow::bail!("arch mismatch: base '{x}' vs tuned '{y}' (wrong pair?)");
            }
        }
    }
    let bw = open_any(&base)?;
    let tw = open_any(&tuned)?;
    let (mut slices, mut unmatched) = weightsmithy_modes::plan_diff_slices(
        &bw.list_tensors(),
        &tw.list_tensors(),
    )?;
    if !tensors.is_empty() {
        let keep = |s: &str| tensors.iter().any(|f| s.contains(f.as_str()));
        slices.retain(|s| keep(&s.patch_name) || keep(&s.group));
        unmatched.retain(|u| keep(u));
    }
    // Group by fetch tensors so stacked wholes are read once.
    slices.sort_by(|a, b| {
        (a.base_tensor.as_str(), a.tuned_tensor.as_str(), a.patch_name.as_str())
            .cmp(&(b.base_tensor.as_str(), b.tuned_tensor.as_str(), b.patch_name.as_str()))
    });
    if dry_run {
        let plan = serde_json::json!({
            "slices": slices.iter().map(|s| serde_json::json!({
                "patch_name": s.patch_name,
                "group": s.group,
                "base_tensor": s.base_tensor,
                "tuned_tensor": s.tuned_tensor,
                "out": s.out,
                "inn": s.inn,
                "experts": s.experts,
                "base_dtype": s.base_dtype,
                "tuned_dtype": s.tuned_dtype,
            })).collect::<Vec<_>>(),
            "unmatched": unmatched,
            "total_slices": slices.len(),
        });
        println!("{}", serde_json::to_string_pretty(&plan)?);
        return Ok(());
    }
    if progress {
        for u in &unmatched {
            eprintln!(
                "{}",
                serde_json::json!({"type": "unmatched", "tensor": u})
            );
        }
    }
    let mut ranks: Vec<usize> = [1usize, 2, 4, 8].into_iter().filter(|&r| r <= max_rank).collect();
    if max_rank > 0 && !ranks.contains(&max_rank) {
        ranks.push(max_rank);
    }
    let opts = weightsmithy_modes::DiffOptions {
        max_rel_err,
        ranks,
        max_bytes,
        noise_mult,
    };
    let mut patches = Vec::new();
    let mut reports = Vec::new();
    let mut refused = 0usize;
    let mut total_est: u64 = 0;
    let mut base_cache: Option<(String, Vec<usize>, Vec<f32>)> = None;
    let mut tuned_cache: Option<(String, Vec<usize>, Vec<f32>)> = None;
    for (i, s) in slices.iter().enumerate() {
        let bdata = fetch_diff_slice(bw.as_ref(), &s.base_tensor, s.base_expert, &s.base_dims, s.inn, s.out, s.experts, &mut base_cache)
            .with_context(|| format!("diff-recipe: fetching base '{}'", s.base_tensor))?;
        let tdata = fetch_diff_slice(tw.as_ref(), &s.tuned_tensor, s.tuned_expert, &s.tuned_dims, s.inn, s.out, s.experts, &mut tuned_cache)
            .with_context(|| format!("diff-recipe: fetching tuned '{}'", s.tuned_tensor))?;
        let remaining = max_bytes.saturating_sub(total_est);
        let (patch, rep) = weightsmithy_modes::diff_slice(
            &s.patch_name,
            &s.group,
            &bdata,
            &tdata,
            s.out,
            s.inn,
            &s.base_dtype,
            &s.tuned_dtype,
            &opts,
            remaining,
        )?;
        if let Some(p) = &patch {
            let vnumel = if s.experts > 1 { s.out * s.inn * s.experts } else { s.out * s.inn };
            p.validate(vnumel)?;
            total_est += rep.bytes_est;
            patches.push(p.clone());
        }
        if rep.kind == "refused" {
            refused += 1;
        }
        if progress {
            if rep.kind == "refused" {
                eprintln!(
                    "{}",
                    serde_json::json!({"type": "refused", "tensor": rep.tensor, "reason": rep.note})
                );
            }
            eprintln!(
                "{}",
                serde_json::json!({"type": "progress", "done": i + 1, "total": slices.len(), "label": s.patch_name})
            );
        }
        reports.push(rep);
    }
    reports.sort_by(|a, b| a.tensor.cmp(&b.tensor));
    patches.sort_by(|a, b| a.tensor.cmp(&b.tensor));
    let mut mode = weightsmithy_core::ModeFile::new(&name, &bw.base_id());
    mode.patches = patches;
    weightsmithy_modes::save(&mode, &out)?;
    let passed = refused == 0
        && unmatched.is_empty()
        && reports.iter().all(|r| r.passed);
    let report = weightsmithy_modes::DiffRecipeReport {
        mode: name.clone(),
        base_id: bw.base_id(),
        tuned_id: tw.base_id(),
        tensors: reports,
        unmatched: unmatched.clone(),
        passed,
        refused,
        total_bytes_est: total_est,
    };
    if let Some(script) = &emit_script {
        let gen_line = if bext == "gguf" {
            format!("weightsmithy generate-real --backend llama --model \"$BASE\" --modes \"$MODE\" --prompt \"Write a haiku about the sea:\" --max-tokens 40")
        } else {
            "weightsmithy generate-real --model \"$BASE\" --config <config.json> --tokenizer <tokenizer.json> --modes \"$MODE\" --prompt \"Write a haiku about the sea:\" --max-tokens 40".to_string()
        };
        // Optional Hub fetch lines (paths quoted for spaces).
        let mut fetch_lines = String::new();
        for (repo, src) in [&base_repo, &tuned_repo].into_iter().zip([&base, &tuned]) {
            if let Some(repo) = repo {
                let fname = src.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let dir = src.parent().filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.display().to_string()).unwrap_or_else(|| ".".to_string());
                fetch_lines.push_str(&format!(
                    "huggingface-cli download \"{repo}\" \"{fname}\" --local-dir \"{dir}\"\n"
                ));
            }
        }
        let text = format!(
            "#!/bin/sh\n# Generated by `weightsmithy diff-recipe` — reproduce the finetune from the original.\n# Mode: {name}\n# Base:  {} ({})\n# Tuned: {} ({})\n# Recipe report: passed={passed} refused={refused} unmatched={} est_bytes={total_est}\nset -e\nBASE={}\nTUNED={}\nMODE={}\n{fetch_lines}weightsmithy verify \"$BASE\" \"$MODE\"\n{gen_line}\n",
            base.display(), report.base_id,
            tuned.display(), report.tuned_id,
            unmatched.len(),
            base.display(), tuned.display(), out.display(),
        );
        std::fs::write(script, text).with_context(|| format!("writing {}", script.display()))?;
    }
    if progress {
        eprintln!(
            "{}",
            serde_json::json!({
                "type": "done",
                "passed": passed,
                "refused": refused,
                "unmatched": unmatched.len(),
                "patches": mode.patches.len(),
                "bytes_est": total_est,
            })
        );
    }
    eprintln!(
        "diff-recipe: {} slices, {} patches, {} refused, {} unmatched, est {} bytes (passed={passed})",
        report.tensors.len(),
        mode.patches.len(),
        refused,
        unmatched.len(),
        total_est
    );
    println!("{}", serde_json::to_string_pretty(&report)?);
    if refused > 0 || !unmatched.is_empty() {
        anyhow::bail!(
            "diff-recipe incomplete: {refused} refused, {} unmatched (mode written to {} for inspection; report above)",
            unmatched.len(),
            out.display()
        );
    }
    Ok(())
}

fn load_base_map(w: &dyn BaseWeights) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
    let mut mem = HashMap::new();
    for t in w.list_tensors() {
        let (shape, data) = w.get_f32(&t.name)?;
        mem.insert(t.name, (shape, data));
    }
    Ok(mem)
}

/// Load a real Llama-family model + tokenizer from files.
/// Config's max_seq is capped for CPU memory (KV cache preallocates).
fn load_real(
    model: &PathBuf,
    config: &PathBuf,
    tokenizer: &PathBuf,
) -> Result<(weightsmithy_trace::TinyTransformer, tokenizers::Tokenizer)> {
    let (weights, tc, tok) = load_real_parts(model, config, tokenizer)?;
    let m = weightsmithy_trace::TinyTransformer::from_llama_map(&weights, tc)?;
    Ok((m, tok))
}

fn load_real_parts(
    model: &PathBuf,
    config: &PathBuf,
    tokenizer: &PathBuf,
) -> Result<(
    HashMap<String, (Vec<usize>, Vec<f32>)>,
    weightsmithy_trace::TraceConfig,
    tokenizers::Tokenizer,
)> {
    use weightsmithy_trace::LlamaHfConfig;
    let cfg_text =
        std::fs::read_to_string(config).with_context(|| format!("reading {}", config.display()))?;
    let hf = LlamaHfConfig::from_json(&cfg_text)?;
    // Cap context for CPU memory (KV cache preallocates per layer).
    let tc = hf.to_trace_config(2048);
    let w = open_any(model)?;
    let base = load_base_map(w.as_ref())?;
    let tok = tokenizers::Tokenizer::from_file(tokenizer)
        .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tokenizer.display()))?;
    Ok((base, tc, tok))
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
    // The clap derive builder chain for the full Cmd enum overflows the
    // default main-thread stack in debug builds (reproduced at `--help`
    // after adding DiffRecipe). Run the real main on a large-stack thread.
    let child = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(real_main)
        .map_err(|e| anyhow::anyhow!("spawning worker thread: {e}"))?;
    match child.join() {
        Ok(r) => r,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

fn real_main() -> Result<()> {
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
        Cmd::BakeMode { model, direction, tensor, alpha, threshold, from_direction, as_lora, as_steer, stream, name, out } => {
            let w = open_any(&model)?;
            let text = std::fs::read_to_string(&direction)
                .with_context(|| format!("reading {}", direction.display()))?;
            let dir: weightsmithy_analyze::repe::Direction =
                serde_json::from_str(&text).context("parsing direction JSON")?;
            let nflags = [from_direction, as_lora, as_steer].iter().filter(|&&b| b).count();
            if nflags > 1 {
                anyhow::bail!("--from-direction, --as-lora and --as-steer are exclusive (pick one encoding)");
            }
            let mut mode = weightsmithy_core::ModeFile::new(&name, &w.base_id());
            if as_steer {
                let stream: weightsmithy_core::Stream = stream.parse().with_context(|| {
                    format!("--stream must be resid_pre, resid_mid, or resid_post (got '{stream}')")
                })?;
                let layer = weightsmithy_core::steer_layer_hint(&tensor).with_context(|| {
                    format!("--tensor '{tensor}' does not name a layer (expected model.layers.{{i}}.* or blk.{{i}}.*)")
                })?;
                let target = format!("blocks.{layer}.{stream}");
                let prov = weightsmithy_core::DirectionProvenance {
                    concept: format!("{} (steer)", dir.concept),
                    method: dir.method.clone(),
                    mean_cosine: dir.mean_cosine,
                    activation_key: dir.activation_key.clone(),
                    seed: dir.seed,
                };
                let patch = weightsmithy_core::TensorPatch::steer(
                    &target,
                    dir.vector.clone(),
                    alpha,
                    Some(prov),
                );
                patch.validate(0)?;
                let dim = dir.vector.len();
                mode.patches.push(patch);
                weightsmithy_modes::save(&mode, &out)?;
                let bytes = std::fs::metadata(&out)?.len();
                println!(
                    "baked mode '{name}' as steer-add on {target} (alpha={alpha}, dim={dim}) -> {} ({bytes} bytes)",
                    out.display()
                );
                return Ok(());
            }
            let (shape, base) = w.get_f32(&tensor)
                .with_context(|| format!("tensor '{tensor}' not in base"))?;
            // Direction dim must match the output rows for weight-baking encodings.
            if dir.vector.len() != shape.first().copied().unwrap_or(0) {
                anyhow::bail!(
                    "direction dim {} != out rows {} for tensor '{tensor}' (shape {shape:?}); direction patches target residual-writing matrices",
                    dir.vector.len(),
                    shape.first().copied().unwrap_or(0)
                );
            }
            if from_direction {
                let prov = weightsmithy_core::DirectionProvenance {
                    concept: dir.concept.clone(),
                    method: dir.method.clone(),
                    mean_cosine: dir.mean_cosine,
                    activation_key: dir.activation_key.clone(),
                    seed: dir.seed,
                };
                mode.patches.push(weightsmithy_core::TensorPatch::direction(
                    &tensor,
                    dir.vector.clone(),
                    alpha,
                    Some(prov),
                ));
                weightsmithy_modes::save(&mode, &out)?;
                let bytes = std::fs::metadata(&out)?.len();
                println!(
                    "baked mode '{name}' as direction (alpha={alpha}, dim={}) -> {} ({bytes} bytes)",
                    dir.vector.len(),
                    out.display()
                );
            } else if as_lora {
                let (a_row, b_col) =
                    weightsmithy_core::lora_from_projection(&base, &dir.vector, 1.0);
                let prov = weightsmithy_core::DirectionProvenance {
                    concept: format!("{} (rank-1 lora)", dir.concept),
                    method: dir.method.clone(),
                    mean_cosine: dir.mean_cosine,
                    activation_key: dir.activation_key.clone(),
                    seed: dir.seed,
                };
                let mut patch = weightsmithy_core::TensorPatch::lora(
                    &tensor, 1, alpha, a_row, b_col,
                );
                patch.provenance = Some(prov);
                mode.patches.push(patch);
                weightsmithy_modes::save(&mode, &out)?;
                let bytes = std::fs::metadata(&out)?.len();
                println!(
                    "baked mode '{name}' as rank-1 lora (alpha={alpha}) -> {} ({bytes} bytes)",
                    out.display()
                );
            } else {
                let patch = weightsmithy_core::bake_projection_patch(
                    &tensor, &shape, &base, &dir.vector, alpha, threshold,
                )?;
                let touched = patch.indices.len();
                mode.patches.push(patch);
                weightsmithy_modes::save(&mode, &out)?;
                println!(
                    "baked mode '{name}' from {} (alpha={alpha} threshold={threshold}) -> {} ({touched} sparse entries)",
                    direction.display(),
                    out.display()
                );
            }
            Ok(())
        }
        Cmd::Verify { model, mode, max_touched_fraction, max_abs_delta, max_norm_drift, max_bytes, require_fidelity } => {
            let w = open_any(&model)?;
            let base = load_base_map(w.as_ref())?;
            let budgets = weightsmithy_modes::VerifyBudgets {
                max_touched_fraction,
                max_abs_delta,
                max_norm_drift,
                max_bytes: Some(max_bytes),
            };
            let rep = weightsmithy_modes::verify_file(&mode, &w.base_id(), &base, &budgets)?;
            if require_fidelity {
                let m = weightsmithy_modes::load(&mode)?;
                match &m.fidelity {
                    None => anyhow::bail!(
                        "verify FAILED for mode '{}': --require-fidelity set but the mode file carries no fidelity report (see `fidelity --attach`)",
                        m.name
                    ),
                    Some(rep) if !rep.passed => anyhow::bail!(
                        "verify FAILED for mode '{}': its attached fidelity report did not pass (agreement {:.3}, ppl delta {:+.3})",
                        m.name, rep.agreement, rep.ppl_delta_frac
                    ),
                    Some(_) => {}
                }
            }
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.passed {
                anyhow::bail!("verify FAILED for mode '{}'", rep.mode);
            }
            println!("verify PASSED for mode '{}'", rep.mode);
            Ok(())
        }
        Cmd::ImportLora { adapter, adapter_config, base, alpha, name, out } => {
            let aext = adapter
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_lowercase();
            let aw = open_any(&adapter)?;
            let amap: HashMap<String, (Vec<usize>, Vec<f32>)> = {
                let mut m = HashMap::new();
                for t in aw.list_tensors() {
                    let (shape, data) = aw.get_f32(&t.name)?;
                    m.insert(t.name, (shape, data));
                }
                m
            };
            // Base tensor names upfront: both branches may need to remap the
            // adapter's naming to the base's (HF <-> GGUF, incl. MoE experts).
            let bw_probe = open_any(&base)?;
            let bnames: std::collections::HashSet<String> =
                bw_probe.list_tensors().into_iter().map(|t| t.name).collect();
            // GGUF adapters carry file alpha + arch in-band; PEFT needs
            // --alpha/--adapter-config. An explicit --alpha always wins.
            let mut patches = if aext == "gguf" {
                if adapter_config.is_some() {
                    anyhow::bail!("--adapter-config is PEFT-only; GGUF adapters carry adapter.lora.alpha in-file (override with --alpha)");
                }
                let meta = weightsmithy_loader_gguf::read_adapter_meta(&adapter)?;
                let file_alpha = match (alpha, meta.lora_alpha) {
                    (Some(a), _) => {
                        if !a.is_finite() {
                            anyhow::bail!("--alpha must be finite, got {a}");
                        }
                        a
                    }
                    (None, Some(f)) => f,
                    (None, None) => 0.0, // absent: import maps it to per-tensor rank
                };
                let mut patches = weightsmithy_modes::import_gguf_lora(&amap, file_alpha)?;
                // Remap GGUF names to the base's naming (HF for safetensors;
                // stacked names pass through for GGUF; per-expert .E names
                // address a stacked GGUF base tensor directly, E-bound checked).
                for p in &mut patches {
                    if bnames.contains(&p.tensor) {
                        continue;
                    }
                    if let Some(hf) = weightsmithy_modes::gguf_to_hf_adapter_name(&p.tensor) {
                        if bnames.contains(&hf) {
                            p.tensor = hf;
                            continue;
                        }
                    }
                    let (lookup, has_expert) = weightsmithy_core::split_expert_suffix(&p.tensor);
                    if has_expert.is_some() && bnames.contains(&lookup) {
                        continue;
                    }
                    anyhow::bail!(
                        "adapter tensor '{}' matches nothing in base {} (tried GGUF + HF names)",
                        p.tensor,
                        base.display()
                    );
                }
                // Architecture guard when both sides are GGUF (same check
                // llama.cpp enforces at load, but fail here with a clear path).
                if let Some(aarch) = meta.architecture {
                    let bext = base
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_lowercase();
                    if bext == "gguf" {
                        if let Some(barch) = weightsmithy_loader_gguf::read_general_arch(&base)? {
                            if aarch != barch {
                                anyhow::bail!(
                                    "adapter arch '{aarch}' != base arch '{barch}' (wrong base model?)"
                                );
                            }
                        }
                    }
                }
                patches
            } else {
                let alpha = match (alpha, adapter_config) {
                    (Some(a), _) => a,
                    (None, Some(cfg)) => {
                        let text = std::fs::read_to_string(&cfg)
                            .with_context(|| format!("reading {}", cfg.display()))?;
                        let v: serde_json::Value =
                            serde_json::from_str(&text).context("parsing adapter_config.json")?;
                        v.get("lora_alpha")
                            .and_then(|a| a.as_f64())
                            .with_context(|| format!("adapter_config {} has no numeric lora_alpha (pass --alpha)", cfg.display()))? as f32
                    }
                    (None, None) => anyhow::bail!("need --alpha or --adapter-config with lora_alpha"),
                };
                let mut patches = weightsmithy_modes::import_lora(&amap, alpha)?;
                // Remap HF names to the base's naming (GGUF stacked/.E for
                // GGUF bases, incl. MoE per-expert tensors).
                for p in &mut patches {
                    if bnames.contains(&p.tensor) {
                        continue;
                    }
                    let gguf = weightsmithy_modes::gguf_adapter_name(&p.tensor);
                    if bnames.contains(&gguf) {
                        p.tensor = gguf;
                        continue;
                    }
                    // Per-expert HF tensors become stacked `.E` names for a
                    // GGUF base (the base carries the stack, never slices).
                    let (lookup, has_expert) = weightsmithy_core::split_expert_suffix(&gguf);
                    if has_expert.is_some() && bnames.contains(&lookup) {
                        p.tensor = gguf;
                        continue;
                    }
                    anyhow::bail!(
                        "adapter tensor '{}' matches nothing in base {} (tried HF + GGUF names)",
                        p.tensor,
                        base.display()
                    );
                }
                patches
            };
            let bw = open_any(&base)?;
            let bmap = load_base_map(bw.as_ref())?;
            // Validate every patch against the base it will apply to.
            // Router edits are refused (policy): routing is a different
            // intervention class from editing experts. Per-expert patches
            // look up their stacked base tensor, with the expert index bound
            // checked against its fold count.
            for p in &patches {
                if weightsmithy_modes::is_router_tensor(&p.tensor) {
                    anyhow::bail!(
                        "adapter targets router tensor '{}': routing is a different intervention class from editing experts (refused)",
                        p.tensor
                    );
                }
                let (lookup, expert) = weightsmithy_core::split_expert_suffix(&p.tensor);
                let (_, bdata) = bmap.get(&lookup).with_context(|| {
                    format!("adapter targets '{}', not in base {}", p.tensor, base.display())
                })?;
                p.validate(bdata.len())?;
                if let Some(e) = expert {
                    let l = p.lora.as_ref().with_context(|| {
                        format!("adapter targets '{}': missing LoRA payload", p.tensor)
                    })?;
                    let folds = weightsmithy_core::lora_folds(bdata.len(), l).with_context(|| {
                        format!("adapter targets '{}': ragged LoRA payload", p.tensor)
                    })?;
                    anyhow::ensure!(
                        e < folds,
                        "adapter targets '{}': expert index {e} out of range ({folds} experts)",
                        p.tensor
                    );
                }
            }
            let mut mode = weightsmithy_core::ModeFile::new(&name, &bw.base_id());
            mode.patches = std::mem::take(&mut patches);
            weightsmithy_modes::save(&mode, &out)?;
            let bytes = std::fs::metadata(&out)?.len();
            println!(
                "imported {} LoRA tensors as mode '{name}' -> {} ({bytes} bytes, base {})",
                mode.patches.len(),
                out.display(),
                bw.base_id()
            );
            Ok(())
        }
        Cmd::DiffRecipe { base, tuned, name, max_rel_err, max_rank, max_bytes, noise_mult, tensors, emit_script, base_repo, tuned_repo, progress, dry_run, out } => {
            cmd_diff_recipe(base, tuned, name, max_rel_err, max_rank, max_bytes, noise_mult, tensors, emit_script, base_repo, tuned_repo, progress, dry_run, out)
        }
        Cmd::ExportLora { base, modes, out } => {
            #[cfg(feature = "llama")]
            {
                let mut loaded = Vec::new();
                for p in &modes {
                    loaded.push(weightsmithy_modes::load(p)?);
                }
                if loaded.iter().flat_map(|m| &m.patches).any(|p| {
                    p.kind != weightsmithy_core::PatchKind::Lora
                }) {
                    anyhow::bail!(
                        "export-lora only supports LoRA patches; split non-LoRA modes out first"
                    );
                }
                let (loras, conflicts) = weightsmithy_llama::collect_lora(&loaded);
                if loras.is_empty() {
                    anyhow::bail!("no LoRA patches in {}", modes.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(","));
                }
                let arch = weightsmithy_llama::gguf_arch(&base)?;
                let targets: Vec<&str> = loras.iter().map(|p| p.tensor.as_str()).collect();
                let exps = weightsmithy_llama::stacked_exps_dims(&base, &targets)?;
                let rep = weightsmithy_llama::write_lora_adapter(&loras, &arch, &exps, &out)?;
                for c in conflicts {
                    eprintln!("conflict: {c}");
                }
                let bytes = std::fs::metadata(&out)?.len();
                println!(
                    "exported {} LoRA tensors (arch {arch}) -> {} ({bytes} bytes)",
                    rep.len(),
                    out.display()
                );
                Ok(())
            }
            #[cfg(not(feature = "llama"))]
            {
                let _ = (&base, &modes, &out);
                anyhow::bail!("export-lora requires building with --features llama (shares the adapter writer with the llama backend)");
            }
        }
        Cmd::LlamaSwitch { model, modes_a, modes_b, prompt, max_tokens, temperature, seed, n_gpu_layers } => {
            #[cfg(feature = "llama")]
            {
                use weightsmithy_engine::InferenceEngine;
                use weightsmithy_llama::LlamaEngine;
                let load_set = |ps: &[PathBuf]| -> Result<Vec<weightsmithy_core::ModeFile>> {
                    let mut out = Vec::new();
                    for p in ps {
                        out.push(weightsmithy_modes::load(p)?);
                    }
                    Ok(out)
                };
                let a = load_set(&modes_a)?;
                let b = load_set(&modes_b)?;
                let mut eng = LlamaEngine::load_with_gpu(&model, &a, seed, 2048, n_gpu_layers)?;
                let t0 = std::time::Instant::now();
                let out_a = eng.generate(&prompt, max_tokens, temperature)?;
                let gen_a_ms = t0.elapsed().as_millis();
                let t1 = std::time::Instant::now();
                let conflicts = eng.switch_modes(&b)?;
                let switch_ms = t1.elapsed().as_millis();
                let t2 = std::time::Instant::now();
                let out_b = eng.generate(&prompt, max_tokens, temperature)?;
                let gen_b_ms = t2.elapsed().as_millis();
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                    "prompt": prompt,
                    "gen_a_ms": gen_a_ms,
                    "switch_ms": switch_ms,
                    "gen_b_ms": gen_b_ms,
                    "before": out_a,
                    "conflicts": conflicts,
                    "after": out_b,
                }))?);
                Ok(())
            }
            #[cfg(not(feature = "llama"))]
            {
                let _ = (&model, &modes_a, &modes_b, &prompt, &max_tokens, &temperature, &seed, &n_gpu_layers);
                anyhow::bail!("llama-switch requires building with --features llama (pulls the C++ toolchain)");
            }
        }
        Cmd::Fidelity { model, backend, config, tokenizer, mode, prompts, calibration, max_tokens, seed, max_ppl_delta_frac, min_agreement, attach, n_gpu_layers } => {
            anyhow::ensure!(!prompts.is_empty(), "need at least one --prompts entry");
            let m = weightsmithy_modes::load(&mode)?;
            let ext = model.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            let backend = match backend.as_deref() {
                Some(b) => b.to_string(),
                None if ext == "gguf" => "llama".to_string(),
                None => "candle".to_string(),
            };
            let (agreement, base_ppl, patched_ppl, backend_id, arch) = match backend.as_str() {
                "candle" => {
                    let config = config.context("--config is required for the candle backend")?;
                    let tokenizer = tokenizer.context("--tokenizer is required for the candle backend")?;
                    fidelity_candle(&model, &config, &tokenizer, &m, &prompts, &calibration, max_tokens, seed)?
                }
                "llama" => fidelity_llama(&model, &m, &prompts, &calibration, max_tokens, seed, n_gpu_layers)?,
                other => anyhow::bail!("unknown backend '{other}' (expected 'candle' or 'llama')"),
            };
            let ppl_delta_frac = (patched_ppl - base_ppl) / base_ppl.max(1e-9);
            let passed = agreement >= min_agreement && ppl_delta_frac <= max_ppl_delta_frac;
            let (backend_name, backend_version) = match backend_id.split_once(' ') {
                Some((a, b)) => (a.to_string(), Some(b.to_string())),
                None => (backend_id.clone(), None),
            };
            let report = weightsmithy_core::FidelityReport {
                prompts: prompts.len(),
                agreement,
                base_ppl,
                patched_ppl,
                ppl_delta_frac,
                seed,
                passed,
                backend: backend_name,
                backend_version,
                gguf_architecture: arch.clone(),
                prompt_texts: prompts.clone(),
                calibration_sha256: Some(weightsmithy_core::sha256_hex(calibration.as_bytes())),
            };
            if attach {
                let mut m2 = weightsmithy_modes::load(&mode)?;
                m2.fidelity = Some(report.clone());
                weightsmithy_modes::save(&m2, &mode)?;
                println!("attached fidelity report to {}", mode.display());
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !passed {
                anyhow::bail!("fidelity FAILED for mode '{}'", m.name);
            }
            println!("fidelity PASSED for mode '{}'", m.name);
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
            let tr = m.forward(&prompt, None, None, &[])?;
            println!("{}", serde_json::to_string_pretty(&tr)?);
            println!("top next byte: {}", m.top_byte(&prompt)?);
            Ok(())
        }
        Cmd::TraceCaptures { concept, plus, minus, stream, layer, seed, out, model, config, tokenizer } => {
            use weightsmithy_trace::{TinyTransformer, TraceConfig, build_capture, build_sweep, build_sweep_ids, build_capture_ids};
            anyhow::ensure!(plus.len() == minus.len() && !plus.is_empty(), "need N>0 matched plus/minus pairs");
            if let (Some(m), Some(c), Some(t)) = (model, config, tokenizer) {
                let (rm, tok) = load_real(&m, &c, &t)?;
                let enc = |s: &String| -> Result<Vec<u32>> {
                    Ok(tok.encode(s.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec())
                };
                let mut id_pairs = Vec::new();
                for (p, q) in plus.iter().zip(minus.iter()) {
                    id_pairs.push((enc(p)?, enc(q)?));
                }
                if layer == "all" {
                    let caps = build_sweep_ids(&concept, &stream, seed, &rm, &id_pairs)?;
                    let mut keys: Vec<_> = caps.keys().collect();
                    keys.sort();
                    for l in keys {
                        let p = suffixed(&out, &format!("layer{l}"));
                        std::fs::write(&p, serde_json::to_string_pretty(&caps[l])?)?;
                        println!("wrote {}", p.display());
                    }
                } else {
                    let l: usize = layer.parse().context("layer must be an index or 'all'")?;
                    let cap = build_capture_ids(&concept, l, &stream, seed, &rm, &id_pairs)?;
                    std::fs::write(&out, serde_json::to_string_pretty(&cap)?)?;
                    println!("wrote {}", out.display());
                }
                return Ok(());
            }
            let pairs: Vec<(String, String)> =
                plus.into_iter().zip(minus.into_iter()).collect();
            let m = TinyTransformer::new(TraceConfig { seed, ..Default::default() })?;
            if layer == "all" {
                let caps = build_sweep(&concept, &stream, seed, &m, &pairs)?;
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
        Cmd::GenerateTrace { prompt, max_tokens, temperature, top_k, seed } => {
            use weightsmithy_trace::{TinyTransformer, TraceConfig};
            let m = TinyTransformer::new(TraceConfig { seed, ..Default::default() })?;
            let out = m.generate(&prompt, max_tokens, temperature, top_k, seed, None, &[])?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Cmd::GenerateReal { model, config, tokenizer, prompt, modes, backend, max_tokens, temperature, top_k, seed, n_gpu_layers } => {
            if backend == "llama" {
                #[cfg(feature = "llama")]
                {
                    let mut loaded = Vec::new();
                    for p in &modes {
                        loaded.push(weightsmithy_modes::load(p)?);
                    }
                    let mut eng = weightsmithy_llama::LlamaEngine::load_with_gpu(&model, &loaded, seed, 2048, n_gpu_layers)?;
                    let out = eng.generate(&prompt, max_tokens, temperature)?;
                    println!("{}", serde_json::to_string_pretty(&out)?);
                    return Ok(());
                }
                #[cfg(not(feature = "llama"))]
                {
                    let _ = (&model, &modes, &seed, &n_gpu_layers);
                    anyhow::bail!("backend 'llama' requires building with --features llama (pulls the C++ toolchain)");
                }
            }
            anyhow::ensure!(backend == "candle", "unknown backend '{backend}' (expected 'candle' or 'llama')");
            let config = config.context("--config is required for the candle backend")?;
            let tokenizer = tokenizer.context("--tokenizer is required for the candle backend")?;
            let (weights, tc, tok) = load_real_parts(&model, &config, &tokenizer)?;
            let w = open_any(&model)?;
            let mut flat: HashMap<String, Vec<f32>> =
                weights.iter().map(|(k, (_, v))| (k.clone(), v.clone())).collect();
            let mut loaded = Vec::new();
            for p in &modes {
                let m = weightsmithy_modes::load(p)?;
                weightsmithy_modes::verify_base(&m, &w.base_id())?;
                loaded.push(m);
            }
            let conflicts = weightsmithy_core::apply_stack(&mut flat, &loaded)?;
            let shapes: HashMap<String, Vec<usize>> =
                weights.iter().map(|(k, (s, _))| (k.clone(), s.clone())).collect();
            let patched: HashMap<String, (Vec<usize>, Vec<f32>)> = flat
                .into_iter()
                .map(|(k, v)| {
                    let s = shapes.get(&k).cloned().unwrap_or_default();
                    (k, (s, v))
                })
                .collect();
            let m = weightsmithy_trace::TinyTransformer::from_llama_map(&patched, tc)?;
            let steering = weightsmithy_core::extract_steering(&loaded)?;
            if !steering.is_empty() {
                println!("applying {} steer intervention(s) at generation time", steering.len());
            }
            let enc = tok.encode(prompt.as_str(), true).map_err(|e| anyhow::anyhow!("{e}"))?;
            let ids: Vec<u32> = enc.get_ids().to_vec();
            let out = m.generate_ids(&ids, max_tokens, temperature, top_k, seed, None, &steering)?;
            let text = tok.decode(&out.tokens[ids.len()..], true).map_err(|e| anyhow::anyhow!("{e}"))?;
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "prompt": prompt,
                "text": text,
                "tokens": out.tokens,
                "steps": out.steps,
                "modes": loaded.iter().map(|x| &x.name).collect::<Vec<_>>(),
                "conflicts": conflicts,
            }))?);
            Ok(())
        }
        Cmd::Perplexity { model, config, tokenizer, text, max_tokens } => {
            let (m, tok) = load_real(&model, &config, &tokenizer)?;
            let enc = tok.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut ids: Vec<u32> = enc.get_ids().to_vec();
            ids.truncate(max_tokens.max(2));
            let (nll, n) = m.nll(&ids, &[])?;
            let ppl = (nll / n as f64).exp();
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "tokens": n + 1, "predicted": n, "nll": nll, "perplexity": ppl,
            }))?);
            Ok(())
        }
    }
}

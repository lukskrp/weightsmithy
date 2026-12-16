//! GGUF loader — milestone 1.4.
//! Read-only. Parses GGUF v1/v2/v3 via candle's `gguf_file`, dequantizes
//! every dtype (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, all K-quants)
//! to f32 on read so analysis sees the same uniform view as safetensors.
//!
//! Notes:
//! - Shapes are candle-order (GGUF dims reversed on parse). Consistent
//!   within this loader; baking assumes `[out, in]` in that order.
//! - `base_id` is a streaming `sha256:` of the file bytes (no full load).

use anyhow::{Context, Result};
use candle_core::quantized::gguf_file::Content;
use candle_core::{DType, Device};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use weightsmithy_core::{BaseWeights, TensorMeta};

pub struct GgufWeights {
    source: String,
    base_id: String,
    tensors: Vec<TensorMeta>,
    path: PathBuf,
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("reading {}", path.display()))?;
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

fn read_content(path: &Path) -> Result<Content> {
    let file = File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut reader = BufReader::new(file);
    Content::read(&mut reader).with_context(|| format!("parsing GGUF {}", path.display()))
}

/// LoRA adapter file metadata (`general.type = "adapter"` files as written by
/// the export side and by standard PEFT-to-GGUF converters).
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterMeta {
    /// `general.architecture` (must match the base model).
    pub architecture: Option<String>,
    /// File-level `adapter.lora.alpha` (`None` = absent; llama.cpp then
    /// applies no file scaling, i.e. per-tensor `alpha = rank` on import).
    pub lora_alpha: Option<f32>,
}

/// Read `general.architecture` from any GGUF file (`None` = absent).
pub fn read_general_arch(path: &Path) -> Result<Option<String>> {
    use candle_core::quantized::gguf_file::Value;
    let content = read_content(path)?;
    Ok(match content.metadata.get("general.architecture") {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    })
}

/// Read adapter metadata from a GGUF file without loading tensors.
pub fn read_adapter_meta(path: &Path) -> Result<AdapterMeta> {
    use candle_core::quantized::gguf_file::Value;
    let content = read_content(path)?;
    let str_val = |key: &str| match content.metadata.get(key) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    };
    let general_type = str_val("general.type");
    if general_type.as_deref() != Some("adapter") {
        anyhow::bail!(
            "{} is not a GGUF adapter (general.type = {general_type:?}, expected \"adapter\")",
            path.display()
        );
    }
    let lora_alpha = match content.metadata.get("adapter.lora.alpha") {
        None => None,
        Some(Value::F32(v)) => Some(*v),
        Some(other) => anyhow::bail!(
            "{}: adapter.lora.alpha has unexpected type {other:?} (expected F32)",
            path.display()
        ),
    };
    Ok(AdapterMeta { architecture: str_val("general.architecture"), lora_alpha })
}

impl GgufWeights {
    pub fn open(path: &Path) -> Result<Self> {
        let base_id = format!("sha256:{}", sha256_file(path)?);
        let content = read_content(path)?;
        let mut tensors = Vec::new();
        for (name, info) in &content.tensor_infos {
            let shape: Vec<usize> = info.shape.dims().to_vec();
            let numel: usize = shape.iter().product::<usize>().max(1);
            tensors.push(TensorMeta {
                name: name.clone(),
                shape,
                dtype: format!("{:?}", info.ggml_dtype),
                numel,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        if tensors.is_empty() {
            anyhow::bail!("GGUF {} contains no tensors", path.display());
        }
        Ok(Self {
            source: PathBuf::from(path).display().to_string(),
            base_id,
            tensors,
            path: PathBuf::from(path),
        })
    }
}

impl BaseWeights for GgufWeights {
    fn base_id(&self) -> String {
        self.base_id.clone()
    }
    fn source(&self) -> String {
        self.source.clone()
    }
    fn list_tensors(&self) -> Vec<TensorMeta> {
        self.tensors.clone()
    }
    fn get_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let file =
            File::open(&self.path).with_context(|| format!("reading {}", self.path.display()))?;
        let mut reader = BufReader::new(file);
        let content =
            Content::read(&mut reader).with_context(|| format!("parsing GGUF {}", self.path.display()))?;
        let qt = content
            .tensor(&mut reader, name, &Device::Cpu)
            .with_context(|| format!("tensor '{name}' not found"))?;
        let shape: Vec<usize> = qt.shape().dims().to_vec();
        let t = qt
            .dequantize(&Device::Cpu)
            .context("dequantizing tensor")?
            .to_dtype(DType::F32)
            .context("casting to f32")?;
        let flat = t.flatten_all().context("flattening tensor")?;
        let vec = flat.to_vec1::<f32>().context("reading f32 data")?;
        Ok((shape, vec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::Tensor;

    fn write_test_gguf(path: &Path) {
        use candle_core::quantized::gguf_file::{self, Value};
        let dev = Device::Cpu;
        // F32 tensor with exact values (matches the safetensors tiny fixture).
        let w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &dev).unwrap();
        let qw = QTensor::quantize(&w, GgmlDType::F32).unwrap();
        // Q8_0 block tensor: 32 elems (one block), lossy but tight.
        let qvals: Vec<f32> = (0..32).map(|i| i as f32 - 16.0).collect();
        let q = Tensor::from_vec(qvals, 32, &dev).unwrap();
        let qq = QTensor::quantize(&q, GgmlDType::Q8_0).unwrap();
        // Q4_K super-block tensor: 256 elems (one K block).
        let kvals: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 64.0).collect();
        let k = Tensor::from_vec(kvals, 256, &dev).unwrap();
        let qk = QTensor::quantize(&k, GgmlDType::Q4K).unwrap();
        let mut f = File::create(path).unwrap();
        let arch = Value::String("weightsmithy-tiny".to_string());
        gguf_file::write(
            &mut f,
            &[("general.architecture", &arch)],
            &[
                ("layer0.weight", &qw),
                ("layer.q8", &qq),
                ("layer.q4k", &qk),
            ],
        )
        .unwrap();
    }

    #[test]
    fn open_lists_tensors() {
        let dir = std::env::temp_dir().join("weightsmithy-gguf-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        write_test_gguf(&p);
        let w = GgufWeights::open(&p).unwrap();
        assert!(w.base_id().starts_with("sha256:"));
        let names: Vec<_> = w.list_tensors().iter().map(|t| t.name.clone()).collect();
        assert_eq!(names, vec!["layer.q4k", "layer.q8", "layer0.weight"]);
        let dtypes: Vec<_> = w.list_tensors().iter().map(|t| t.dtype.clone()).collect();
        assert!(dtypes.contains(&"F32".to_string()), "got {dtypes:?}");
        assert!(dtypes.contains(&"Q8_0".to_string()), "got {dtypes:?}");
        assert!(dtypes.contains(&"Q4K".to_string()), "got {dtypes:?}");
    }

    #[test]
    fn f32_exact_and_q8_close() {
        let dir = std::env::temp_dir().join("weightsmithy-gguf-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        write_test_gguf(&p);
        let w = GgufWeights::open(&p).unwrap();
        let (shape, data) = w.get_f32("layer0.weight").unwrap();
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
        let (shape8, data8) = w.get_f32("layer.q8").unwrap();
        assert_eq!(shape8, vec![32]);
        for (i, v) in data8.iter().enumerate() {
            let expected = i as f32 - 16.0;
            assert!((v - expected).abs() < 0.2, "idx {i}: got {v}, want {expected}");
        }
    }

    #[test]
    fn q4k_dequants_to_finite() {
        let dir = std::env::temp_dir().join("weightsmithy-gguf-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        write_test_gguf(&p);
        let w = GgufWeights::open(&p).unwrap();
        let (shape, data) = w.get_f32("layer.q4k").unwrap();
        assert_eq!(shape, vec![256]);
        assert!(data.iter().all(|v| v.is_finite()));
        // Q4_K is lossy (~4-bit); check correlation rather than exactness.
        let corr: f64 = data
            .iter()
            .enumerate()
            .map(|(i, v)| *v as f64 * ((i as f64 - 128.0) / 64.0))
            .sum::<f64>()
            / 256.0;
        assert!(corr > 0.5, "Q4K dequant lost the signal: corr={corr}");
    }

    #[test]
    fn missing_tensor_errors() {
        let dir = std::env::temp_dir().join("weightsmithy-gguf-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.gguf");
        write_test_gguf(&p);
        let w = GgufWeights::open(&p).unwrap();
        assert!(w.get_f32("nope").is_err());
    }
}

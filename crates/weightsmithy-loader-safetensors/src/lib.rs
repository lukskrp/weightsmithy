//! safetensors loader — Phase 1 primary path.
//! Read-only. Base file is mmapped/read, never written.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use weightsmithy_core::{BaseWeights, TensorMeta};

pub struct SafeTensorsWeights {
    source: String,
    base_id: String,
    tensors: Vec<TensorMeta>,
    /// Raw file bytes kept alive for the parsed view.
    data: Vec<u8>,
}

impl SafeTensorsWeights {
    pub fn open(path: &Path) -> Result<Self> {
        let data =
            std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let base_id = format!("sha256:{}", weightsmithy_core::sha256_hex(&data));
        // Parse to validate + collect metadata (safetensors 0.4 API).
        let st = safetensors::SafeTensors::deserialize(&data).context("parsing safetensors")?;
        let mut tensors = Vec::new();
        for name in st.names() {
            let tv = st
                .tensor(name)
                .with_context(|| format!("reading tensor '{name}'"))?;
            let shape: Vec<usize> = tv.shape().to_vec();
            let numel: usize = shape.iter().product::<usize>().max(1);
            tensors.push(TensorMeta {
                name: name.to_string(),
                shape,
                dtype: format!("{:?}", tv.dtype()),
                numel,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Self {
            source: PathBuf::from(path).display().to_string(),
            base_id,
            tensors,
            data,
        })
    }

    pub fn base_id_str(&self) -> &str {
        &self.base_id
    }

    /// Load all tensors as f32 (dequantized/uniform view for analysis).
    pub fn load_all_f32(&self) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
        let mut out = HashMap::new();
        for t in &self.tensors {
            out.insert(t.name.clone(), self.get_f32(&t.name)?);
        }
        Ok(out)
    }
}

fn dtype_to_f32(dtype: safetensors::Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    use safetensors::Dtype as D;
    match dtype {
        D::F32 => {
            if bytes.len() % 4 != 0 {
                anyhow::bail!("F32 byte len not multiple of 4");
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        D::F16 => {
            if bytes.len() % 2 != 0 {
                anyhow::bail!("F16 byte len not multiple of 2");
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        D::BF16 => {
            if bytes.len() % 2 != 0 {
                anyhow::bail!("BF16 byte len not multiple of 2");
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        D::F64 => {
            if bytes.len() % 8 != 0 {
                anyhow::bail!("F64 byte len not multiple of 8");
            }
            Ok(bytes
                .chunks_exact(8)
                .map(|c| {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                })
                .collect())
        }
        other => anyhow::bail!("unsupported dtype for analysis view: {other:?}"),
    }
}

impl BaseWeights for SafeTensorsWeights {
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
        let st = safetensors::SafeTensors::deserialize(&self.data).context("parsing safetensors")?;
        let tv = st.tensor(name).with_context(|| format!("tensor '{name}' not found"))?;
        let shape = tv.shape().to_vec();
        let data = dtype_to_f32(tv.dtype(), tv.data())?;
        Ok((shape, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    fn write_test_file(path: &Path) {
        // Tiny model: 2 tensors, deterministic values.
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let mut a_bytes = Vec::new();
        for v in &a {
            a_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let b: Vec<f32> = vec![0.0, -1.0, 1.0];
        let mut b_bytes = Vec::new();
        for v in &b {
            b_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let views = vec![
            ("layer0.weight", TensorView::new(safetensors::Dtype::F32, vec![2, 2], &a_bytes).unwrap()),
            ("layer1.bias", TensorView::new(safetensors::Dtype::F32, vec![3], &b_bytes).unwrap()),
        ];
        // serialize() borrows views; keep bytes alive until after call.
        let serialized = safetensors::tensor::serialize(views, &None).unwrap();
        std::fs::write(path, serialized).unwrap();
    }

    #[test]
    fn open_and_read_tiny() {
        let dir = std::env::temp_dir().join("weightsmithy-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.safetensors");
        write_test_file(&p);
        let w = SafeTensorsWeights::open(&p).unwrap();
        assert!(w.base_id().starts_with("sha256:"));
        let list = w.list_tensors();
        assert_eq!(list.len(), 2);
        let (shape, data) = w.get_f32("layer0.weight").unwrap();
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
    }
}

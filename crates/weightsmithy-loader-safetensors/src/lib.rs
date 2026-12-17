//! safetensors loader — Phase 1 primary path, sharded/streaming since Phase 3.
//! Read-only. Base files are never written.
//!
//! `open` accepts a single `.safetensors` file, a directory of shards
//! (with or without `model.safetensors.index.json`), or an index file.
//! Headers are parsed by seeking (only the JSON header is read at open);
//! `get_f32` seeks to the tensor's bytes — no whole-file residency, so a
//! 13 GB sharded checkpoint diffs shard-by-shard on this machine.
//!
//! `base_id`: single-file inputs keep the legacy `sha256:<file bytes>`.
//! Directory/index inputs hash, in sorted shard-filename order, each
//! shard's filename followed by its bytes (order-independent, stable).

use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use weightsmithy_core::{BaseWeights, TensorMeta};

struct TensorLoc {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

struct Shard {
    path: PathBuf,
    data_start: u64,
    tensors: HashMap<String, TensorLoc>,
}

pub struct SafeTensorsWeights {
    source: String,
    base_id: String,
    shards: Vec<Shard>,
    tensors: Vec<TensorMeta>,
    index: HashMap<String, usize>,
}

fn sha256_stream(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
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

fn read_header(path: &Path) -> Result<(u64, serde_json::Value)> {
    let mut f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .with_context(|| format!("reading safetensors header length from {}", path.display()))?;
    let hlen = u64::from_le_bytes(len_buf);
    anyhow::ensure!(hlen <= 64 * 1024 * 1024, "safetensors header too large ({hlen} bytes) in {}", path.display());
    let mut buf = vec![0u8; hlen as usize];
    f.read_exact(&mut buf)
        .with_context(|| format!("reading safetensors header from {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_slice(&buf)
        .with_context(|| format!("parsing safetensors header in {}", path.display()))?;
    Ok((8 + hlen, v))
}

fn dtype_to_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            anyhow::ensure!(bytes.len() % 4 == 0, "F32 byte len not multiple of 4");
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        "F16" => {
            anyhow::ensure!(bytes.len() % 2 == 0, "F16 byte len not multiple of 2");
            Ok(bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
        }
        "BF16" => {
            anyhow::ensure!(bytes.len() % 2 == 0, "BF16 byte len not multiple of 2");
            Ok(bytes.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
        }
        "F64" => {
            anyhow::ensure!(bytes.len() % 8 == 0, "F64 byte len not multiple of 8");
            Ok(bytes.chunks_exact(8).map(|c| {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            }).collect())
        }
        other => anyhow::bail!("unsupported dtype for analysis view: {other}"),
    }
}

impl SafeTensorsWeights {
    /// Open a single safetensors file, a shard directory, or an index file.
    pub fn open(path: &Path) -> Result<Self> {
        // Resolve shard files + id mode.
        let (shard_paths, legacy_id): (Vec<PathBuf>, bool) = if path.is_dir() {
            let index_path = path.join("model.safetensors.index.json");
            if index_path.is_file() {
                (index_shards(&index_path)?, false)
            } else {
                let mut files: Vec<PathBuf> = std::fs::read_dir(path)
                    .with_context(|| format!("reading directory {}", path.display()))?
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("safetensors"))
                    .collect();
                anyhow::ensure!(!files.is_empty(), "no .safetensors shards in {}", path.display());
                files.sort();
                (files, false)
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            (index_shards(path)?, false)
        } else {
            (vec![path.to_path_buf()], true)
        };

        // Parse headers only (streaming open).
        let mut shards: Vec<Shard> = Vec::new();
        let mut tensors: Vec<TensorMeta> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for (si, spath) in shard_paths.iter().enumerate() {
            let (data_start, header) = read_header(spath)?;
            let obj = header.as_object().with_context(|| format!("safetensors header in {} is not an object", spath.display()))?;
            let mut locs = HashMap::new();
            for (name, info) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = info.get("dtype").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let shape: Vec<usize> = info.get("shape").and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                    .unwrap_or_default();
                let offs = info.get("data_offsets").and_then(|v| v.as_array()).cloned().unwrap_or_default();
                let (start, end) = match offs.as_slice() {
                    [s, e] => (s.as_u64().unwrap_or(0), e.as_u64().unwrap_or(0)),
                    _ => anyhow::bail!("tensor '{name}' in {} has malformed data_offsets", spath.display()),
                };
                let numel: usize = shape.iter().product::<usize>().max(1);
                tensors.push(TensorMeta { name: name.clone(), shape: shape.clone(), dtype: dtype.clone(), numel });
                locs.insert(name.clone(), TensorLoc { dtype, shape, start, end });
                index.insert(name.clone(), si);
            }
            shards.push(Shard { path: spath.clone(), data_start, tensors: locs });
        }
        anyhow::ensure!(!tensors.is_empty(), "no tensors found under {}", path.display());
        tensors.sort_by(|a, b| a.name.cmp(&b.name));

        // base_id: legacy single-file hash, else sorted-names streamed hash.
        let base_id = if legacy_id && shard_paths.len() == 1 {
            format!("sha256:{}", sha256_stream(&shard_paths[0])?)
        } else {
            use sha2::{Digest, Sha256};
            let mut h = Sha256::new();
            let mut named: Vec<&PathBuf> = shard_paths.iter().collect();
            named.sort_by_key(|p| p.file_name().unwrap_or_default());
            for sp in named {
                let fname = sp.file_name().and_then(|n| n.to_str()).unwrap_or("");
                h.update(fname.as_bytes());
                h.update([0u8]);
                let mut f = std::fs::File::open(sp).with_context(|| format!("reading {}", sp.display()))?;
                let mut buf = vec![0u8; 1024 * 1024];
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 { break; }
                    h.update(&buf[..n]);
                }
                h.update([0u8; 32]);
            }
            format!("sha256:{}", hex::encode(h.finalize()))
        };

        Ok(Self {
            source: path.display().to_string(),
            base_id,
            shards,
            tensors,
            index,
        })
    }

    pub fn base_id_str(&self) -> &str {
        &self.base_id
    }

    /// Load all tensors as f32 (dequantized/uniform view for analysis).
    /// Streams shard-by-shard; the caller owns the resulting map.
    pub fn load_all_f32(&self) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
        let mut out = HashMap::new();
        for t in &self.tensors {
            out.insert(t.name.clone(), self.get_f32(&t.name)?);
        }
        Ok(out)
    }
}

fn index_shards(index_path: &Path) -> Result<Vec<PathBuf>> {
    let text = std::fs::read_to_string(index_path)
        .with_context(|| format!("reading {}", index_path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing {}", index_path.display()))?;
    let wm = v.get("weight_map").and_then(|x| x.as_object())
        .with_context(|| format!("{} has no weight_map object", index_path.display()))?;
    let dir = index_path.parent().unwrap_or(Path::new("."));
    let mut names: HashSet<String> = HashSet::new();
    for shard in wm.values() {
        if let Some(s) = shard.as_str() {
            names.insert(s.to_string());
        }
    }
    anyhow::ensure!(!names.is_empty(), "{} indexes no shards", index_path.display());
    let mut out: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
    out.sort();
    Ok(out)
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
        let si = *self.index.get(name).with_context(|| format!("tensor '{name}' not found"))?;
        let shard = &self.shards[si];
        let loc = shard.tensors.get(name).with_context(|| format!("tensor '{name}' not found"))?;
        let mut f = std::fs::File::open(&shard.path)
            .with_context(|| format!("reading {}", shard.path.display()))?;
        f.seek(SeekFrom::Start(shard.data_start + loc.start))
            .with_context(|| format!("seeking tensor '{name}'"))?;
        let mut bytes = vec![0u8; (loc.end - loc.start) as usize];
        f.read_exact(&mut bytes).with_context(|| format!("reading tensor '{name}'"))?;
        let data = dtype_to_f32(&loc.dtype, &bytes)?;
        Ok((loc.shape.clone(), data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::collections::BTreeMap;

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
        let serialized = safetensors::tensor::serialize(views, &None).unwrap();
        std::fs::write(path, serialized).unwrap();
    }

    fn write_shard(path: &Path, tensors: &[(&str, Vec<f32>, Vec<usize>)]) {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
        for (name, vals, _) in tensors {
            let mut b = Vec::new();
            for v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            owned.push((name.to_string(), b));
        }
        let views: Vec<(&str, TensorView)> = owned.iter().zip(tensors.iter())
            .map(|((n, b), (_, _, shape))| (n.as_str(), TensorView::new(safetensors::Dtype::F32, shape.clone(), b).unwrap()))
            .collect();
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

    #[test]
    fn open_sharded_dir_and_index() {
        let dir = std::env::temp_dir().join("weightsmithy-shard-tests");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_shard(&dir.join("model-00001-of-00002.safetensors"), &[
            ("a.weight", vec![1.0, 2.0], vec![2]),
        ]);
        write_shard(&dir.join("model-00002-of-00002.safetensors"), &[
            ("b.weight", vec![3.0, 4.0, 5.0], vec![3]),
        ]);
        let mut wm = BTreeMap::new();
        wm.insert("a.weight", "model-00001-of-00002.safetensors");
        wm.insert("b.weight", "model-00002-of-00002.safetensors");
        let index = serde_json::json!({"metadata": {"total_size": 20}, "weight_map": wm});
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string(&index).unwrap()).unwrap();

        // Via directory.
        let w = SafeTensorsWeights::open(&dir).unwrap();
        let names: Vec<_> = w.list_tensors().iter().map(|t| t.name.clone()).collect();
        assert_eq!(names, vec!["a.weight", "b.weight"]);
        assert_eq!(w.get_f32("a.weight").unwrap().1, vec![1.0, 2.0]);
        assert_eq!(w.get_f32("b.weight").unwrap().1, vec![3.0, 4.0, 5.0]);
        assert!(w.base_id().starts_with("sha256:"));
        // Via index file: identical id.
        let w2 = SafeTensorsWeights::open(&dir.join("model.safetensors.index.json")).unwrap();
        assert_eq!(w.base_id(), w2.base_id());
        // Single-file legacy id is the plain file hash (unchanged behavior).
        let single = SafeTensorsWeights::open(&dir.join("model-00001-of-00002.safetensors")).unwrap();
        let expect = format!("sha256:{}", weightsmithy_core::sha256_hex(&std::fs::read(dir.join("model-00001-of-00002.safetensors")).unwrap()));
        assert_eq!(single.base_id(), expect);
    }
}

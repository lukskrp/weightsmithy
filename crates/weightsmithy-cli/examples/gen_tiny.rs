//! Generate data/tiny.safetensors — deterministic fixture for Milestone 1.1/1.2.
use safetensors::tensor::TensorView;

fn main() -> anyhow::Result<()> {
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
        (
            "layer0.weight",
            TensorView::new(safetensors::Dtype::F32, vec![2, 2], &a_bytes).unwrap(),
        ),
        (
            "layer1.bias",
            TensorView::new(safetensors::Dtype::F32, vec![3], &b_bytes).unwrap(),
        ),
    ];
    let serialized = safetensors::tensor::serialize(views, &None).unwrap();
    std::fs::create_dir_all("data")?;
    std::fs::write("data/tiny.safetensors", &serialized)?;
    println!("wrote data/tiny.safetensors ({} bytes)", serialized.len());
    Ok(())
}

//! Generate data/tiny.gguf — GGUF mirror of the safetensors tiny fixture.
//! layer0.weight F32 [2,2] = [1,2,3,4]; layer1.bias F32 [3] = [0,-1,1].
//! Run: cargo run -p weightsmithy-loader-gguf --example gen_tiny_gguf

use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Tensor};

fn main() -> anyhow::Result<()> {
    let dev = Device::Cpu;
    let w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &dev)?;
    let qw = QTensor::quantize(&w, GgmlDType::F32)?;
    let b = Tensor::from_vec(vec![0.0f32, -1.0, 1.0], 3, &dev)?;
    let qb = QTensor::quantize(&b, GgmlDType::F32)?;
    std::fs::create_dir_all("data")?;
    let mut f = std::fs::File::create("data/tiny.gguf")?;
    let arch = gguf_file::Value::String("weightsmithy-tiny".to_string());
    gguf_file::write(
        &mut f,
        &[("general.architecture", &arch)],
        &[("layer0.weight", &qw), ("layer1.bias", &qb)],
    )?;
    let len = std::fs::metadata("data/tiny.gguf")?.len();
    println!("wrote data/tiny.gguf ({len} bytes)");
    Ok(())
}

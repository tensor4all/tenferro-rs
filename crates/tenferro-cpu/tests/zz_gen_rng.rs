// temporary generator of the fixed expected values
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{TensorRandom, TensorRead, Tensor, DType};
use tenferro_core_ops::RngAlgorithm;

#[test]
fn gen_values() {
    let mut engine = CpuEngine::serial();
    let mk = |words: [i32; 2]| Tensor::from_vec_col_major(vec![2], words.to_vec()).unwrap();
    for (name, alg) in [("philox", RngAlgorithm::Philox4x32_10), ("threefry", RngAlgorithm::Threefry2x32_20)] {
        let key = mk([0x0123_4567_i32, 0x89AB_CDEF_u32 as i32]);
        let u32v = engine.rng_uniform_read(TensorRead::from_tensor(&key), alg, DType::F32, &[4]).unwrap();
        println!("{name} uniform f32 bits = {:?}", u32v.as_slice::<f32>().unwrap().iter().map(|x| format!("0x{:08X}", x.to_bits())).collect::<Vec<_>>());
        let u64v = engine.rng_uniform_read(TensorRead::from_tensor(&key), alg, DType::F64, &[3]).unwrap();
        println!("{name} uniform f64 bits = {:?}", u64v.as_slice::<f64>().unwrap().iter().map(|x| format!("0x{:016X}", x.to_bits())).collect::<Vec<_>>());
        let n32v = engine.rng_normal_read(TensorRead::from_tensor(&key), alg, DType::F32, &[4]).unwrap();
        println!("{name} normal f32 bits = {:?}", n32v.as_slice::<f32>().unwrap().iter().map(|x| format!("0x{:08X}", x.to_bits())).collect::<Vec<_>>());
        let n64v = engine.rng_normal_read(TensorRead::from_tensor(&key), alg, DType::F64, &[3]).unwrap();
        println!("{name} normal f64 bits = {:?}", n64v.as_slice::<f64>().unwrap().iter().map(|x| format!("0x{:016X}", x.to_bits())).collect::<Vec<_>>());
        let c32v = engine.rng_uniform_read(TensorRead::from_tensor(&key), alg, DType::C32, &[2]).unwrap();
        println!("{name} uniform c32 bits = {:?}", c32v.as_slice::<tenferro_tensor::Complex32>().unwrap().iter().map(|z| format!("(0x{:08X}, 0x{:08X})", z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>());
        let nc64v = engine.rng_normal_read(TensorRead::from_tensor(&key), alg, DType::C64, &[2]).unwrap();
        println!("{name} normal c64 bits = {:?}", nc64v.as_slice::<tenferro_tensor::Complex64>().unwrap().iter().map(|z| format!("(0x{:016X}, 0x{:016X})", z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>());
        let lo32 = Tensor::from_vec_col_major(vec![], vec![-5i32]).unwrap();
        let hi32 = Tensor::from_vec_col_major(vec![], vec![7i32]).unwrap();
        let i32v = engine.rng_integer_read(TensorRead::from_tensor(&key), TensorRead::from_tensor(&lo32), TensorRead::from_tensor(&hi32), alg, DType::I32, &[4]).unwrap();
        println!("{name} integer i32 = {:?}", i32v.as_slice::<i32>().unwrap());
        let lo64 = Tensor::from_vec_col_major(vec![], vec![-1_099_511_627_776i64]).unwrap();
        let hi64 = Tensor::from_vec_col_major(vec![], vec![1_099_511_627_776i64]).unwrap();
        let i64v = engine.rng_integer_read(TensorRead::from_tensor(&key), TensorRead::from_tensor(&lo64), TensorRead::from_tensor(&hi64), alg, DType::I64, &[3]).unwrap();
        println!("{name} integer i64 = {:?}", i64v.as_slice::<i64>().unwrap());
        let split = engine.rng_split_read(TensorRead::from_tensor(&key), alg, 3).unwrap();
        println!("{name} split = {:?}", split.as_slice::<i32>().unwrap());
        let data = Tensor::from_vec_col_major(vec![], vec![7i32]).unwrap();
        let fold = engine.rng_fold_in_read(TensorRead::from_tensor(&key), TensorRead::from_tensor(&data), alg).unwrap();
        println!("{name} fold_in(7) = {:?}", fold.as_slice::<i32>().unwrap());
    }
}

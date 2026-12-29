use num_complex::Complex64;
use tenferro_core::{
    op::apply,
    tensor::{Rank, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_fft::{C2c, Normalisation};

#[test]
fn c2c_through_validated_cpu_entry() {
    let c = Complex64::new;
    let input = Tensor::new(
        [2, 2],
        &[c(1.0, 1.0), c(2.0, 0.0), c(3.0, -1.0), c(5.0, 2.0)],
    )
    .unwrap();
    let mut engine = serial();
    let op = C2c {
        axis: -1,
        inverse: false,
        normalisation: Normalisation::Backward,
    };
    let output: Tensor<Complex64, Rank<2>> =
        apply(&op, &mut engine, &[&input]).unwrap().cast().unwrap();
    assert_eq!(output.layout().dims(), &[2, 2]);
    assert_eq!(
        output.map().unwrap().host().unwrap().data(),
        &[c(4.0, 0.0), c(7.0, 2.0), c(-2.0, 2.0), c(-3.0, -2.0)]
    );
}

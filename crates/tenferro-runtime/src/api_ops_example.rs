use tenferro_runtime::extension::api_ops;

api_ops! {
    family: example;

    layer concrete {
        trait_doc: "Example extension operations on integers.";
        trait_def: pub trait ExampleOps;
        impl_def: impl ExampleOps for i32;
        receiver: self;
        tensor_arg: &i32;
        result: Result;
        forward: self::forward;
    }

    op example_sign {
        summary: "Return the sign of the receiver.";
        operands: (value);
        options: none;
        output: i32;
        dtypes: "i32";
        layers: [concrete];
        into: [];
        layout: "Scalar.";
        errors: [];
        omissions: [];
        example concrete: "assert_eq!((-2_i32).example_sign().ok(), Some(-1));";
    }
}

type Result<T> = std::result::Result<T, std::convert::Infallible>;

mod forward {
    pub(super) fn example_sign(value: &i32) -> super::Result<i32> {
        Ok(value.signum())
    }
}

pub(crate) fn main() {
    assert_eq!((-2_i32).example_sign(), Ok(-1));
}

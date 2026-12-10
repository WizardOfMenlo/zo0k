pub(crate) use super::portable::PortableLane as WasmSimd128Lane;

pub(crate) mod simd128 {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::super::portable::PortableLane;

    define_gf2_isa_kernels!(PortableLane);
}

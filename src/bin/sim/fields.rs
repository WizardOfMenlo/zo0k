use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure};
use crate::vectors::{FIELD_PRODUCTS_128, FIELD_PRODUCTS_256};
use zo0k::arch::kernels::{LANES_MAX, LaneMethods};
use zo0k::arch::{Isa, kernels};
use zo0k::field::BinaryField;
use zo0k::{Field, FieldSize, Gf2_128, Gf2_256};

const SAMPLES: usize = 48;
const MODULUS_LOW: u128 = 0x87;
const LANE_ROWS: usize = 23;
const LANE_RANDOM_RUNS: usize = 1024;
const WIDE_LANES: [(&str, usize); 2] = [("x86_64-avx2-vpclmul", 2), ("x86_64-avx512-vpclmul", 4)];
const EDGE_OPERANDS: [u128; 14] = [
    0,
    1,
    u128::MAX,
    1 << 127,
    1 << 121,
    (1 << 7) - 1,
    1 << 64,
    (1 << 64) - 1,
    0x1111_1111_1111_1111_1111_1111_1111_1111,
    0x2222_2222_2222_2222_2222_2222_2222_2222,
    0x4444_4444_4444_4444_4444_4444_4444_4444,
    0x8888_8888_8888_8888_8888_8888_8888_8888,
    0xffff_ffff_0000_0000_ffff_ffff_0000_0000,
    0x0000_0000_ffff_ffff_0000_0000_ffff_ffff,
];

pub fn mul_reference_128(mut a: u128, mut b: u128) -> u128 {
    let mut product = 0;
    for _ in 0..128 {
        if b & 1 == 1 {
            product ^= a;
        }
        b >>= 1;
        let carry = a >> 127;
        a <<= 1;
        if carry == 1 {
            a ^= 0b1000_0111;
        }
    }
    assert_eq!(b, 0);
    product
}

pub fn limbs<F: Field>(element: F) -> (u128, u128) {
    assert!(F::BYTES == 16 || F::BYTES == 32);
    let mut bytes = vec![0u8; F::BYTES];
    element.write_bytes(&mut bytes);
    let low = u128::from_le_bytes(bytes[..16].try_into().expect("sixteen bytes"));
    let high =
        if F::BYTES == 32 { u128::from_le_bytes(bytes[16..].try_into().expect("sixteen bytes")) } else { 0 };
    (low, high)
}

pub fn from_limbs<F: Field>(low: u128, high: u128) -> F {
    assert!(F::BYTES == 16 || F::BYTES == 32);
    assert!(F::BYTES == 32 || high == 0);
    let mut bytes = low.to_le_bytes().to_vec();
    if F::BYTES == 32 {
        bytes.extend(high.to_le_bytes());
    }
    F::from_bytes(&bytes).expect("every string of the field length encodes an element")
}

pub fn mul_reference<F: Field>(p: F, q: F) -> F {
    let ((a, b), (c, d)) = (limbs(p), limbs(q));
    let m = mul_reference_128;
    if F::BYTES == 16 {
        assert_eq!((b, d), (0, 0));
        return from_limbs(m(a, c), 0);
    }
    let bd = m(b, d);
    let product = from_limbs(m(a, c) ^ m(bd, 1 << 121), m(a, d) ^ m(b, c) ^ bd);
    assert_eq!(F::BYTES, 32);
    product
}

pub fn convert<F: Field, G: Field>(element: F) -> G {
    let mut bytes = vec![0u8; F::BYTES];
    element.write_bytes(&mut bytes);
    bytes.resize(G::BYTES, 0);
    let converted = G::from_bytes(&bytes).expect("every string of the field length encodes an element");
    assert_eq!(bytes.len(), G::BYTES);
    converted
}

pub fn uniform<F: Field>(prng: &mut Prng) -> F {
    let bytes = prng.bytes(F::BYTES);
    let element = F::from_bytes(&bytes).expect("every string of the field length encodes an element");
    assert_eq!(bytes.len(), F::BYTES);
    element
}

pub fn uniforms<F: Field>(prng: &mut Prng, count: usize) -> Vec<F> {
    let elements: Vec<F> = (0..count).map(|_| uniform(prng)).collect();
    assert_eq!(elements.len(), count);
    elements
}

pub fn nonzero<F: Field>(prng: &mut Prng) -> F {
    for _ in 0..64 {
        let element = uniform(prng);
        if element != F::ZERO {
            return element;
        }
    }
    F::ONE
}

pub fn special<F: Field>(prng: &mut Prng) -> F {
    let mut bytes = vec![0u8; F::BYTES];
    match prng.below(8) {
        0 => {}
        1 => bytes[0] = 1,
        2 => bytes.fill(0xff),
        3 => {
            let bit = prng.below(8 * F::BYTES);
            bytes[bit / 8] = 1 << (bit % 8);
        }
        4 => bytes[F::BYTES - 1] = 0x80,
        _ => bytes = prng.bytes(F::BYTES),
    }
    assert_eq!(bytes.len(), F::BYTES);
    F::from_bytes(&bytes).expect("every string of the field length encodes an element")
}

fn ring_axioms<F: Field>(p: F, q: F, r: F) -> Result<(), String> {
    let show = || format!("{} on {p:?}, {q:?}, {r:?}", F::NAME);
    ensure(p * (q + r) == p * q + p * r, || format!("distributivity fails {}", show()))?;
    ensure((p * q) * r == p * (q * r), || format!("multiplication is not associative {}", show()))?;
    ensure((p + q) + r == p + (q + r), || format!("addition is not associative {}", show()))?;
    ensure(p * q == q * p && p + q == q + p, || format!("commutativity fails {}", show()))?;
    ensure(p - q == p + (-q) && -p == p && p + p == F::ZERO, || format!("negation fails {}", show()))?;
    ensure(p + F::ZERO == p && p * F::ONE == p && p * F::ZERO == F::ZERO, || {
        format!("identities fail {}", show())
    })?;
    ensure(p.square() == p * p, || format!("square differs from product {}", show()))?;
    ensure(p.pow(5) == p * p * p * p * p && p.pow(0) == F::ONE && p.pow(1) == p, || {
        format!("pow fails {}", show())
    })?;
    let (mut sum, mut difference, mut product) = (p, p, p);
    sum += q;
    difference -= q;
    product *= q;
    ensure(sum == p + q && difference == p - q && product == p * q, || {
        format!("compound assignment {}", show())
    })?;
    if p != F::ZERO {
        let inverse = p.inverse();
        ensure(p * inverse == F::ONE && inverse.inverse() == p, || format!("inverse fails {}", show()))?;
    }
    Ok(())
}

fn reference_products<F: BinaryField>(p: F, q: F, w: u128) -> Result<(), String> {
    let show = || format!("{} on {p:?}, {q:?}, {w:#x}", F::NAME);
    ensure(p * q == mul_reference(p, q), || format!("product differs from the reference {}", show()))?;
    ensure(p.square() == mul_reference(p, p), || format!("square differs from the reference {}", show()))?;
    let base = F::from_base(w);
    ensure(p.mul_base(w) == p * base, || format!("mul_base differs from the product {}", show()))?;
    ensure(p.mul_base(w) == mul_reference(p, base), || {
        format!("mul_base differs from the reference {}", show())
    })?;
    let (v, _) = limbs(q);
    let embedded = F::from_base(mul_reference_128(v, w));
    ensure(embedded == F::from_base(v) * base, || {
        format!("the subfield embedding is not multiplicative {}", show())
    })?;
    ensure(F::from_base(v ^ w) == F::from_base(v) + base, || {
        format!("the subfield embedding is not additive {}", show())
    })?;
    Ok(())
}

fn encodings<F: Field>(p: F, prng: &mut Prng) -> Result<(), String> {
    let mut bytes = vec![0u8; F::BYTES];
    p.write_bytes(&mut bytes);
    ensure(F::from_bytes(&bytes) == Some(p), || {
        format!("{} encoding does not round trip for {p:?}", F::NAME)
    })?;
    for len in [0, F::BYTES - 1, F::BYTES + 1, 2 * F::BYTES] {
        let other = vec![0u8; len];
        ensure(F::from_bytes(&other).is_none(), || {
            format!("{} accepts an encoding of {len} bytes", F::NAME)
        })?;
    }
    let fresh = prng.bytes(F::BYTES);
    let mut source = fresh.clone();
    let sampled = F::sample(|target| {
        let take = target.len().min(source.len());
        target[..take].copy_from_slice(&source[..take]);
        source.drain(..take);
    });
    ensure(Some(sampled) == F::from_bytes(&fresh), || format!("{} sample differs from decoding", F::NAME))?;
    Ok(())
}

fn constants<F: Field>() -> Result<(), String> {
    ensure(F::from_integer(6) == F::ZERO && F::from_integer(7) == F::ONE, || {
        format!("{} from_integer", F::NAME)
    })?;
    ensure([F::ONE, F::ONE, F::ONE].iter().sum::<F>() == F::ONE, || {
        format!("{} sum of references", F::NAME)
    })?;
    ensure([F::ONE, F::ONE].into_iter().sum::<F>() == F::ZERO, || format!("{} sum of values", F::NAME))?;
    ensure(F::SIZE == FieldSize { bits: F::BITS, bytes: F::BYTES }, || format!("{} size", F::NAME))?;
    ensure(F::BITS as usize == 8 * F::BYTES, || {
        format!("{} has {} bits in {} bytes", F::NAME, F::BITS, F::BYTES)
    })?;
    ensure(F::default() == F::ZERO && F::ONE != F::ZERO, || format!("{} default or one", F::NAME))?;
    Ok(())
}

pub fn axioms<F: BinaryField>(prng: &mut Prng) -> Result<(), String> {
    constants::<F>()?;
    let mut total = F::ZERO;
    let mut elements = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let (p, q, r): (F, F, F) = (special(prng), special(prng), uniform(prng));
        let w = limbs(special::<Gf2_128>(prng)).0;
        ring_axioms(p, q, r)?;
        reference_products(p, q, w)?;
        encodings(p, prng)?;
        total += p;
        elements.push(p);
    }
    ensure(elements.iter().sum::<F>() == total, || format!("{} sum of a list", F::NAME))?;
    ensure(elements.len() == SAMPLES, || "sample count".to_string())
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    ctx.check("field_axioms_gf2_128", axioms::<Gf2_128>)?;
    ctx.check("field_axioms_gf2_256", axioms::<Gf2_256>)?;
    Ok(())
}

pub fn moduli_are_irreducible() -> Result<(), String> {
    let mut power = 2u128;
    for _ in 0..64 {
        power = mul_reference_128(power, power);
    }
    let difference = Gf2_128::new(power ^ 2);
    ensure(difference * difference.inverse() == Gf2_128::ONE, || "x^(2^64) - x is not invertible".into())?;
    for _ in 0..64 {
        power = mul_reference_128(power, power);
    }
    ensure(power == 2, || "x^(2^128) differs from x".into())?;
    let mut conjugate = 1u128 << 121;
    let mut trace = conjugate;
    for _ in 1..128 {
        conjugate = mul_reference_128(conjugate, conjugate);
        trace ^= conjugate;
    }
    ensure(trace == 1, || "the extension constant has trace zero".into())
}

pub fn edge_products() -> Result<(), String> {
    let edge = EDGE_OPERANDS;
    for &a in &edge {
        for &b in &edge {
            let product = Gf2_128::new(a) * Gf2_128::new(b);
            ensure(product.limb() == mul_reference_128(a, b), || {
                format!("gf2_128 product of {a:#x} and {b:#x}")
            })?;
            for &c in &edge {
                let (p, q) = (Gf2_256::new(a, b), Gf2_256::new(c, a ^ b));
                ensure(p * q == mul_reference(p, q), || format!("gf2_256 product of {p:?} and {q:?}"))?;
                ensure(p.square() == mul_reference(p, p), || format!("gf2_256 square of {p:?}"))?;
            }
        }
    }
    Ok(())
}

fn known_product<F: BinaryField>(p: F, q: F, expected: F) -> Result<(), String> {
    let show = || format!("{}: the known product of {p:?} and {q:?}", F::NAME);
    ensure(mul_reference(p, q) == expected, || format!("{} differs from the reference", show()))?;
    ensure(p * q == expected && q * p == expected, || format!("{} differs from the field", show()))?;
    ensure(p != q || p.square() == expected, || format!("{} differs from the square", show()))?;
    let (base, high) = limbs(q);
    ensure(high != 0 || p.mul_base(base) == expected, || format!("{} differs from mul_base", show()))?;
    for &isa in Isa::available() {
        let on = || format!("{} on {}", show(), isa.name());
        ensure(kernels::inner_product(isa, &[p], &[q]) == expected, || {
            format!("{} differs from inner_product", on())
        })?;
        let mut scaled = [F::ZERO];
        kernels::add_scaled_slice(isa, &mut scaled, &[p], q);
        ensure(scaled == [expected], || format!("{} differs from add_scaled_slice", on()))?;
        let mut folded = [F::ZERO];
        kernels::fold_slice(isa, &mut folded, &[p], q);
        ensure(folded == [expected], || format!("{} differs from fold_slice", on()))?;
    }
    Ok(())
}

pub fn known_products() -> Result<(), String> {
    const { assert!(FIELD_PRODUCTS_128.len() == 8 && FIELD_PRODUCTS_256.len() == 8) };
    for (a, b, product) in FIELD_PRODUCTS_128 {
        known_product(Gf2_128::new(a), Gf2_128::new(b), Gf2_128::new(product))?;
        known_product(Gf2_256::new(a, 0), Gf2_256::new(b, 0), Gf2_256::new(product, 0))?;
    }
    for (a, b, product) in FIELD_PRODUCTS_256 {
        let (p, q) = (Gf2_256::new(a[0], a[1]), Gf2_256::new(b[0], b[1]));
        known_product(p, q, Gf2_256::new(product[0], product[1]))?;
    }
    let dense = FIELD_PRODUCTS_128.iter().filter(|row| row.0 == u128::MAX || row.1 == u128::MAX).count();
    ensure(dense >= 2, || "the known products hold no all-ones operand".into())
}

type Run = [u128; LANES_MAX];

fn carryless_reference(a: u64, b: u64) -> u128 {
    let mut product = 0u128;
    for bit in 0..64 {
        if (b >> bit) & 1 == 1 {
            product ^= (a as u128) << bit;
        }
    }
    assert!(product >> 127 == 0);
    assert!(b != 1 || product == a as u128);
    product
}

fn wide_product_reference(a: u128, b: u128) -> (u128, u128) {
    let (mut low, mut high) = (0u128, 0u128);
    for bit in 0..128 {
        if (b >> bit) & 1 == 1 {
            low ^= a << bit;
            high ^= if bit == 0 { 0 } else { a >> (128 - bit) };
        }
    }
    assert!(high >> 127 == 0);
    assert!(b != 1 || (low, high) == (a, 0));
    (low, high)
}

fn reduce_reference(low: u128, high: u128) -> u128 {
    let folded = mul_reference_128(high, MODULUS_LOW);
    assert!(high != 1 || folded == MODULUS_LOW);
    assert!(high != 0 || folded == 0);
    low ^ folded
}

fn lane_reference(a: &Run, b: &Run, c: &Run) -> LaneMethods {
    let each = |method: &dyn Fn(u128, u128, u128) -> u128| -> Run {
        std::array::from_fn(|lane| method(a[lane], b[lane], c[lane]))
    };
    let reference = LaneMethods {
        lanes: LANES_MAX,
        has_carryless_mul: false,
        zero: [0; LANES_MAX],
        modulus: [(MODULUS_LOW << 64) | MODULUS_LOW; LANES_MAX],
        broadcast: [a[0]; LANES_MAX],
        first: a[0],
        pack_v: *a,
        xor: each(&|x, y, _| x ^ y),
        xor3: each(&|x, y, z| x ^ y ^ z),
        swap_lanes: each(&|x, _, _| x.rotate_left(64)),
        zip_lo: each(&|x, y, _| (x as u64 as u128) | ((y as u64 as u128) << 64)),
        zip_hi: each(&|x, y, _| (x >> 64) | ((y >> 64) << 64)),
        mul_low: each(&|x, y, _| carryless_reference(x as u64, y as u64)),
        mul_high: each(&|x, y, _| carryless_reference((x >> 64) as u64, (y >> 64) as u64)),
        shift_up: each(&|x, _, _| x << 64),
        shift_down: each(&|x, _, _| x >> 64),
        split_x7: [each(&|x, _, _| x << 121), each(&|x, _, _| x >> 7)],
        reduce: each(&|x, y, _| reduce_reference(x, y)),
        reduce_karatsuba: each(&|x, y, z| reduce_reference(x ^ (y << 64), z ^ (y >> 64))),
        mul_x121: each(&|x, _, _| mul_reference_128(x, 1 << 121)),
        full_product: [
            each(&|x, y, _| wide_product_reference(x, y).0),
            each(&|x, y, _| wide_product_reference(x, y).1),
        ],
        product_karatsuba: each(&|x, y, _| mul_reference_128(x, y)),
        product_twiddle: each(&|x, y, _| mul_reference_128(x, y)),
    };
    assert!(reference.lanes == LANES_MAX && reference.product_karatsuba == reference.product_twiddle);
    reference
}

fn lane_rows(methods: &LaneMethods) -> [(&'static str, Run); LANE_ROWS] {
    let LaneMethods {
        lanes,
        has_carryless_mul: _,
        zero,
        modulus,
        broadcast,
        first,
        pack_v,
        xor,
        xor3,
        swap_lanes,
        zip_lo,
        zip_hi,
        mul_low,
        mul_high,
        shift_up,
        shift_down,
        split_x7,
        reduce,
        reduce_karatsuba,
        mul_x121,
        full_product,
        product_karatsuba,
        product_twiddle,
    } = *methods;
    assert!((1..=LANES_MAX).contains(&lanes));
    [
        ("zero", zero),
        ("modulus", modulus),
        ("load", broadcast),
        ("store", [first, 0, 0, 0]),
        ("pack_v", pack_v),
        ("xor", xor),
        ("xor3", xor3),
        ("swap_lanes", swap_lanes),
        ("zip_lo", zip_lo),
        ("zip_hi", zip_hi),
        ("mul_low", mul_low),
        ("mul_high", mul_high),
        ("shift_up", shift_up),
        ("shift_down", shift_down),
        ("split_x7 (low)", split_x7[0]),
        ("split_x7 (high)", split_x7[1]),
        ("reduce", reduce),
        ("reduce_karatsuba", reduce_karatsuba),
        ("mul_x121", mul_x121),
        ("full_product (low)", full_product[0]),
        ("full_product (high)", full_product[1]),
        ("the carry-less product with a middle term", product_karatsuba),
        ("the product by a precomputed twiddle", product_twiddle),
    ]
}

fn lanes_expected(isa: Isa, wide: bool) -> usize {
    let lanes =
        WIDE_LANES.iter().find(|(name, _)| wide && *name == isa.name()).map_or(1, |&(_, lanes)| lanes);
    assert!((1..=LANES_MAX).contains(&lanes) && (wide || lanes == 1));
    lanes
}

fn lane_methods_agree(isa: Isa, wide: bool, runs: &[Run; 3], want: &LaneMethods) -> Result<(), String> {
    let on = || format!("on the {} lane of {}", if wide { "wide" } else { "narrow" }, isa.name());
    let got = kernels::lane_methods(isa, wide, &runs[0], &runs[1], &runs[2]);
    let lanes = lanes_expected(isa, wide);
    ensure(got.lanes == lanes && got.has_carryless_mul == isa.has_carryless_mul(), || {
        format!("{} lanes with carry-less multiply {}, {}", got.lanes, got.has_carryless_mul, on())
    })?;
    for ((name, got_run), (_, want_run)) in lane_rows(&got).into_iter().zip(lane_rows(want)) {
        let agrees = got_run[..lanes] == want_run[..lanes] && got_run[lanes..].iter().all(|&lane| lane == 0);
        ensure(agrees, || {
            format!("{name} gives {got_run:x?}, not {:x?}, for {runs:x?}, {}", &want_run[..lanes], on())
        })?;
    }
    Ok(())
}

fn lane_runs_agree(runs: &[Run; 3]) -> Result<(), String> {
    let want = lane_reference(&runs[0], &runs[1], &runs[2]);
    assert!(want.first == runs[0][0] && want.pack_v == runs[0]);
    for &isa in Isa::available() {
        lane_methods_agree(isa, false, runs, &want)?;
        lane_methods_agree(isa, true, runs, &want)?;
    }
    Ok(())
}

pub fn lane_methods_match_scalar() -> Result<(), String> {
    let edge = EDGE_OPERANDS;
    let run = |first: usize| -> Run { std::array::from_fn(|lane| edge[(first + lane) % edge.len()]) };
    for i in 0..edge.len() {
        for j in 0..edge.len() {
            for k in 0..edge.len() {
                lane_runs_agree(&[run(i), run(j), run(k)])?;
            }
        }
    }
    let mut prng = Prng::new(0x5eed_0035);
    for _ in 0..LANE_RANDOM_RUNS {
        let runs: [Run; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| limbs(special::<Gf2_128>(&mut prng)).0));
        lane_runs_agree(&runs)?;
    }
    let widest = Isa::available().iter().map(|&isa| lanes_expected(isa, true)).max();
    ensure(widest.is_some_and(|lanes| lanes <= LANES_MAX), || format!("the widest lane has {widest:?} lanes"))
}

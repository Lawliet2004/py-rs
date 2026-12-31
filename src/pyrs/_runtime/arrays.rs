//! NumPy's array operations, with NumPy's results: the same element types, the same layout of
//! new arrays, the same order of additions and the same error messages.
use super::{CoreError, py_check_memory};
use ndarray::{Array, ArrayView, ArrayViewMut, Axis, Dimension, Ix1, Ix2, Slice};

fn shape_text(shape: &[usize]) -> String {
    let sizes: Vec<String> = shape.iter().map(|n| n.to_string()).collect();
    format!("({}{})", sizes.join(","), if shape.len() == 1 { "," } else { "" })
}

/// Whether NumPy walks over the array column by column.
fn by_column<T, D: Dimension>(a: &ArrayView<'_, T, D>) -> Option<bool> {
    match (a.shape(), a.strides()) {
        ([n, m], [down, across]) if *n > 1 && *m > 1 => {
            Some(down.unsigned_abs() < across.unsigned_abs())
        }
        _ => None,
    }
}

fn build<R, D: Dimension>(shape: D, values: Vec<R>) -> Result<Array<R, D>, CoreError> {
    Array::from_shape_vec(shape, values).map_err(|e| CoreError::Value(e.to_string()))
}

pub fn map<A: Copy, R, D: Dimension>(
    a: ArrayView<'_, A, D>,
    f: impl Fn(A) -> R,
) -> Result<Array<R, D>, CoreError> {
    let flip = by_column(&a) == Some(true);
    let a = if flip { a.reversed_axes() } else { a };
    let values = match a.as_slice() {
        Some(all) => all.iter().map(|x| f(*x)).collect(),
        None => a.iter().map(|x| f(*x)).collect(),
    };
    let out = build(a.raw_dim(), values)?;
    Ok(if flip { out.reversed_axes() } else { out })
}

fn joint_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, CoreError> {
    let size = |shape: &[usize], back: usize| {
        if back <= shape.len() { shape[shape.len() - back] } else { 1 }
    };
    let mut out = Vec::new();
    for back in (1..=a.len().max(b.len())).rev() {
        let (n, m) = (size(a, back), size(b, back));
        if n != m && n != 1 && m != 1 {
            return Err(CoreError::Value(format!(
                "operands could not be broadcast together with shapes {} {} ",
                shape_text(a),
                shape_text(b)
            )));
        }
        out.push(if n == 1 { m } else { n });
    }
    Ok(out)
}

fn dim_of<D: Dimension>(shape: &[usize]) -> D {
    let mut dim = D::zeros(shape.len());
    for (i, n) in shape.iter().enumerate() {
        dim[i] = *n;
    }
    dim
}

fn spread<'a, A, D: Dimension, O: Dimension>(
    a: &'a ArrayView<'_, A, D>,
    shape: &O,
) -> Result<ArrayView<'a, A, O>, CoreError> {
    a.broadcast(shape.clone())
        .ok_or_else(|| CoreError::Value("operands could not be broadcast together".to_string()))
}

pub fn zip<A: Copy, B: Copy, R, D: Dimension, E: Dimension, O: Dimension>(
    a: ArrayView<'_, A, D>,
    b: ArrayView<'_, B, E>,
    f: impl Fn(A, B) -> R,
) -> Result<Array<R, O>, CoreError> {
    let shape: O = dim_of(&joint_shape(a.shape(), b.shape())?);
    check_shape::<R>(shape.slice())?;
    let orders = [by_column(&a), by_column(&b)];
    let flip = orders.contains(&Some(true)) && !orders.contains(&Some(false));
    let (mut x, mut y) = (spread(&a, &shape)?, spread(&b, &shape)?);
    if flip {
        (x, y) = (x.reversed_axes(), y.reversed_axes());
    }
    let values = match (x.as_slice(), y.as_slice()) {
        (Some(x), Some(y)) => x.iter().zip(y).map(|(x, y)| f(*x, *y)).collect(),
        _ => x.iter().zip(y.iter()).map(|(x, y)| f(*x, *y)).collect(),
    };
    let out = build(x.raw_dim(), values)?;
    Ok(if flip { out.reversed_axes() } else { out })
}

/// Write `values` over the elements of `into`; one row can fill several.
pub fn assign<A, B: Copy, D: Dimension, E: Dimension>(
    mut into: ArrayViewMut<'_, A, D>,
    values: ArrayView<'_, B, E>,
    f: impl Fn(B) -> A,
) -> Result<(), CoreError> {
    let source = values.broadcast(into.raw_dim()).ok_or_else(|| {
        CoreError::Value(format!(
            "could not broadcast input array from shape {} into shape {}",
            shape_text(values.shape()),
            shape_text(into.shape())
        ))
    })?;
    for (to, from) in into.iter_mut().zip(source.iter()) {
        *to = f(*from);
    }
    Ok(())
}

/// `a += b`, where the result must have the shape of `a`.
pub fn update<A: Copy, B: Copy, D: Dimension, E: Dimension>(
    mut a: ArrayViewMut<'_, A, D>,
    b: ArrayView<'_, B, E>,
    f: impl Fn(A, B) -> A,
) -> Result<(), CoreError> {
    let joint = joint_shape(a.shape(), b.shape()).map_err(|e| match e {
        CoreError::Value(m) => CoreError::Value(format!("{m}{} ", shape_text(a.shape()))),
        other => other,
    })?;
    if joint != a.shape() {
        return Err(CoreError::Value(format!(
            "non-broadcastable output operand with shape {} doesn't match the broadcast shape {}",
            shape_text(a.shape()),
            shape_text(&joint)
        )));
    }
    let dim = a.raw_dim();
    for (x, y) in a.iter_mut().zip(spread(&b, &dim)?.iter()) {
        *x = f(*x, *y);
    }
    Ok(())
}

pub fn fill<A, D: Dimension>(mut a: ArrayViewMut<'_, A, D>, f: impl Fn(&A) -> A) {
    for x in a.iter_mut() {
        *x = f(x);
    }
}

fn check_mask(mask: &[usize], shape: &[usize]) -> Result<(), CoreError> {
    for (axis, (m, n)) in mask.iter().zip(shape).enumerate() {
        if m != n {
            return Err(CoreError::Index(format!(
                "boolean index did not match indexed array along axis {axis}; size of axis is {n} \
                 but size of corresponding boolean axis is {m}"
            )));
        }
    }
    Ok(())
}

pub fn select<A: Copy, D: Dimension>(
    a: ArrayView<'_, A, D>,
    mask: ArrayView<'_, bool, D>,
) -> Result<Array<A, Ix1>, CoreError> {
    check_mask(mask.shape(), a.shape())?;
    let found = a.iter().zip(mask.iter()).filter(|(_, m)| **m).map(|(x, _)| *x);
    Ok(Array::from_vec(found.collect()))
}

pub fn fill_where<A, D: Dimension>(
    mut a: ArrayViewMut<'_, A, D>,
    mask: ArrayView<'_, bool, D>,
    f: impl Fn(&A) -> A,
) -> Result<(), CoreError> {
    check_mask(mask.shape(), a.shape())?;
    for (x, m) in a.iter_mut().zip(mask.iter()) {
        if *m {
            *x = f(x);
        }
    }
    Ok(())
}

pub fn take<A: Copy>(a: ArrayView<'_, A, Ix1>, at: ArrayView<'_, i64, Ix1>) -> Result<Array<A, Ix1>, CoreError> {
    let mut out = Vec::with_capacity(at.len());
    for i in at {
        out.push(a[position(*i, a.len(), 0)?]);
    }
    Ok(Array::from_vec(out))
}

fn position(i: i64, len: usize, axis: usize) -> Result<usize, CoreError> {
    let at = if i < 0 { i + len as i64 } else { i };
    if at < 0 || at >= len as i64 {
        return Err(CoreError::Index(format!(
            "index {i} is out of bounds for axis {axis} with size {len}"
        )));
    }
    Ok(at as usize)
}

/// The part of an axis that `start:stop:step` means, like Python's `slice.indices`.
fn part(
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
    len: usize,
) -> Result<Slice, CoreError> {
    let (n, step) = (len as i64, step.unwrap_or(1));
    if step == 0 {
        return Err(CoreError::Value("slice step cannot be zero".to_string()));
    }
    let (low, high) = if step > 0 { (0, n) } else { (-1, n - 1) };
    let bound = |given: Option<i64>, missing: i64| match given {
        None => missing,
        Some(i) if i < 0 => i.saturating_add(n).max(low),
        Some(i) => i.min(high),
    };
    if step > 0 {
        let (from, to) = (bound(start, 0), bound(stop, n));
        return Ok(Slice::new(from as isize, Some(to.max(from) as isize), step as isize));
    }
    // ndarray starts at the other end of the range when it walks backwards.
    let (from, to) = (bound(start, n - 1), bound(stop, -1));
    if from <= to {
        return Ok(Slice::new(0, Some(0), 1));
    }
    Ok(Slice::new((to + 1) as isize, Some((from + 1) as isize), step as isize))
}

pub enum At {
    Index(i64),
    Range(Option<i64>, Option<i64>, Option<i64>),
}

macro_rules! views {
    ($view:ident, $slice_axis:ident, $line:ident, $row:ident, $block:ident) => {
        pub fn $line<'a, A>(mut a: $view<'a, A, Ix1>, at: At) -> Result<$view<'a, A, Ix1>, CoreError> {
            if let At::Range(start, stop, step) = at {
                let part = part(start, stop, step, a.len())?;
                a.$slice_axis(Axis(0), part);
            }
            Ok(a)
        }

        pub fn $block<'a, A>(
            mut a: $view<'a, A, Ix2>,
            rows: At,
            columns: At,
        ) -> Result<$view<'a, A, Ix2>, CoreError> {
            for (axis, at) in [rows, columns].into_iter().enumerate() {
                if let At::Range(start, stop, step) = at {
                    let part = part(start, stop, step, a.len_of(Axis(axis)))?;
                    a.$slice_axis(Axis(axis), part);
                }
            }
            Ok(a)
        }

        /// One row or one column, or a part of it.
        pub fn $row<'a, A>(
            a: $view<'a, A, Ix2>,
            first: At,
            second: At,
        ) -> Result<$view<'a, A, Ix1>, CoreError> {
            match (first, second) {
                (At::Index(i), rest) => {
                    let i = position(i, a.len_of(Axis(0)), 0)?;
                    $line(a.index_axis_move(Axis(0), i), rest)
                }
                (rest, At::Index(j)) => {
                    let j = position(j, a.len_of(Axis(1)), 1)?;
                    $line(a.index_axis_move(Axis(1), j), rest)
                }
                _ => Err(CoreError::Type("a row or a column needs one index".to_string())),
            }
        }
    };
}
views!(ArrayView, slice_axis_inplace, line, row, block);
views!(ArrayViewMut, slice_axis_inplace, line_mut, row_mut, block_mut);

/// Numbers that NumPy adds up in pairs.
pub trait Real: Copy + std::ops::Add<Output = Self> {
    const START: Self;
    const ZERO: Self;
}
impl Real for f64 {
    const START: Self = -0.0;
    const ZERO: Self = 0.0;
}
impl Real for f32 {
    const START: Self = -0.0;
    const ZERO: Self = 0.0;
}

fn pairwise<T, R: Real>(a: &[T], f: &impl Fn(&T) -> R) -> R {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(R::START, |sum, x| sum + f(x));
    }
    if n > 128 {
        let half = n / 2 - (n / 2) % 8;
        return pairwise(&a[..half], f) + pairwise(&a[half..], f);
    }
    let (blocks, rest) = a.as_chunks::<8>();
    let mut r: [R; 8] = std::array::from_fn(|i| f(&blocks[0][i]));
    for block in &blocks[1..] {
        for (sum, x) in r.iter_mut().zip(block) {
            *sum = *sum + f(x);
        }
    }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    rest.iter().fold(sum, |sum, x| sum + f(x))
}

const BUFFER: usize = 8192;

/// `a.sum()` of real numbers, bit for bit.
pub fn sum<T: Copy, R: Real, D: Dimension>(
    a: ArrayView<'_, T, D>,
    f: impl Fn(&T) -> R,
) -> Result<R, CoreError> {
    let a = if by_column(&a) == Some(true) { a.reversed_axes() } else { a };
    if let Some(all) = a.as_slice() {
        return Ok(R::ZERO + pairwise(all, &f));
    }
    if by_column(&a).is_some() && a.len() > BUFFER {
        return Err(CoreError::Limit(
            "the sum of a part of a large 2-D array depends on NumPy's buffers; \
             add up a .copy() of the part"
                .to_string(),
        ));
    }
    let all: Vec<T> = a.iter().copied().collect();
    Ok(R::ZERO + pairwise(&all, &f))
}

/// The sum of whole numbers as real numbers, which NumPy converts one buffer at a time.
pub fn sum_converted<T: Copy, D: Dimension>(a: ArrayView<'_, T, D>, f: impl Fn(&T) -> f64) -> f64 {
    let a = if by_column(&a) == Some(true) { a.reversed_axes() } else { a };
    let all: Vec<f64> = a.iter().map(f).collect();
    all.chunks(BUFFER).fold(0.0, |sum, part| sum + pairwise(part, &|x| *x))
}

pub fn variance<T, D: Dimension>(a: ArrayView<'_, T, D>, mean: f64, f: impl Fn(&T) -> f64) -> f64 {
    let a = if by_column(&a) == Some(true) { a.reversed_axes() } else { a };
    let all: Vec<f64> = a.iter().map(|x| (f(x) - mean) * (f(x) - mean)).collect();
    (0.0 + pairwise(&all, &|x| *x)) / all.len() as f64
}

/// A real number cut off to a whole one, as x86 processors and NumPy do it.
pub fn whole(x: f64) -> i64 {
    if x >= -(2f64.powi(63)) && x < 2f64.powi(63) { x as i64 } else { i64::MIN }
}

pub fn sum_int<T, D: Dimension>(a: ArrayView<'_, T, D>, f: impl Fn(&T) -> i64) -> i64 {
    a.iter().fold(0i64, |sum, x| sum.wrapping_add(f(x)))
}

pub fn product<T, R, D: Dimension>(a: ArrayView<'_, T, D>, one: R, f: impl Fn(R, &T) -> R) -> R {
    a.iter().fold(one, f)
}

/// Numbers in the order that NumPy uses, where NaN wins every comparison.
pub trait Ordered: Copy + PartialOrd {
    fn is_nan(self) -> bool {
        false
    }
}
impl Ordered for i64 {}
impl Ordered for i32 {}
impl Ordered for bool {}
impl Ordered for f64 {
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}
impl Ordered for f32 {
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
}

pub fn smaller<T: Ordered>(a: T, b: T) -> T {
    if a.is_nan() || a <= b { a } else { b }
}

pub fn larger<T: Ordered>(a: T, b: T) -> T {
    if a.is_nan() || a >= b { a } else { b }
}

pub fn extreme<T: Ordered, D: Dimension>(
    a: ArrayView<'_, T, D>,
    name: &str,
    pick: impl Fn(T, T) -> T,
) -> Result<T, CoreError> {
    a.iter().copied().reduce(pick).ok_or_else(|| {
        CoreError::Value(format!(
            "zero-size array to reduction operation {name} which has no identity"
        ))
    })
}

/// Position of the first smallest or largest element.
pub fn arg_extreme<T: Ordered, D: Dimension>(
    a: ArrayView<'_, T, D>,
    name: &str,
    better: impl Fn(T, T) -> bool,
) -> Result<i64, CoreError> {
    let mut best: Option<(usize, T)> = None;
    for (i, x) in a.iter().copied().enumerate() {
        let replace = match best {
            None => true,
            Some((_, b)) => !b.is_nan() && (x.is_nan() || better(x, b)),
        };
        if replace {
            best = Some((i, x));
        }
    }
    best.map(|(i, _)| i as i64)
        .ok_or_else(|| CoreError::Value(format!("attempt to get {name} of an empty sequence")))
}

pub fn int_div(a: i64, b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    let q = a.wrapping_div(b);
    if a.wrapping_rem(b) != 0 && (a < 0) != (b < 0) { q - 1 } else { q }
}

pub fn int_mod(a: i64, b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { r + b } else { r }
}

macro_rules! real_division {
    ($t:ty, $div:ident, $rem:ident) => {
        pub fn $rem(a: $t, b: $t) -> $t {
            let r = a % b;
            if b == 0.0 {
                r
            } else if r != 0.0 {
                if (b < 0.0) != (r < 0.0) { r + b } else { r }
            } else {
                (0.0 as $t).copysign(b)
            }
        }

        pub fn $div(a: $t, b: $t) -> $t {
            if b == 0.0 {
                return a / b;
            }
            let r = a % b;
            let mut div = (a - r) / b;
            if r != 0.0 && (b < 0.0) != (r < 0.0) {
                div -= 1.0;
            }
            if div == 0.0 {
                return (0.0 as $t).copysign(a / b);
            }
            let floor = div.floor();
            if div - floor > 0.5 { floor + 1.0 } else { floor }
        }
    };
}
real_division!(f64, real_div, real_mod);
real_division!(f32, real_div32, real_mod32);

pub fn int_pow(mut base: i64, mut exp: i64) -> i64 {
    let mut out = 1i64;
    while exp > 0 {
        if exp & 1 == 1 {
            out = out.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exp >>= 1;
    }
    out
}

pub fn check_exponents<D: Dimension>(b: ArrayView<'_, i64, D>) -> Result<(), CoreError> {
    if b.iter().any(|x| *x < 0) {
        return Err(CoreError::Value(
            "Integers to negative integer powers are not allowed.".to_string(),
        ));
    }
    Ok(())
}

pub fn table<A: Copy>(rows: &[Vec<A>]) -> Result<Array<A, Ix2>, CoreError> {
    let width = rows.first().map_or(0, |r| r.len());
    if rows.is_empty() || rows.iter().any(|r| r.len() != width) {
        return Err(CoreError::Value(format!(
            "setting an array element with a sequence. The requested array has an inhomogeneous \
             shape after 1 dimensions. The detected shape was ({},) + inhomogeneous part.",
            rows.len()
        )));
    }
    build(ndarray::Dim((rows.len(), width)), rows.concat())
}

pub fn count(start: i64, stop: i64, step: i64) -> Result<Array<i64, Ix1>, CoreError> {
    if step == 0 {
        return Err(CoreError::ZeroDivision("division by zero".to_string()));
    }
    let (start, stop, step) = (start as i128, stop as i128, step as i128);
    let n = (stop - start + step - step.signum()) / step;
    check_shape::<i64>(&[usize::try_from(n.max(0)).unwrap_or(usize::MAX)])?;
    Ok((0..n.max(0)).map(|i| (start + i * step) as i64).collect())
}

/// Raise `MemoryError` before an array that is too large ends the process.
fn check_shape<A>(shape: &[usize]) -> Result<(), CoreError> {
    let filled = shape.iter().filter(|n| **n > 0).try_fold(size_of::<A>(), |all, n| all.checked_mul(*n));
    if filled.is_none_or(|bytes| bytes > isize::MAX as usize) {
        return Err(CoreError::Value(
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
             possible size."
                .to_string(),
        ));
    }
    py_check_memory(shape.iter().product(), size_of::<A>()).map_err(|_| {
        CoreError::Memory(format!("Unable to allocate an array with shape {}", shape_text(shape)))
    })
}

/// `np.full(shape, value)`.
pub fn full<A: Clone, D: Dimension>(shape: D, value: A) -> Result<Array<A, D>, CoreError> {
    check_shape::<A>(shape.slice())?;
    Ok(Array::from_elem(shape, value))
}

pub fn size(n: i64) -> Result<usize, CoreError> {
    usize::try_from(n)
        .map_err(|_| CoreError::Value("negative dimensions are not allowed".to_string()))
}

pub fn rows<A: Copy, D: Dimension>(a: ArrayView<'_, A, D>, n: i64, m: i64) -> Result<Array<A, Ix2>, CoreError> {
    let len = a.len();
    let fitting = match (n, m) {
        (-1, m) if m > 0 && len % m as usize == 0 => Some((len / m as usize, m as usize)),
        (n, -1) if n > 0 && len % n as usize == 0 => Some((n as usize, len / n as usize)),
        (n, m) if n >= 0 && m >= 0 && n.checked_mul(m) == Some(len as i64) => {
            Some((n as usize, m as usize))
        }
        _ => None,
    };
    let shape = fitting.ok_or_else(|| {
        CoreError::Value(format!("cannot reshape array of size {len} into shape ({n},{m})"))
    })?;
    build(ndarray::Dim(shape), a.iter().copied().collect())
}

pub fn flat<A: Copy, D: Dimension>(a: ArrayView<'_, A, D>) -> Array<A, Ix1> {
    a.iter().copied().collect()
}

/// `a.copy()`: always row by row.
pub fn copy<A: Copy, D: Dimension>(a: ArrayView<'_, A, D>) -> Result<Array<A, D>, CoreError> {
    build(a.raw_dim(), a.iter().copied().collect())
}

/// Refuse arrays with gaps for functions whose last digit depends on the layout.
pub fn solid<'a, A, D: Dimension>(a: ArrayView<'a, A, D>) -> Result<ArrayView<'a, A, D>, CoreError> {
    if a.is_standard_layout() || a.view().reversed_axes().is_standard_layout() {
        return Ok(a);
    }
    Err(CoreError::Limit(
        "this NumPy function needs a whole array; pass a .copy() of the part".to_string(),
    ))
}

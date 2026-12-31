//! Prebuilt safe Rust runtime helpers for py-rs compiled modules.
#![forbid(unsafe_code)]

/// Errors raised by compiled code.
///
/// `Limit` marks results CPython could represent but py-rs cannot (for example integers beyond
/// 64 bits). It surfaces as `OverflowError` and is never swallowed by a broad `except Exception`,
/// because CPython would not have raised there at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    ZeroDivision(String),
    Value(String),
    Overflow(String),
    Limit(String),
    Index(String),
    /// `KeyError` whose key is the string itself.
    Key(String),
    /// `KeyError` whose key is not a string; holds `repr(key)`.
    KeyRepr(String),
    Type(String),
    Runtime(String),
    Recursion(String),
    Assertion(String),
    NotImplemented(String),
    /// A plain `raise Exception(...)`, `LookupError` or `ArithmeticError`.
    Exception(String),
    Lookup(String),
    Arithmetic(String),
    Attribute(String),
    StopIteration(String),
    Memory(String),
    /// Ctrl-C or another signal. Like `Limit`, no `except` in compiled code sees it.
    Interrupt(String),
    /// An exception raised by Python code that compiled code called, such as `print`. The
    /// original exception object is kept aside and raised again at the boundary.
    Python(String),
    Custom(u32, String),
}

/// Functions return boxed errors, so that a result fits in registers.
impl From<Box<CoreError>> for CoreError {
    fn from(err: Box<CoreError>) -> Self {
        *err
    }
}

impl CoreError {
    /// Text of the error as `str(exc)` would show it in Python.
    pub fn message(&self) -> String {
        match self {
            CoreError::Key(m) => py_str_repr(m),
            CoreError::ZeroDivision(m)
            | CoreError::Value(m)
            | CoreError::Overflow(m)
            | CoreError::Limit(m)
            | CoreError::Index(m)
            | CoreError::KeyRepr(m)
            | CoreError::Type(m)
            | CoreError::Runtime(m)
            | CoreError::Recursion(m)
            | CoreError::Assertion(m)
            | CoreError::NotImplemented(m)
            | CoreError::Exception(m)
            | CoreError::Lookup(m)
            | CoreError::Arithmetic(m)
            | CoreError::Attribute(m)
            | CoreError::StopIteration(m)
            | CoreError::Memory(m)
            | CoreError::Interrupt(m)
            | CoreError::Python(m)
            | CoreError::Custom(_, m) => m.clone(),
        }
    }
}

/// Raise `MemoryError` for `count` items of `size` bytes that do not fit into memory. An allocation
/// that fails later on would end the process.
#[inline]
pub fn py_check_memory(count: usize, size: usize) -> Result<(), CoreError> {
    const SMALL: usize = 1 << 24;
    match count.checked_mul(size) {
        Some(bytes) if bytes <= SMALL => Ok(()),
        bytes => py_try_memory(bytes),
    }
}

#[cold]
#[inline(never)]
fn py_try_memory(bytes: Option<usize>) -> Result<(), CoreError> {
    let mut probe: Vec<u8> = Vec::new();
    let fits = bytes.is_some_and(|n| probe.try_reserve_exact(n).is_ok());
    // Without this the compiler may drop the unused allocation and assume that it worked.
    std::hint::black_box(&mut probe);
    if fits {
        Ok(())
    } else {
        Err(CoreError::Memory(String::new()))
    }
}

/// The minor version of the running Python, whose wording of errors is used.
static PYTHON_MINOR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(12);

pub fn set_python_version(minor: u8) {
    PYTHON_MINOR.store(minor, std::sync::atomic::Ordering::Relaxed);
}

#[cold]
fn python_minor() -> u8 {
    PYTHON_MINOR.load(std::sync::atomic::Ordering::Relaxed)
}

/// CPython 3.14 has the same message for every kind of division.
#[cold]
fn division_by_zero(before_3_14: &str) -> Box<CoreError> {
    let text = match python_minor() {
        ..14 => before_3_14,
        _ => "division by zero",
    };
    Box::new(CoreError::ZeroDivision(text.to_string()))
}

/// `expected` is how CPython 3.14 describes the values that a math function accepts.
#[cold]
fn math_domain_error(expected: &str, x: f64) -> CoreError {
    if expected.is_empty() || python_minor() < 14 {
        return CoreError::Value("math domain error".to_string());
    }
    CoreError::Value(format!("expected {expected}, got {}", py_float_str(x)))
}

#[cold]
fn float_to_int_error(x: f64) -> CoreError {
    if x.is_infinite() {
        CoreError::Overflow("cannot convert float infinity to integer".to_string())
    } else {
        CoreError::Limit("float value does not fit in a 64-bit integer".to_string())
    }
}

#[inline]
pub fn py_floor_div_i64(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    if b == 0 {
        return Err(division_by_zero("integer division or modulo by zero"));
    }
    if a == i64::MIN && b == -1 {
        return Err(Box::new(CoreError::Limit(
            "integer overflow in floor division".to_string(),
        )));
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) {
        Ok(q - 1)
    } else {
        Ok(q)
    }
}

#[inline]
pub fn py_mod_i64(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    if b == 0 {
        return Err(division_by_zero("integer modulo by zero"));
    }
    if a == i64::MIN && b == -1 {
        return Ok(0);
    }
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) {
        Ok(r + b)
    } else {
        Ok(r)
    }
}

#[inline]
pub fn py_rshift_i64(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    if b < 0 {
        return Err(Box::new(CoreError::Value(
            "negative shift count".to_string(),
        )));
    }
    if b >= 64 {
        return Ok(if a < 0 { -1 } else { 0 });
    }
    Ok(a >> (b as u32))
}

#[inline]
pub fn py_abs_i64(a: i64) -> Result<i64, Box<CoreError>> {
    a.checked_abs()
        .ok_or_else(|| Box::new(CoreError::Limit("integer overflow in abs()".to_string())))
}

#[cold]
#[inline(never)]
fn py_too_large(operation: &str) -> Box<CoreError> {
    Box::new(CoreError::Limit(format!("integer overflow in {operation}")))
}

#[cold]
#[inline(never)]
fn py_bad_index(what: &str) -> Box<CoreError> {
    Box::new(CoreError::Index(format!("{what} index out of range")))
}

#[inline]
pub fn py_checked_add(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    match a.checked_add(b) {
        Some(v) => Ok(v),
        None => Err(py_too_large("addition")),
    }
}

#[inline]
pub fn py_checked_sub(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    match a.checked_sub(b) {
        Some(v) => Ok(v),
        None => Err(py_too_large("subtraction")),
    }
}

#[inline]
pub fn py_checked_mul(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    match a.checked_mul(b) {
        Some(v) => Ok(v),
        None => Err(py_too_large("multiplication")),
    }
}

#[inline]
pub fn py_checked_neg(a: i64) -> Result<i64, Box<CoreError>> {
    a.checked_neg()
        .ok_or_else(|| Box::new(CoreError::Limit("integer overflow in negation".to_string())))
}

#[inline]
pub fn py_list_get<T: Clone>(xs: &[T], idx: i64) -> Result<T, Box<CoreError>> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    match xs.get(norm as usize) {
        Some(x) => Ok(x.clone()),
        None => Err(py_bad_index("list")),
    }
}

#[inline]
pub fn py_list_get_ref<T>(xs: &[T], idx: i64) -> Result<&T, Box<CoreError>> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    match xs.get(norm as usize) {
        Some(x) => Ok(x),
        None => Err(py_bad_index("list")),
    }
}

/// The first `to + far` elements of a list, if there are that many. A loop that ends there needs
/// no more checks.
#[inline]
pub fn py_row<T>(xs: Option<&Vec<T>>, to: i64, far: i64) -> Option<&[T]> {
    xs?.get(..usize::try_from(to.checked_add(far)?).ok()?)
}

#[inline]
pub fn py_row_mut<T>(xs: Option<&mut Vec<T>>, to: i64, far: i64) -> Option<&mut [T]> {
    xs?.get_mut(..usize::try_from(to.checked_add(far)?).ok()?)
}

#[inline]
pub fn py_row_at<T>(rows: Option<&Vec<T>>, idx: i64) -> Option<&T> {
    let rows = rows?;
    rows.get(if idx < 0 {
        idx + rows.len() as i64
    } else {
        idx
    } as usize)
}

#[inline]
pub fn py_row_at_mut<T>(rows: Option<&mut Vec<T>>, idx: i64) -> Option<&mut T> {
    let rows = rows?;
    let at = if idx < 0 {
        idx + rows.len() as i64
    } else {
        idx
    };
    rows.get_mut(at as usize)
}

#[inline]
pub fn py_tuple_get_ref<T>(xs: &[T], idx: i64) -> Result<&T, Box<CoreError>> {
    py_list_get_ref(xs, idx)
        .map_err(|_| Box::new(CoreError::Index("tuple index out of range".to_string())))
}

#[inline]
pub fn py_tuple_get<T: Clone>(xs: &[T], idx: i64) -> Result<T, Box<CoreError>> {
    py_tuple_get_ref(xs, idx).cloned()
}

#[inline]
pub fn py_list_get_mut<T>(xs: &mut [T], idx: i64) -> Result<&mut T, Box<CoreError>> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(Box::new(CoreError::Index(
            "list index out of range".to_string(),
        )));
    }
    Ok(&mut xs[norm as usize])
}

/// The position of an element of a list with `len` elements, counted from the start.
#[inline]
pub fn py_position(len: usize, idx: i64) -> Result<i64, CoreError> {
    let norm = if idx < 0 { idx + len as i64 } else { idx };
    if norm < 0 || norm >= len as i64 {
        return Err(CoreError::Index("list index out of range".to_string()));
    }
    Ok(norm)
}

#[inline]
fn moved_entry() -> CoreError {
    CoreError::Runtime("dictionary changed during iteration".to_string())
}

/// The value at a position of a dict.
/// A dict: keeps the order of insertion. The hash has a random seed for each process, like the
/// hash of `str` in CPython, but is several times faster than the default one of Rust.
pub type PyDictMap<K, V> = indexmap::IndexMap<K, V, foldhash::fast::RandomState>;

#[inline]
pub fn py_dict_at<K, V>(d: &PyDictMap<K, V>, at: i64) -> Result<&V, CoreError> {
    d.get_index(at as usize)
        .map(|e| e.1)
        .ok_or_else(moved_entry)
}

#[inline]
pub fn py_dict_at_mut<K, V>(d: &mut PyDictMap<K, V>, at: i64) -> Result<&mut V, CoreError> {
    d.get_index_mut(at as usize)
        .map(|e| e.1)
        .ok_or_else(moved_entry)
}

#[inline]
pub fn py_dict_key_at<K, V>(d: &PyDictMap<K, V>, at: i64) -> Result<&K, CoreError> {
    d.get_index(at as usize)
        .map(|e| e.0)
        .ok_or_else(moved_entry)
}

#[inline]
pub fn py_list_set<T>(xs: &mut [T], idx: i64, val: T) -> Result<(), Box<CoreError>> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    match xs.get_mut(norm as usize) {
        Some(x) => {
            *x = val;
            Ok(())
        }
        None => Err(py_bad_index("list assignment")),
    }
}

#[inline]
pub fn py_list_swap<T>(xs: &mut [T], i: i64, j: i64) -> Result<(), Box<CoreError>> {
    let len = xs.len() as i64;
    let a = if i < 0 { i + len } else { i };
    let b = if j < 0 { j + len } else { j };
    if a < 0 || a >= len || b < 0 || b >= len {
        return Err(Box::new(CoreError::Index(
            "list index out of range".to_string(),
        )));
    }
    xs.swap(a as usize, b as usize);
    Ok(())
}

#[inline]
pub fn py_list_pop<T>(xs: &mut Vec<T>) -> Result<T, CoreError> {
    xs.pop()
        .ok_or_else(|| CoreError::Index("pop from empty list".to_string()))
}

#[inline]
pub fn py_list_pop_at<T>(xs: &mut Vec<T>, idx: i64) -> Result<T, CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        let reason = if xs.is_empty() {
            "pop from empty list"
        } else {
            "pop index out of range"
        };
        return Err(CoreError::Index(reason.to_string()));
    }
    Ok(xs.remove(norm as usize))
}

/// `del xs[idx]`.
#[inline]
pub fn py_list_del<T>(xs: &mut Vec<T>, idx: i64) -> Result<(), CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index(
            "list assignment index out of range".to_string(),
        ));
    }
    xs.remove(norm as usize);
    Ok(())
}

#[inline]
pub fn py_list_insert<T>(xs: &mut Vec<T>, idx: i64, val: T) {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    let pos = if norm <= 0 {
        0
    } else if norm >= len {
        xs.len()
    } else {
        norm as usize
    };
    xs.insert(pos, val);
}

/// Position of `val` in `xs[start:stop]`, counted from the start of `xs`.
#[inline]
pub fn py_list_index<T: PartialEq>(
    xs: &[T],
    val: &T,
    start: i64,
    stop: Option<i64>,
) -> Option<i64> {
    let len = xs.len() as i64;
    let clamp = |i: i64| if i < 0 { (i + len).max(0) } else { i.min(len) };
    let (from, to) = (clamp(start), clamp(stop.unwrap_or(len)));
    (from..to).find(|&i| xs[i as usize] == *val)
}

#[inline]
pub fn py_list_slice<T: Clone>(xs: &[T], start: Option<i64>, stop: Option<i64>) -> Vec<T> {
    let len = xs.len() as i64;
    let clamp = |v: i64| -> usize {
        let norm = if v < 0 { v + len } else { v };
        if norm < 0 {
            0
        } else if norm > len {
            len as usize
        } else {
            norm as usize
        }
    };
    let lo = start.map(clamp).unwrap_or(0);
    let hi = stop.map(clamp).unwrap_or(xs.len());
    if lo >= hi {
        Vec::new()
    } else {
        xs[lo..hi].to_vec()
    }
}

#[inline]
pub fn py_float_to_i64(x: f64) -> Result<i64, CoreError> {
    if x.is_nan() {
        return Err(CoreError::Value(
            "cannot convert float NaN to integer".to_string(),
        ));
    }
    if x.is_infinite() || x < (i64::MIN as f64) || x >= (i64::MAX as f64) {
        return Err(float_to_int_error(x));
    }
    Ok(x as i64)
}

#[inline]
pub fn py_math_floor(x: f64) -> Result<i64, CoreError> {
    if x.is_nan() {
        return Err(CoreError::Value(
            "cannot convert float NaN to integer".to_string(),
        ));
    }
    let f = x.floor();
    if f.is_infinite() || f < (i64::MIN as f64) || f >= (i64::MAX as f64) {
        return Err(float_to_int_error(f));
    }
    Ok(f as i64)
}

#[inline]
pub fn py_math_ceil(x: f64) -> Result<i64, CoreError> {
    if x.is_nan() {
        return Err(CoreError::Value(
            "cannot convert float NaN to integer".to_string(),
        ));
    }
    let c = x.ceil();
    if c.is_infinite() || c < (i64::MIN as f64) || c >= (i64::MAX as f64) {
        return Err(float_to_int_error(c));
    }
    Ok(c as i64)
}

#[inline]
pub fn py_round_i64(x: f64) -> Result<i64, CoreError> {
    if x.is_nan() {
        return Err(CoreError::Value(
            "cannot convert float NaN to integer".to_string(),
        ));
    }
    let r = x.round_ties_even();
    if r.is_infinite() || r < (i64::MIN as f64) || r >= (i64::MAX as f64) {
        return Err(float_to_int_error(r));
    }
    Ok(r as i64)
}

#[inline]
pub fn py_divmod_i64(a: i64, b: i64) -> Result<(i64, i64), CoreError> {
    if b == 0 {
        return Err(*division_by_zero("integer division or modulo by zero"));
    }
    if a == i64::MIN && b == -1 {
        return Err(CoreError::Limit("integer overflow in divmod".to_string()));
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) {
        Ok((q - 1, r + b))
    } else {
        Ok((q, r))
    }
}

#[inline]
pub fn py_pow_mod_i64(base: i64, exp: i64, modulus: i64) -> Result<i64, CoreError> {
    if modulus == 0 {
        return Err(CoreError::Value(
            "pow() 3rd argument cannot be 0".to_string(),
        ));
    }
    let m = modulus as i128;
    let mut result: i128 = 1 % m;
    let mut b: i128 = (base as i128).rem_euclid(m.abs());
    if exp < 0 {
        // The inverse of `b`, by the extended Euclidean algorithm.
        let (mut r0, mut r1, mut s0, mut s1) = (m.abs(), b, 0_i128, 1_i128);
        while r1 != 0 {
            let q = r0 / r1;
            (r0, r1) = (r1, r0 - q * r1);
            (s0, s1) = (s1, s0 - q * s1);
        }
        if r0 != 1 {
            return Err(CoreError::Value(
                "base is not invertible for the given modulus".to_string(),
            ));
        }
        b = s0.rem_euclid(m.abs());
    }
    let mut e = exp.unsigned_abs();
    while e > 0 {
        if (e & 1) == 1 {
            result = (result * b).rem_euclid(m.abs());
        }
        b = (b * b).rem_euclid(m.abs());
        e >>= 1;
    }
    if m < 0 && result > 0 {
        result += m;
    }
    Ok(result as i64)
}

#[inline]
#[inline]
pub fn py_str_char(s: &str, idx: i64) -> Result<char, CoreError> {
    if s.is_ascii() {
        let b = s.as_bytes();
        let len = b.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("string index out of range".to_string()));
        }
        return Ok(b[norm as usize] as char);
    }
    let len = s.chars().count() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("string index out of range".to_string()));
    }
    Ok(s.chars().nth(norm as usize).unwrap())
}

#[inline]
pub fn py_str_row(s: &str, stop: i64, high: i64) -> Option<&[u8]> {
    if !s.is_ascii() {
        return None;
    }
    let end = stop.checked_add(high)?;
    if end >= 0 && (end as usize) <= s.len() {
        Some(s.as_bytes())
    } else {
        None
    }
}

#[inline]
pub fn py_str_get(s: &str, idx: i64) -> Result<String, CoreError> {
    Ok(py_str_char(s, idx)?.to_string())
}

#[inline]
pub fn py_str_slice(s: &str, start: Option<i64>, stop: Option<i64>) -> String {
    if s.is_ascii() {
        let len = s.len() as i64;
        let clamp = |v: i64| -> usize {
            let norm = if v < 0 { v + len } else { v };
            if norm < 0 {
                0
            } else if norm > len {
                len as usize
            } else {
                norm as usize
            }
        };
        let lo = start.map(clamp).unwrap_or(0);
        let hi = stop.map(clamp).unwrap_or(s.len());
        return if lo >= hi {
            String::new()
        } else {
            s[lo..hi].to_string()
        };
    }
    let len = s.chars().count() as i64;
    let clamp = |v: i64| -> usize {
        let norm = if v < 0 { v + len } else { v };
        if norm < 0 {
            0
        } else if norm > len {
            len as usize
        } else {
            norm as usize
        }
    };
    let lo = start.map(clamp).unwrap_or(0);
    let hi = stop.map(clamp).unwrap_or(len as usize);
    if lo >= hi {
        String::new()
    } else {
        s.chars().skip(lo).take(hi - lo).collect()
    }
}

/// Where the characters of a text start, found once and then used by a whole loop over the text.
///
/// It does not hold the text: every call must get the same one.
pub struct PyText {
    len: usize,
    /// The start of every eighth character, if not every character is one byte.
    starts: Option<Vec<usize>>,
}

impl PyText {
    const STEP: usize = 8;

    #[inline]
    pub fn new(s: &str) -> Self {
        if s.is_ascii() {
            return Self {
                len: s.len(),
                starts: None,
            };
        }
        Self::measure(s)
    }

    #[cold]
    #[inline(never)]
    fn measure(s: &str) -> Self {
        let mut len = 0_usize;
        let mut starts = Vec::with_capacity(s.len() / Self::STEP + 1);
        for (at, _) in s.char_indices() {
            if len.is_multiple_of(Self::STEP) {
                starts.push(at);
            }
            len += 1;
        }
        Self {
            len,
            starts: Some(starts),
        }
    }

    /// The byte where character `at` starts, or the end of the text.
    #[inline]
    fn byte_at(s: &str, starts: &[usize], at: usize) -> usize {
        let Some(&known) = starts.get(at / Self::STEP) else {
            return s.len();
        };
        let near = &s[known..];
        near.char_indices()
            .nth(at % Self::STEP)
            .map_or(s.len(), |(i, _)| known + i)
    }

    #[inline]
    pub fn size(&self) -> i64 {
        self.len as i64
    }

    /// The character at a position.
    #[inline]
    pub fn at(&self, s: &str, idx: i64) -> Result<char, Box<CoreError>> {
        let norm = if idx < 0 { idx + self.len as i64 } else { idx } as usize;
        let found = match &self.starts {
            None => s.as_bytes().get(norm).map(|&byte| byte as char),
            Some(starts) if norm < self.len => s[Self::byte_at(s, starts, norm)..].chars().next(),
            Some(_) => None,
        };
        match found {
            Some(c) => Ok(c),
            None => Err(py_bad_index("string")),
        }
    }

    /// The first `to + far` characters as bytes, if there are that many and all are ASCII.
    #[inline]
    pub fn row<'s>(&self, s: &'s str, to: i64, far: i64) -> Option<&'s [u8]> {
        if self.starts.is_some() {
            return None;
        }
        s.as_bytes()
            .get(..usize::try_from(to.checked_add(far)?).ok()?)
    }

    #[inline]
    pub fn slice<'s>(&self, s: &'s str, start: Option<i64>, stop: Option<i64>) -> &'s str {
        let len = self.len as i64;
        let clamp = |v: i64| (if v < 0 { v + len } else { v }).clamp(0, len) as usize;
        let lo = start.map_or(0, clamp);
        let hi = stop.map_or(self.len, clamp);
        if lo >= hi {
            return "";
        }
        match &self.starts {
            None => &s[lo..hi],
            Some(starts) => &s[Self::byte_at(s, starts, lo)..Self::byte_at(s, starts, hi)],
        }
    }
}

#[inline]
pub fn py_char_isdigit(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    py_str_isdigit(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_char_isdecimal(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    py_str_isdecimal(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_char_isnumeric(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    py_str_isnumeric(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_char_isalpha(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    py_str_isalpha(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_char_isalnum(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    py_str_isalnum(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_char_islower(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_lowercase();
    }
    py_str_islower(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_char_isupper(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_uppercase();
    }
    py_str_isupper(c.encode_utf8(&mut [0; 4]))
}

#[inline]
pub fn py_str_split(s: &str, sep: &str) -> Result<Vec<String>, CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    Ok(s.split(sep).map(|part| part.to_string()).collect())
}

#[inline]
pub fn py_str_find(s: &str, sub: &str) -> i64 {
    match s.find(sub) {
        Some(byte_idx) => s[..byte_idx].chars().count() as i64,
        None => -1,
    }
}

#[inline]
pub fn py_str_zfill(s: &str, width: i64) -> Result<String, CoreError> {
    let len = s.chars().count() as i64;
    if width <= len {
        return Ok(s.to_string());
    }
    let pad = (width - len) as usize;
    py_check_memory(pad, 1)?;
    Ok(if let Some(rest) = s.strip_prefix('-') {
        format!("-{}{rest}", "0".repeat(pad))
    } else if let Some(rest) = s.strip_prefix('+') {
        format!("+{}{rest}", "0".repeat(pad))
    } else {
        format!("{}{s}", "0".repeat(pad))
    })
}

#[inline]
pub fn py_str_ljust(s: &str, width: i64) -> Result<String, CoreError> {
    let len = s.chars().count() as i64;
    if width <= len {
        return Ok(s.to_string());
    }
    let pad = (width - len) as usize;
    py_check_memory(pad, 1)?;
    Ok(format!("{s}{}", " ".repeat(pad)))
}

#[inline]
pub fn py_str_rjust(s: &str, width: i64) -> Result<String, CoreError> {
    let len = s.chars().count() as i64;
    if width <= len {
        return Ok(s.to_string());
    }
    let pad = (width - len) as usize;
    py_check_memory(pad, 1)?;
    Ok(format!("{}{s}", " ".repeat(pad)))
}

#[inline]
pub fn py_str_partition(s: &str, sep: &str) -> Result<(String, String, String), CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    match s.find(sep) {
        Some(idx) => Ok((
            s[..idx].to_string(),
            sep.to_string(),
            s[idx + sep.len()..].to_string(),
        )),
        None => Ok((s.to_string(), String::new(), String::new())),
    }
}

#[inline]
pub fn py_str_splitlines(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        let is_break = matches!(
            ch,
            '\n' | '\r'
                | '\x0b'
                | '\x0c'
                | '\x1c'
                | '\x1d'
                | '\x1e'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            out.push(s[start..idx].to_string());
            if ch == '\r'
                && let Some(&(_, '\n')) = chars.peek()
            {
                let (next_idx, next_ch) = chars.next().unwrap();
                start = next_idx + next_ch.len_utf8();
                continue;
            }
            start = idx + ch.len_utf8();
        }
    }
    if start < s.len() {
        out.push(s[start..].to_string());
    }
    out
}

fn _norm_slice_bounds(
    len: i64,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> Result<(i64, i64, i64), CoreError> {
    if step == 0 {
        return Err(CoreError::Value("slice step cannot be zero".to_string()));
    }
    let (def_start, def_stop, min_b, max_b) = if step > 0 {
        (0, len, 0, len)
    } else {
        (len - 1, -1, -1, len - 1)
    };
    let clamp = |v: i64| -> i64 {
        let n = if v < 0 { v + len } else { v };
        n.clamp(min_b, max_b)
    };
    Ok((
        start.map(clamp).unwrap_or(def_start),
        stop.map(clamp).unwrap_or(def_stop),
        step,
    ))
}

#[inline]
pub fn py_list_slice_step<T: Clone>(
    xs: &[T],
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> Result<Vec<T>, CoreError> {
    let (lo, hi, st) = _norm_slice_bounds(xs.len() as i64, start, stop, step)?;
    let mut out = Vec::new();
    let mut i = lo;
    if st > 0 {
        while i < hi {
            out.push(xs[i as usize].clone());
            match i.checked_add(st) {
                Some(n) => i = n,
                None => break,
            }
        }
    } else {
        while i > hi {
            out.push(xs[i as usize].clone());
            match i.checked_add(st) {
                Some(n) => i = n,
                None => break,
            }
        }
    }
    Ok(out)
}

#[inline]
pub fn py_str_slice_step(
    s: &str,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> Result<String, CoreError> {
    let chars: Vec<char> = s.chars().collect();
    let (lo, hi, st) = _norm_slice_bounds(chars.len() as i64, start, stop, step)?;
    let mut out = String::new();
    let mut i = lo;
    if st > 0 {
        while i < hi {
            out.push(chars[i as usize]);
            match i.checked_add(st) {
                Some(n) => i = n,
                None => break,
            }
        }
    } else {
        while i > hi {
            out.push(chars[i as usize]);
            match i.checked_add(st) {
                Some(n) => i = n,
                None => break,
            }
        }
    }
    Ok(out)
}

#[inline]
pub fn py_list_remove<T: PartialEq>(xs: &mut Vec<T>, val: &T) -> Result<(), CoreError> {
    match xs.iter().position(|x| x == val) {
        Some(idx) => {
            xs.remove(idx);
            Ok(())
        }
        None => Err(CoreError::Value(
            "list.remove(x): x not in list".to_string(),
        )),
    }
}

#[inline]
pub fn py_list_repeat<T: Clone>(xs: &[T], n: i64) -> Result<Vec<T>, CoreError> {
    if n <= 0 || xs.is_empty() {
        return Ok(Vec::new());
    }
    let count = n as usize;
    let total = xs.len().saturating_mul(count);
    py_check_memory(total, size_of::<T>())?;
    if let [x] = xs {
        return Ok(vec![x.clone(); count]);
    }
    let mut out = Vec::with_capacity(total);
    for _ in 0..count {
        out.extend_from_slice(xs);
    }
    Ok(out)
}

#[inline]
pub fn py_str_repeat(s: &str, n: i64) -> Result<String, CoreError> {
    if n <= 0 || s.is_empty() {
        return Ok(String::new());
    }
    if n > i64::MAX / s.chars().count() as i64 {
        return Err(CoreError::Overflow(
            "repeated string is too long".to_string(),
        ));
    }
    py_check_memory(n as usize, s.len())?;
    Ok(s.repeat(n as usize))
}

/// `sep.join(parts)`.
#[inline]
pub fn py_str_join(sep: &str, parts: &[String]) -> Result<String, CoreError> {
    py_check_memory(parts.len(), sep.len())?;
    Ok(parts.join(sep))
}

/// `s.replace(old, new)`.
#[inline]
pub fn py_str_replace(s: &str, old: &str, new: &str) -> Result<String, CoreError> {
    py_check_replace(s, old, new, usize::MAX)?;
    Ok(s.replace(old, new))
}

#[inline]
fn py_check_replace(s: &str, old: &str, new: &str, limit: usize) -> Result<(), CoreError> {
    let most = (s.len() / old.len().max(1) + 1).min(limit);
    if most.saturating_mul(new.len()) <= 1 << 24 {
        return Ok(());
    }
    py_check_memory(s.matches(old).take(limit).count(), new.len())
}

#[inline]
pub fn py_chr(code: i64) -> Result<String, CoreError> {
    if !(0..=0x10_FFFF).contains(&code) {
        return Err(CoreError::Value(
            "chr() arg not in range(0x110000)".to_string(),
        ));
    }
    char::from_u32(code as u32)
        .map(|c| c.to_string())
        .ok_or_else(|| CoreError::Value("chr() arg is a surrogate code point".to_string()))
}

#[inline]
pub fn py_ord(s: &str) -> Result<i64, CoreError> {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c as i64),
        _ => Err(CoreError::Type(format!(
            "ord() expected a character, but string of length {} found",
            s.chars().count()
        ))),
    }
}

#[inline]
pub fn py_hex(n: i64) -> String {
    if n < 0 {
        format!("-0x{:x}", n.unsigned_abs())
    } else {
        format!("0x{n:x}")
    }
}

#[inline]
pub fn py_oct(n: i64) -> String {
    if n < 0 {
        format!("-0o{:o}", n.unsigned_abs())
    } else {
        format!("0o{n:o}")
    }
}

#[inline]
pub fn py_bin(n: i64) -> String {
    if n < 0 {
        format!("-0b{:b}", n.unsigned_abs())
    } else {
        format!("0b{n:b}")
    }
}

#[inline]
pub fn py_int_bit_length(n: i64) -> i64 {
    if n == 0 {
        0
    } else {
        (64 - n.unsigned_abs().leading_zeros()) as i64
    }
}

#[inline]
pub fn py_int_bit_count(n: i64) -> i64 {
    n.unsigned_abs().count_ones() as i64
}

#[inline]
pub fn py_str_capitalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    if let Some(first) = chars.next() {
        push_title(&mut out, first);
    }
    // Lowercase in the context of the whole string: a final sigma depends on what precedes it.
    let tail = s.to_lowercase();
    let skip = s.chars().next().map_or(0, |c| c.to_lowercase().count());
    out.extend(tail.chars().skip(skip));
    out
}

#[inline]
pub fn py_str_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    let mut sigmas = lower_sigmas(s);
    for c in s.chars() {
        let sigma = if matches!(c, 'Σ' | 'σ' | 'ς') {
            sigmas.next()
        } else {
            None
        };
        if prev_cased {
            match sigma {
                Some(form) => out.push(form),
                None => out.extend(c.to_lowercase()),
            }
        } else {
            push_title(&mut out, c);
        }
        prev_cased = c.is_lowercase() || c.is_uppercase() || is_titlecase(c);
    }
    out
}

#[inline]
pub fn py_str_swapcase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut sigmas = lower_sigmas(s);
    for c in s.chars() {
        let sigma = if matches!(c, 'Σ' | 'σ' | 'ς') {
            sigmas.next()
        } else {
            None
        };
        if c.is_lowercase() {
            out.extend(c.to_uppercase());
        } else if c.is_uppercase() {
            match sigma {
                Some(form) => out.push(form),
                None => out.extend(c.to_lowercase()),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[inline]
pub fn py_str_rfind(s: &str, sub: &str) -> i64 {
    match s.rfind(sub) {
        Some(byte_idx) => s[..byte_idx].chars().count() as i64,
        None => -1,
    }
}

#[inline]
pub fn py_str_index(s: &str, sub: &str) -> Result<i64, CoreError> {
    let idx = py_str_find(s, sub);
    if idx < 0 {
        Err(CoreError::Value("substring not found".to_string()))
    } else {
        Ok(idx)
    }
}

#[inline]
pub fn py_str_rindex(s: &str, sub: &str) -> Result<i64, CoreError> {
    let idx = py_str_rfind(s, sub);
    if idx < 0 {
        Err(CoreError::Value("substring not found".to_string()))
    } else {
        Ok(idx)
    }
}

#[inline]
pub fn py_str_rpartition(s: &str, sep: &str) -> Result<(String, String, String), CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    match s.rfind(sep) {
        Some(idx) => Ok((
            s[..idx].to_string(),
            sep.to_string(),
            s[idx + sep.len()..].to_string(),
        )),
        None => Ok((String::new(), String::new(), s.to_string())),
    }
}

#[inline]
pub fn py_str_rsplit(s: &str, sep: &str) -> Result<Vec<String>, CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    let mut parts: Vec<String> = s.rsplit(sep).map(|p| p.to_string()).collect();
    parts.reverse();
    Ok(parts)
}

#[inline]
pub fn py_arr_dim(n: i64) -> Result<usize, CoreError> {
    if n < 0 {
        return Err(CoreError::Value(
            "negative dimensions are not allowed".to_string(),
        ));
    }
    Ok(n as usize)
}

pub struct PyRange {
    current: i64,
    stop: i64,
    step: i64,
    done: bool,
}

impl PyRange {
    #[inline]
    pub fn new(start: i64, stop: i64, step: i64) -> Result<Self, CoreError> {
        if step == 0 {
            return Err(CoreError::Value(
                "range() arg 3 must not be zero".to_string(),
            ));
        }
        Ok(Self {
            current: start,
            stop,
            step,
            done: false,
        })
    }
}

/// `list(items)`, where `items` can be a range that is far too long.
#[inline]
pub fn py_collect<T>(items: impl Iterator<Item = T>) -> Result<Vec<T>, CoreError> {
    py_check_memory(items.size_hint().0, size_of::<T>())?;
    Ok(items.collect())
}

impl Iterator for PyRange {
    type Item = i64;

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (low, high) = if self.step > 0 {
            (self.current, self.stop)
        } else {
            (self.stop, self.current)
        };
        if self.done || low >= high {
            return (0, Some(0));
        }
        let left = high.abs_diff(low).div_ceil(self.step.unsigned_abs());
        usize::try_from(left).map_or((usize::MAX, None), |n| (n, Some(n)))
    }

    #[inline]
    fn next(&mut self) -> Option<i64> {
        if self.done {
            return None;
        }
        if (self.step > 0 && self.current < self.stop)
            || (self.step < 0 && self.current > self.stop)
        {
            let val = self.current;
            match self.current.checked_add(self.step) {
                Some(next_val) => self.current = next_val,
                None => self.done = true,
            }
            Some(val)
        } else {
            self.done = true;
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Integer arithmetic
// ---------------------------------------------------------------------------

#[inline]
pub fn py_pow_i64(base: i64, exp: i64) -> Result<i64, CoreError> {
    if exp < 0 {
        return Err(CoreError::Limit(
            "a negative power of an int is a float: write float(x) ** y in py-rs".to_string(),
        ));
    }
    match base {
        0 => return Ok(if exp == 0 { 1 } else { 0 }),
        1 => return Ok(1),
        -1 => return Ok(if exp % 2 == 0 { 1 } else { -1 }),
        _ => {}
    }
    u32::try_from(exp)
        .ok()
        .and_then(|e| base.checked_pow(e))
        .ok_or_else(|| CoreError::Limit("integer overflow in exponentiation".to_string()))
}

#[inline]
pub fn py_lshift_i64(a: i64, b: i64) -> Result<i64, Box<CoreError>> {
    if b < 0 {
        return Err(Box::new(CoreError::Value(
            "negative shift count".to_string(),
        )));
    }
    if a == 0 {
        return Ok(0);
    }
    if b < 64 {
        let shifted = a << b;
        // Accept only when no significant bits were lost.
        if shifted >> b == a {
            return Ok(shifted);
        }
    }
    Err(Box::new(CoreError::Limit(
        "integer overflow in left shift".to_string(),
    )))
}

/// Correctly rounded `int / int`, matching CPython for operands beyond 2**53.
#[inline]
pub fn py_div_i64(a: i64, b: i64) -> Result<f64, Box<CoreError>> {
    const EXACT: u64 = 1 << 53;
    if b == 0 {
        return Err(Box::new(CoreError::ZeroDivision(
            "division by zero".to_string(),
        )));
    }
    if a.unsigned_abs() <= EXACT && b.unsigned_abs() <= EXACT {
        return Ok(a as f64 / b as f64);
    }
    if a == 0 {
        return Ok(0.0);
    }
    let (num, den) = (a.unsigned_abs() as u128, b.unsigned_abs() as u128);
    let shift = num.leading_zeros();
    let scaled = num << shift;
    let quotient = (scaled / den) | u128::from(!scaled.is_multiple_of(den));
    let magnitude = quotient as f64 * 2_f64.powi(-(shift as i32));
    Ok(if (a < 0) != (b < 0) {
        -magnitude
    } else {
        magnitude
    })
}

/// Exact ordering between an `int` and a `float` (no precision loss above 2**53).
#[inline]
pub fn py_cmp_i64_f64(a: i64, b: f64) -> Option<std::cmp::Ordering> {
    let approx = a as f64;
    if approx != b || a.unsigned_abs() <= 1 << 53 {
        return approx.partial_cmp(&b);
    }
    // `b` equals the rounded `a`, so it is integral and within i128.
    Some((a as i128).cmp(&(b as i128)))
}

#[inline]
pub fn py_round_int_ndigits(x: i64, ndigits: i64) -> Result<i64, CoreError> {
    if ndigits >= 0 {
        return Ok(x);
    }
    if ndigits < -19 {
        return Ok(0);
    }
    let unit = 10_i128.pow(ndigits.unsigned_abs() as u32);
    let value = x as i128;
    let (mut q, r) = (value.div_euclid(unit), value.rem_euclid(unit));
    if r * 2 > unit || (r * 2 == unit && q % 2 != 0) {
        q += 1;
    }
    i64::try_from(q * unit).map_err(|_| CoreError::Limit("integer overflow in round()".to_string()))
}

#[inline]
pub fn py_gcd(a: i64, b: i64) -> Result<i64, CoreError> {
    let (mut x, mut y) = (a.unsigned_abs(), b.unsigned_abs());
    while y != 0 {
        (x, y) = (y, x % y);
    }
    i64::try_from(x).map_err(|_| CoreError::Limit("integer overflow in gcd()".to_string()))
}

#[inline]
pub fn py_lcm(a: i64, b: i64) -> Result<i64, CoreError> {
    if a == 0 || b == 0 {
        return Ok(0);
    }
    (a / py_gcd(a, b)?)
        .checked_mul(b)
        .and_then(i64::checked_abs)
        .ok_or_else(|| CoreError::Limit("integer overflow in lcm()".to_string()))
}

#[inline]
pub fn py_isqrt(n: i64) -> Result<i64, CoreError> {
    if n < 0 {
        return Err(CoreError::Value(
            "isqrt() argument must be nonnegative".to_string(),
        ));
    }
    Ok(n.isqrt())
}

#[inline]
pub fn py_factorial(n: i64) -> Result<i64, CoreError> {
    if n < 0 {
        return Err(CoreError::Value(
            "factorial() not defined for negative values".to_string(),
        ));
    }
    (2..=n)
        .try_fold(1_i64, |acc, k| acc.checked_mul(k))
        .ok_or_else(|| CoreError::Limit("integer overflow in factorial()".to_string()))
}

#[inline]
pub fn py_comb(n: i64, k: i64) -> Result<i64, CoreError> {
    if n < 0 {
        return Err(CoreError::Value(
            "n must be a non-negative integer".to_string(),
        ));
    }
    if k < 0 {
        return Err(CoreError::Value(
            "k must be a non-negative integer".to_string(),
        ));
    }
    if k > n {
        return Ok(0);
    }
    let overflow = || CoreError::Limit("integer overflow in comb()".to_string());
    let mut acc: i128 = 1;
    for i in 0..k.min(n - k) {
        acc = acc.checked_mul((n - i) as i128).ok_or_else(overflow)? / (i as i128 + 1);
        if acc > i64::MAX as i128 {
            return Err(overflow());
        }
    }
    Ok(acc as i64)
}

// ---------------------------------------------------------------------------
// Float arithmetic
// ---------------------------------------------------------------------------

#[inline]
pub fn py_div_f64(a: f64, b: f64) -> Result<f64, Box<CoreError>> {
    if b == 0.0 {
        return Err(division_by_zero("float division by zero"));
    }
    Ok(a / b)
}

/// Port of CPython's `_float_div_mod`, including signed zeros and quotient snapping.
#[inline]
pub fn py_divmod_f64(a: f64, b: f64) -> Result<(f64, f64), CoreError> {
    if b == 0.0 {
        return Err(*division_by_zero("float divmod()"));
    }
    let mut rem = a % b;
    let mut div = (a - rem) / b;
    if rem != 0.0 {
        if (b < 0.0) != (rem < 0.0) {
            rem += b;
            div -= 1.0;
        }
    } else {
        rem = 0.0_f64.copysign(b);
    }
    let floor = if div != 0.0 {
        let f = div.floor();
        if div - f > 0.5 { f + 1.0 } else { f }
    } else {
        0.0_f64.copysign(a / b)
    };
    Ok((floor, rem))
}

#[inline]
pub fn py_floor_div_f64(a: f64, b: f64) -> Result<f64, Box<CoreError>> {
    if b == 0.0 {
        return Err(division_by_zero("float floor division by zero"));
    }
    Ok(py_divmod_f64(a, b)?.0)
}

#[inline]
pub fn py_mod_f64(a: f64, b: f64) -> Result<f64, Box<CoreError>> {
    if b == 0.0 {
        return Err(division_by_zero(if python_minor() < 13 {
            "float modulo"
        } else {
            "float modulo by zero"
        }));
    }
    let r = a % b;
    if r == 0.0 {
        return Ok(0.0_f64.copysign(b));
    }
    if (r < 0.0) != (b < 0.0) {
        Ok(r + b)
    } else {
        Ok(r)
    }
}

/// The `**` operator on floats.
#[inline]
pub fn py_pow_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    let r = a.powf(b);
    if r.is_finite() || !a.is_finite() || !b.is_finite() {
        return Ok(r);
    }
    if a == 0.0 {
        let text = match python_minor() {
            ..14 => "0.0 cannot be raised to a negative power",
            _ => "zero to a negative power",
        };
        return Err(CoreError::ZeroDivision(text.to_string()));
    }
    if r.is_nan() {
        return Err(CoreError::Limit(
            "negative number raised to a fractional power is complex; not supported".to_string(),
        ));
    }
    Err(CoreError::Overflow(
        "(34, 'Numerical result out of range')".to_string(),
    ))
}

/// `round(x, ndigits)` with CPython's correctly rounded, half-to-even decimal semantics.
pub fn py_round_ndigits(x: f64, ndigits: i64) -> Result<f64, CoreError> {
    if !x.is_finite() || x == 0.0 || ndigits > 323 {
        return Ok(x);
    }
    if ndigits < -308 {
        return Ok(0.0_f64.copysign(x));
    }
    let text = if ndigits >= 0 {
        format!("{x:.prec$}", prec = ndigits as usize)
    } else {
        let digits = format!("{:.0}", x.abs().trunc());
        let drop = ndigits.unsigned_abs() as usize;
        let padded = format!("{digits:0>width$}", width = drop + 1);
        let (keep, tail) = padded.split_at(padded.len() - drop);
        let half = format!("5{}", "0".repeat(drop - 1));
        let sticky = x.fract() != 0.0;
        let odd = keep.as_bytes()[keep.len() - 1] % 2 == 1;
        let up = tail > half.as_str() || (tail == half && (sticky || odd));
        let mut kept = keep.as_bytes().to_vec();
        if up {
            let mut i = kept.len();
            loop {
                if i == 0 {
                    kept.insert(0, b'1');
                    break;
                }
                i -= 1;
                if kept[i] == b'9' {
                    kept[i] = b'0';
                } else {
                    kept[i] += 1;
                    break;
                }
            }
        }
        let sign = if x < 0.0 { "-" } else { "" };
        format!(
            "{sign}{}{}",
            String::from_utf8_lossy(&kept),
            "0".repeat(drop)
        )
    };
    let rounded = text.parse::<f64>().unwrap_or(x);
    if rounded.is_infinite() {
        return Err(CoreError::Overflow(
            "rounded value too large to represent".to_string(),
        ));
    }
    Ok(rounded)
}

/// CPython's order of values with NaN depends on the comparisons its algorithm happens to make.
#[inline]
pub fn py_check_sortable(has_nan: bool) -> Result<(), CoreError> {
    if has_nan {
        return Err(CoreError::Limit(
            "the order of numbers with NaN is only known to CPython".to_string(),
        ));
    }
    Ok(())
}

/// Total order used by `sorted()`: numeric order, `-0.0 == 0.0`, NaN last.
#[inline]
pub fn py_cmp_f64(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// `min(a, b)`: keeps the first argument unless the second is strictly smaller.
#[inline]
pub fn py_min_f64(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `max(a, b)`: keeps the first argument unless the second is strictly larger.
#[inline]
pub fn py_max_f64(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Neumaier-compensated accumulator used by CPython 3.12+ for `sum()` over floats.
pub struct PyFloatSum {
    total: f64,
    comp: f64,
}

impl PyFloatSum {
    #[inline]
    pub fn new(start: f64) -> Self {
        Self {
            total: start,
            comp: 0.0,
        }
    }

    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.total + x;
        if self.total.abs() >= x.abs() {
            self.comp += (self.total - t) + x;
        } else {
            self.comp += (x - t) + self.total;
        }
        self.total = t;
    }

    #[inline]
    pub fn finish(self) -> f64 {
        if self.comp != 0.0 && self.comp.is_finite() {
            self.total + self.comp
        } else {
            self.total
        }
    }
}

// ---------------------------------------------------------------------------
// math module
// ---------------------------------------------------------------------------

/// Apply CPython's libm error policy: new NaN is a domain error, new infinity is a range error.
#[inline]
pub fn py_math_check(x: f64, r: f64, expected: &str) -> Result<f64, CoreError> {
    if r.is_finite() || !x.is_finite() && !r.is_nan() || x.is_nan() {
        return Ok(r);
    }
    if r.is_nan() {
        return Err(math_domain_error(expected, x));
    }
    Err(CoreError::Overflow("math range error".to_string()))
}

#[inline]
pub fn py_math_sqrt(x: f64) -> Result<f64, CoreError> {
    if x < 0.0 {
        return Err(math_domain_error("a nonnegative input", x));
    }
    Ok(x.sqrt())
}

/// Shared domain check for `log`, `log2`, `log10`.
#[inline]
pub fn py_math_log_arg(x: f64) -> Result<f64, CoreError> {
    if x <= 0.0 {
        return Err(math_domain_error("a positive input", x));
    }
    Ok(x)
}

#[inline]
pub fn py_math_log1p(x: f64) -> Result<f64, CoreError> {
    if x <= -1.0 {
        return Err(math_domain_error("argument value > -1", x));
    }
    Ok(x.ln_1p())
}

#[inline]
pub fn py_math_pow(x: f64, y: f64) -> Result<f64, CoreError> {
    let r = x.powf(y);
    if r.is_finite() || !x.is_finite() || !y.is_finite() {
        return Ok(r);
    }
    if r.is_nan() || x == 0.0 {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Err(CoreError::Overflow("math range error".to_string()))
}

#[inline]
pub fn py_math_fmod(x: f64, y: f64) -> Result<f64, CoreError> {
    let r = x % y;
    if r.is_nan() && !x.is_nan() && !y.is_nan() {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Ok(r)
}

#[inline]
pub fn py_math_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

// ---------------------------------------------------------------------------
// Parsing and text conversion
// ---------------------------------------------------------------------------

/// `str.isspace()` membership; Python also counts the ASCII separators 0x1c-0x1f.
#[inline]
pub fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Remove digit-group underscores; `None` if an underscore is not between two digits.
fn strip_underscores(s: &str) -> Option<String> {
    if !s.contains('_') {
        return Some(s.to_string());
    }
    let b = s.as_bytes();
    let ok = (0..b.len()).filter(|&i| b[i] == b'_').all(|i| {
        i > 0
            && i + 1 < b.len()
            && b[i - 1].is_ascii_alphanumeric()
            && b[i + 1].is_ascii_alphanumeric()
    });
    if ok { Some(s.replace('_', "")) } else { None }
}

pub fn py_parse_int(s: &str, base: i64) -> Result<i64, CoreError> {
    // Plain short decimals cannot overflow and need no normalisation.
    if base == 10 && (1..=18).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(s.bytes().fold(0, |n, b| n * 10 + i64::from(b - b'0')));
    }
    if base != 0 && !(2..=36).contains(&base) {
        return Err(CoreError::Value(
            "int() base must be >= 2 and <= 36, or 0".to_string(),
        ));
    }
    let invalid = || {
        CoreError::Value(format!(
            "invalid literal for int() with base {base}: {}",
            py_str_repr(s)
        ))
    };
    let t = s.trim_matches(py_is_space);
    if t.chars().any(|c| !c.is_ascii() && c.is_numeric()) {
        return Err(CoreError::Limit(
            "int() of non-ASCII digits is not supported".to_string(),
        ));
    }
    let (neg, rest) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let lower = rest.to_ascii_lowercase();
    let prefixes = [("0x", 16_u32), ("0o", 8), ("0b", 2)];
    let prefixed = prefixes
        .iter()
        .find(|(p, radix)| lower.starts_with(p) && (base == 0 || base == i64::from(*radix)));
    let (radix, body) = match prefixed {
        // An underscore may directly follow the prefix, as in 0x_ff.
        Some((_, radix)) => (*radix, lower[2..].strip_prefix('_').unwrap_or(&lower[2..])),
        None => (if base == 0 { 10 } else { base as u32 }, lower.as_str()),
    };
    let digits = strip_underscores(body).ok_or_else(invalid)?;
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return Err(invalid());
    }
    // Base-0 decimal literals may not have leading zeros, except zero itself.
    if base == 0 && prefixed.is_none() && digits.starts_with('0') && digits.contains(|c| c != '0') {
        return Err(invalid());
    }
    let signed = if neg { format!("-{digits}") } else { digits };
    i64::from_str_radix(&signed, radix)
        .map_err(|_| CoreError::Limit("integer overflow in int()".to_string()))
}

pub fn py_parse_float(s: &str) -> Result<f64, CoreError> {
    let t = s.trim_matches(py_is_space);
    if t.chars().any(|c| !c.is_ascii() && c.is_numeric()) {
        return Err(CoreError::Limit(
            "float() of non-ASCII digits is not supported".to_string(),
        ));
    }
    strip_underscores(t)
        .and_then(|v| v.parse::<f64>().ok())
        .ok_or_else(|| {
            CoreError::Value(format!(
                "could not convert string to float: {}",
                py_str_repr(s)
            ))
        })
}

/// `repr(float)`: shortest round-trip digits with CPython's exponent thresholds.
pub fn py_float_str(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    let abs = x.abs();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        return fix_exponent(&format!("{x:e}"));
    }
    let s = format!("{x}");
    let Some(point) = s.find('.') else {
        return format!("{s}.0");
    };
    // Where two shortest forms are equally close, Rust takes the upper one and CPython the even
    // one, which is what rounding to that many decimals gives. Such numbers have 15 digits or more.
    if s.len() > 15 {
        let even = format!("{x:.prec$}", prec = s.len() - point - 1);
        if even != s && even.parse() == Ok(x) {
            return even;
        }
    }
    s
}

/// Rewrite Rust's `1.5e7` exponent style as C's `1.5e+07`.
fn fix_exponent(s: &str) -> String {
    match s.split_once('e') {
        Some((mantissa, exp)) => {
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => s.to_string(),
    }
}

pub fn py_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            ' '..='~' => out.push(ch),
            _ => {
                let printable = !ch.is_ascii() && !in_table(&PY_UNPRINTABLE, ch);
                let code = ch as u32;
                if printable {
                    out.push(ch);
                } else if code < 0x100 {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code < 0x1_0000 {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// Python `repr()` for every value type py-rs can hold.
pub trait PyRepr {
    fn py_repr(&self) -> String;
}

impl PyRepr for i64 {
    fn py_repr(&self) -> String {
        self.to_string()
    }
}

impl PyRepr for f64 {
    fn py_repr(&self) -> String {
        py_float_str(*self)
    }
}

impl PyRepr for bool {
    fn py_repr(&self) -> String {
        if *self {
            "True".to_string()
        } else {
            "False".to_string()
        }
    }
}

impl PyRepr for String {
    fn py_repr(&self) -> String {
        py_str_repr(self)
    }
}

impl<T: PyRepr> PyRepr for Option<T> {
    fn py_repr(&self) -> String {
        match self {
            Some(v) => v.py_repr(),
            None => "None".to_string(),
        }
    }
}

impl<T: PyRepr> PyRepr for Vec<T> {
    fn py_repr(&self) -> String {
        let items: Vec<String> = self.iter().map(PyRepr::py_repr).collect();
        format!("[{}]", items.join(", "))
    }
}

/// Marks a list that Python shows as a tuple.
#[derive(PartialEq, Eq, Hash)]
pub struct VarTuple<T>(pub Vec<T>);

impl<T: PyRepr> PyRepr for VarTuple<T> {
    fn py_repr(&self) -> String {
        let items: Vec<String> = self.0.iter().map(PyRepr::py_repr).collect();
        let comma = if items.len() == 1 { "," } else { "" };
        format!("({}{comma})", items.join(", "))
    }
}

impl<T: PyRepr> PyRepr for std::collections::VecDeque<T> {
    fn py_repr(&self) -> String {
        let items: Vec<String> = self.iter().map(PyRepr::py_repr).collect();
        format!("deque([{}])", items.join(", "))
    }
}

fn deque_index(len: usize, index: i64) -> Result<usize, CoreError> {
    let at = if index < 0 { index + len as i64 } else { index };
    if at < 0 || at >= len as i64 {
        return Err(CoreError::Index("deque index out of range".to_string()));
    }
    Ok(at as usize)
}

pub fn py_deque_get<T: Clone>(
    q: &std::collections::VecDeque<T>,
    index: i64,
) -> Result<T, Box<CoreError>> {
    Ok(q[deque_index(q.len(), index)?].clone())
}

/// `del q[index]`.
pub fn py_deque_del<T>(q: &mut std::collections::VecDeque<T>, index: i64) -> Result<(), CoreError> {
    let at = deque_index(q.len(), index)?;
    q.remove(at);
    Ok(())
}

pub fn py_deque_get_mut<T>(
    q: &mut std::collections::VecDeque<T>,
    index: i64,
) -> Result<&mut T, CoreError> {
    let at = deque_index(q.len(), index)?;
    Ok(&mut q[at])
}

pub fn py_deque_set<T>(
    q: &mut std::collections::VecDeque<T>,
    index: i64,
    value: T,
) -> Result<(), CoreError> {
    let at = deque_index(q.len(), index)?;
    q[at] = value;
    Ok(())
}

/// Move the last `steps` elements to the front, or the first ones to the back if negative.
pub fn py_deque_rotate<T>(q: &mut std::collections::VecDeque<T>, steps: i64) {
    if !q.is_empty() {
        let by = steps.rem_euclid(q.len() as i64) as usize;
        q.rotate_right(by);
    }
}

impl<K: PyRepr, V: PyRepr> PyRepr for PyDictMap<K, V> {
    fn py_repr(&self) -> String {
        let items: Vec<String> = self
            .iter()
            .map(|(k, v)| format!("{}: {}", k.py_repr(), v.py_repr()))
            .collect();
        format!("{{{}}}", items.join(", "))
    }
}

// ---------------------------------------------------------------------------
// Sets with the order of CPython
// ---------------------------------------------------------------------------

/// Hashes ints, bools, `None` and tuples of them like CPython: the order of a set follows from
/// the hashes. Text has a different hash on each run, also like CPython.
pub struct PyHasher {
    first: u64,
    mixed: u64,
    parts: u64,
    is_tuple: bool,
    items: usize,
    after_text: bool,
}

impl Default for PyHasher {
    fn default() -> Self {
        PyHasher {
            first: 0,
            mixed: PyHasher::PRIME_5,
            parts: 0,
            is_tuple: false,
            items: 0,
            after_text: false,
        }
    }
}

impl PyHasher {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;

    pub fn of<T: std::hash::Hash + ?Sized>(value: &T) -> u64 {
        let mut state = PyHasher::default();
        value.hash(&mut state);
        std::hash::Hasher::finish(&state)
    }

    fn part(&mut self, hash: u64) {
        if self.parts == 0 {
            self.first = hash;
        }
        self.parts += 1;
        self.mixed = self
            .mixed
            .wrapping_add(hash.wrapping_mul(PyHasher::PRIME_2))
            .rotate_left(31)
            .wrapping_mul(PyHasher::PRIME_1);
    }
}

impl std::hash::Hasher for PyHasher {
    fn finish(&self) -> u64 {
        if self.parts == 1 && !self.is_tuple {
            return self.first;
        }
        match self
            .mixed
            .wrapping_add(self.parts ^ PyHasher::PRIME_5 ^ 3_527_539)
        {
            u64::MAX => 1_546_275_796,
            hash => hash,
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        if self.items > 0 && bytes.len() == self.items * 8 {
            // The ints of a `tuple[int, ...]` arrive together.
            for part in bytes.as_chunks::<8>().0 {
                self.write_i64(i64::from_ne_bytes(*part));
            }
            return;
        }
        use std::hash::{BuildHasher, RandomState};
        static SEED: std::sync::OnceLock<RandomState> = std::sync::OnceLock::new();
        self.part(SEED.get_or_init(RandomState::new).hash_one(bytes));
        self.after_text = true;
    }

    fn write_u8(&mut self, value: u8) {
        // Rust ends each text with 0xff.
        if !std::mem::take(&mut self.after_text) {
            self.part(u64::from(value));
        }
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        const MODULUS: u64 = (1 << 61) - 1;
        let size = value.unsigned_abs();
        let hash = if size < MODULUS { size } else { size % MODULUS };
        self.part(match (value < 0, hash) {
            (false, _) => hash,
            (true, 1) => 2_u64.wrapping_neg(),
            (true, _) => hash.wrapping_neg(),
        });
    }

    fn write_u64(&mut self, hash: u64) {
        self.part(hash);
    }

    /// The number of items of a `tuple[T, ...]`.
    fn write_usize(&mut self, items: usize) {
        self.items = items;
        self.is_tuple = true;
    }

    /// Which variant follows: 0 is `None` and 1 is `Some` in an `Option`.
    fn write_isize(&mut self, variant: isize) {
        match variant {
            0 => self.part(0xfca8_6420),
            1 => {}
            other => self.part(other as u64),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Slot<T> {
    Empty,
    Gone,
    // The lower half of the hash saves most comparisons.
    Held(u32, T),
}

impl<T> Slot<T> {
    fn key(&self) -> Option<&T> {
        match self {
            Slot::Held(_, key) => Some(key),
            _ => None,
        }
    }

    fn into_key(self) -> Option<T> {
        match self {
            Slot::Held(_, key) => Some(key),
            _ => None,
        }
    }
}

/// The slots where a set looks for a hash, in this order.
struct Probes {
    window: std::ops::RangeInclusive<usize>,
    at: usize,
    rest: u64,
    mask: usize,
}

impl Probes {
    fn new(hash: u64, slots: usize) -> Self {
        let mask = slots - 1;
        let at = hash as u32 as usize & mask;
        Probes {
            window: Probes::window(at, mask),
            at,
            rest: hash,
            mask,
        }
    }

    fn window(at: usize, mask: usize) -> std::ops::RangeInclusive<usize> {
        at..=if at + 9 <= mask { at + 9 } else { at }
    }
}

impl Iterator for Probes {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.window.is_empty() {
            self.rest >>= 5;
            self.at = self
                .at
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(self.rest as usize)
                & self.mask;
            self.window = Probes::window(self.at, self.mask);
        }
        self.window.next()
    }
}

/// `set`: a hash table that places, finds and resizes like the one of CPython, so that loops see
/// the elements in the same order.
#[derive(Clone)]
pub struct SetTable<T> {
    slots: Vec<Slot<T>>, // none, or a power of two
    fill: usize,         // slots that are not empty
    used: usize,         // slots that hold an element
    finger: usize,       // where `pop` looks first
}

pub type SetIter<'a, T> =
    std::iter::FilterMap<std::slice::Iter<'a, Slot<T>>, fn(&'a Slot<T>) -> Option<&'a T>>;

pub type SetIntoIter<T> =
    std::iter::FilterMap<std::vec::IntoIter<Slot<T>>, fn(Slot<T>) -> Option<T>>;

impl<T> Default for SetTable<T> {
    fn default() -> Self {
        SetTable::new()
    }
}

impl<T> SetTable<T> {
    const SMALL: usize = 8;
    const PROBES: usize = 9;

    pub const fn new() -> Self {
        SetTable {
            slots: Vec::new(),
            fill: 0,
            used: 0,
            finger: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.used
    }

    pub fn is_empty(&self) -> bool {
        self.used == 0
    }

    pub fn iter(&self) -> SetIter<'_, T> {
        self.slots.iter().filter_map(Slot::key)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.fill = 0;
        self.used = 0;
    }

    /// The size of the table, which decides the order together with the hashes.
    pub fn slots(&self) -> usize {
        self.mask() + 1
    }

    fn mask(&self) -> usize {
        self.slots.len().max(Self::SMALL) - 1
    }

    /// `set.pop`
    pub fn pop(&mut self) -> Option<T> {
        if self.used == 0 {
            return None;
        }
        let mut at = self.finger & self.mask();
        while self.slots[at].key().is_none() {
            at = if at == self.mask() { 0 } else { at + 1 };
        }
        self.finger = at + 1;
        self.used -= 1;
        std::mem::replace(&mut self.slots[at], Slot::Gone).into_key()
    }
}

impl<T: Eq + std::hash::Hash> SetTable<T> {
    /// The slot of `key`, or the slot where it belongs: the last one of a removed element on the
    /// way to an empty slot, or else that empty slot.
    fn find<Q>(&self, hash: u64, key: &Q) -> Result<usize, usize>
    where
        T: std::borrow::Borrow<Q>,
        Q: Eq + ?Sized,
    {
        let mask = self.slots.len() - 1;
        let (mut at, mut perturb) = (hash as u32 as usize & mask, hash);
        let mut gone = None;
        loop {
            let last = if at + Self::PROBES <= mask {
                at + Self::PROBES
            } else {
                at
            };
            for (i, slot) in self.slots[at..=last].iter().enumerate() {
                match slot {
                    Slot::Empty => return Err(gone.unwrap_or(at + i)),
                    Slot::Gone => gone = Some(at + i),
                    Slot::Held(h, k) if *h == hash as u32 && k.borrow() == key => {
                        return Ok(at + i);
                    }
                    _ => {}
                }
            }
            perturb >>= 5;
            at = at
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize)
                & mask;
        }
    }

    /// Put an element that is not there yet into a table without removed elements.
    fn place(&mut self, short: u32, key: T) {
        let mask = self.slots.len() - 1;
        let mut at = short as usize & mask;
        let mut perturb = None;
        loop {
            let last = if at + Self::PROBES <= mask {
                at + Self::PROBES
            } else {
                at
            };
            for slot in &mut self.slots[at..=last] {
                if matches!(slot, Slot::Empty) {
                    *slot = Slot::Held(short, key);
                    return;
                }
            }
            let rest = perturb.unwrap_or_else(|| PyHasher::of(&key)) >> 5;
            perturb = Some(rest);
            at = at
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(rest as usize)
                & mask;
        }
    }

    fn resize(&mut self, wanted: usize) {
        let mut size = Self::SMALL;
        while size <= wanted {
            size *= 2;
        }
        if size == Self::SMALL && self.slots.len() == size && self.fill == self.used {
            return;
        }
        let empty = std::iter::repeat_with(|| Slot::Empty).take(size).collect();
        for slot in std::mem::replace(&mut self.slots, empty) {
            if let Slot::Held(short, key) = slot {
                self.place(short, key);
            }
        }
        self.fill = self.used;
    }

    fn grow(&mut self) {
        self.resize(self.used * if self.used > 50_000 { 2 } else { 4 });
    }

    pub fn insert(&mut self, key: T) -> bool {
        if self.slots.is_empty() {
            self.resize(0);
        }
        let hash = PyHasher::of(&key);
        let Err(at) = self.find(hash, &key) else {
            return false;
        };
        self.used += 1;
        if matches!(
            std::mem::replace(&mut self.slots[at], Slot::Held(hash as u32, key)),
            Slot::Empty
        ) {
            self.fill += 1;
            if self.fill * 5 >= self.mask() * 3 {
                self.grow();
            }
        }
        true
    }

    pub fn contains<Q>(&self, key: &Q) -> bool
    where
        T: std::borrow::Borrow<Q>,
        Q: Eq + std::hash::Hash + ?Sized,
    {
        self.used > 0 && self.find(PyHasher::of(key), key).is_ok()
    }

    pub fn remove<Q>(&mut self, key: &Q) -> bool
    where
        T: std::borrow::Borrow<Q>,
        Q: Eq + std::hash::Hash + ?Sized,
    {
        if self.used == 0 {
            return false;
        }
        let Ok(at) = self.find(PyHasher::of(key), key) else {
            return false;
        };
        self.slots[at] = Slot::Gone;
        self.used -= 1;
        true
    }

    /// The table of a Python set that has these elements, in this order, and this many slots.
    /// The second value tells whether the order is the same.
    pub fn with_slots(items: Vec<T>, slots: usize) -> (Self, bool) {
        let mut out = SetTable::new();
        out.resize(slots.max(items.len() + 1) - 1);
        let mut last = 0;
        let mut items = items.into_iter();
        while let Some(key) = items.next() {
            let hash = PyHasher::of(&key);
            let free = Probes::new(hash, out.slots.len())
                .find(|at| matches!(out.slots[*at], Slot::Empty))
                .unwrap_or(0);
            if free < last {
                let slots = out.slots.len();
                let mut all: Vec<T> = out.into_iter().collect();
                all.push(key);
                all.extend(items);
                return SetTable::rearranged(all, slots);
            }
            last = free;
            out.slots[free] = Slot::Held(hash as u32, key);
            out.used += 1;
            out.fill += 1;
        }
        (out, true)
    }

    /// The same if some of the elements were in the way of others when they were added.
    fn rearranged(items: Vec<T>, slots: usize) -> (Self, bool) {
        let mut out = SetTable::new();
        out.resize(slots - 1);
        out.used = items.len();
        out.fill = out.used;
        let hashes: Vec<u64> = items.iter().map(PyHasher::of).collect();
        let lay_out = |order: &mut dyn Iterator<Item = usize>| {
            let mut found = vec![usize::MAX; slots];
            for i in order {
                let free = Probes::new(hashes[i], slots).find(|at| found[*at] == usize::MAX);
                found[free.unwrap_or(0)] = i;
            }
            let same = found.iter().filter(|i| **i != usize::MAX).is_sorted();
            (found, same)
        };
        // Elements far before the slot of their hash came later than those in their way.
        let mut lowest = usize::MAX;
        let mut early = vec![false; items.len()];
        for i in (0..items.len()).rev() {
            let home = hashes[i] as u32 as usize & (slots - 1);
            early[i] = home > lowest || (home == lowest && home + 10 > slots);
            lowest = lowest.min(home);
        }
        let first = (0..items.len()).filter(|i| !early[*i]);
        let last = (0..items.len()).filter(|i| early[*i]);
        let (mut found, mut same) = lay_out(&mut first.chain(last));
        if items.len() <= 4 {
            // Few elements: one of their 24 orders is right.
            let orders = (0..256).map(|n| [n % 4, n / 4 % 4, n / 16 % 4, n / 64]);
            for order in orders.filter(|o| (0..4).all(|i| o.contains(&i))) {
                if !same {
                    let order = order.into_iter().filter(|i| *i < items.len());
                    (found, same) = lay_out(&mut { order });
                }
            }
        }
        let mut items: Vec<Option<T>> = items.into_iter().map(Some).collect();
        for (slot, i) in out.slots.iter_mut().zip(found) {
            if let Some(key) = items.get_mut(i).and_then(Option::take) {
                *slot = Slot::Held(hashes[i] as u32, key);
            }
        }
        (out, same)
    }

    /// The elements, in an order in which adding them to an empty table of this size fills the
    /// same slots, after the slots of removed elements were filled.
    pub fn into_additions(self) -> (Vec<usize>, Vec<T>) {
        let slots = self.slots();
        let mut taken = vec![false; slots];
        let mut gone = Vec::new();
        let mut waiting = Vec::with_capacity(self.used);
        for (at, slot) in self.slots.into_iter().enumerate() {
            match slot {
                Slot::Empty => {}
                Slot::Gone => {
                    taken[at] = true;
                    gone.push(at);
                }
                Slot::Held(_, key) => waiting.push((at, PyHasher::of(&key), key)),
            }
        }
        let mut out = Vec::with_capacity(waiting.len());
        while !waiting.is_empty() {
            let before = waiting.len();
            let mut later = Vec::new();
            for (at, hash, key) in waiting {
                let mut passed = Probes::new(hash, slots).take_while(|i| *i != at);
                if passed.all(|i| taken[i]) {
                    taken[at] = true;
                    out.push(key);
                } else {
                    later.push((at, hash, key));
                }
            }
            waiting = later;
            if waiting.len() == before {
                break;
            }
        }
        out.extend(waiting.into_iter().map(|(_, _, key)| key));
        (gone, out)
    }

    /// `set(d)` for a dict, which makes room first.
    pub fn of_keys(keys: impl ExactSizeIterator<Item = T>) -> Self {
        let mut out = SetTable::new();
        if keys.len() * 5 >= out.mask() * 3 {
            out.resize(keys.len() * 2);
        }
        out.extend(keys);
        out
    }

    pub fn is_subset(&self, other: &Self) -> bool {
        self.used <= other.used && self.iter().all(|x| other.contains(x))
    }

    pub fn is_superset(&self, other: &Self) -> bool {
        other.is_subset(self)
    }

    pub fn is_disjoint(&self, other: &Self) -> bool {
        let (few, many) = if self.used < other.used {
            (self, other)
        } else {
            (other, self)
        };
        !few.iter().any(|x| many.contains(x))
    }
}

impl<T: Eq + std::hash::Hash + Clone> SetTable<T> {
    /// `set(s)` and `s.copy()`: a new table, unlike `clone`, which keeps the slots as they are.
    pub fn copied(&self) -> Self {
        let mut out = SetTable::new();
        out.update(self);
        out
    }

    pub fn update(&mut self, other: &Self) {
        if other.used == 0 {
            return;
        }
        if (self.fill + other.used) * 5 >= self.mask() * 3 {
            self.resize((self.used + other.used) * 2);
        }
        if self.slots.is_empty() {
            self.resize(0);
        }
        if self.fill > 0 {
            for x in other {
                self.insert(x.clone());
            }
            return;
        }
        if self.mask() == other.mask() && other.fill == other.used {
            self.slots.clone_from(&other.slots);
        } else {
            for slot in &other.slots {
                if let Slot::Held(short, key) = slot {
                    self.place(*short, key.clone());
                }
            }
        }
        self.fill = other.used;
        self.used = other.used;
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut out = self.copied();
        out.update(other);
        out
    }

    pub fn intersection(&self, other: &Self) -> Self {
        if std::ptr::eq(self, other) {
            return self.copied();
        }
        let (few, many) = if other.used > self.used {
            (self, other)
        } else {
            (other, self)
        };
        few.iter().filter(|x| many.contains(*x)).cloned().collect()
    }

    pub fn difference(&self, other: &Self) -> Self {
        if self.used >> 2 > other.used {
            let mut out = self.copied();
            out.difference_update(other);
            return out;
        }
        let kept = self.iter().filter(|x| !other.contains(*x));
        kept.cloned().collect()
    }

    pub fn symmetric_difference(&self, other: &Self) -> Self {
        let mut out = other.copied();
        out.symmetric_difference_update(self);
        out
    }

    pub fn intersection_update(&mut self, other: &Self) {
        let finger = self.finger;
        *self = self.intersection(other);
        self.finger = finger;
    }

    pub fn difference_update(&mut self, other: &Self) {
        if other.used >> 3 > self.used {
            for x in &self.intersection(other) {
                self.remove(x);
            }
        } else {
            for x in other {
                self.remove(x);
            }
        }
        if self.fill - self.used > self.mask() / 4 {
            self.grow();
        }
    }

    pub fn symmetric_difference_update(&mut self, other: &Self) {
        for x in other {
            if !self.remove(x) {
                self.insert(x.clone());
            }
        }
    }
}

impl<T: Eq + std::hash::Hash> PartialEq for SetTable<T> {
    fn eq(&self, other: &Self) -> bool {
        self.used == other.used && self.is_subset(other)
    }
}

impl<T: Eq + std::hash::Hash> Eq for SetTable<T> {}

impl<T: std::fmt::Debug> std::fmt::Debug for SetTable<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl<T: Eq + std::hash::Hash> Extend<T> for SetTable<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
        for x in items {
            self.insert(x);
        }
    }
}

impl<T: Eq + std::hash::Hash> FromIterator<T> for SetTable<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut out = SetTable::new();
        out.extend(items);
        out
    }
}

impl<T> IntoIterator for SetTable<T> {
    type Item = T;
    type IntoIter = SetIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.slots.into_iter().filter_map(Slot::into_key)
    }
}

impl<'a, T> IntoIterator for &'a SetTable<T> {
    type Item = &'a T;
    type IntoIter = SetIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: PyRepr> PyRepr for SetTable<T> {
    fn py_repr(&self) -> String {
        if self.is_empty() {
            return "set()".to_string();
        }
        let items: Vec<String> = self.iter().map(PyRepr::py_repr).collect();
        format!("{{{}}}", items.join(", "))
    }
}

/// The hash of a `frozenset`, which does not depend on the order.
pub fn hash_unordered<T: std::hash::Hash, H: std::hash::Hasher>(
    items: &SetTable<T>,
    state: &mut H,
) {
    let mut mixed = (items.len() as u64 + 1).wrapping_mul(1_927_868_237);
    for x in items {
        let hash = PyHasher::of(x);
        mixed ^= (hash ^ 89_869_747 ^ (hash << 16)).wrapping_mul(3_644_798_167);
    }
    mixed ^= (mixed >> 11) ^ (mixed >> 25);
    mixed = mixed.wrapping_mul(69_069).wrapping_add(907_133_923);
    state.write_u64(if mixed == u64::MAX {
        590_923_713
    } else {
        mixed
    });
}

/// `frozenset`: a set that cannot change and can be a key.
#[derive(Debug, Clone)]
pub struct FrozenSet<T>(pub SetTable<T>);

impl<T> std::ops::Deref for FrozenSet<T> {
    type Target = SetTable<T>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: Eq + std::hash::Hash> PartialEq for FrozenSet<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T: Eq + std::hash::Hash> Eq for FrozenSet<T> {}

impl<T: std::hash::Hash> std::hash::Hash for FrozenSet<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        hash_unordered(&self.0, state);
    }
}

impl<T> IntoIterator for FrozenSet<T> {
    type Item = T;
    type IntoIter = SetIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<T: Eq + std::hash::Hash> FromIterator<T> for FrozenSet<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        FrozenSet(items.into_iter().collect())
    }
}

impl<T: PyRepr> PyRepr for FrozenSet<T> {
    fn py_repr(&self) -> String {
        let shown = if self.0.is_empty() {
            String::new()
        } else {
            self.0.py_repr()
        };
        format!("frozenset({shown})")
    }
}

macro_rules! impl_py_repr_tuple {
    ($($name:ident . $idx:tt),+) => {
        impl<$($name: PyRepr),+> PyRepr for ($($name,)+) {
            fn py_repr(&self) -> String {
                let items = [$(self.$idx.py_repr()),+];
                if items.len() == 1 {
                    format!("({},)", items[0])
                } else {
                    format!("({})", items.join(", "))
                }
            }
        }
    };
}

impl_py_repr_tuple!(A.0);
impl_py_repr_tuple!(A.0, B.1);
impl_py_repr_tuple!(A.0, B.1, C.2);
impl_py_repr_tuple!(A.0, B.1, C.2, D.3);
impl_py_repr_tuple!(A.0, B.1, C.2, D.3, E.4);
impl_py_repr_tuple!(A.0, B.1, C.2, D.3, E.4, F.5);
impl_py_repr_tuple!(A.0, B.1, C.2, D.3, E.4, F.5, G.6);
impl_py_repr_tuple!(A.0, B.1, C.2, D.3, E.4, F.5, G.6, H.7);

// ---------------------------------------------------------------------------
// Format specification mini-language
// ---------------------------------------------------------------------------

struct FormatSpec {
    fill: char,
    align: Option<char>,
    sign: char,
    alt: bool,
    width: usize,
    group: Option<char>,
    prec: Option<usize>,
    ty: Option<char>,
}

impl FormatSpec {
    fn parse(spec: &str) -> Result<Self, CoreError> {
        let bad = || CoreError::Value(format!("Invalid format specifier '{spec}'"));
        let c: Vec<char> = spec.chars().collect();
        let is_align = |ch: char| matches!(ch, '<' | '>' | '^' | '=');
        let mut i = 0;
        let (mut fill, mut align) = (' ', None);
        if c.len() >= 2 && is_align(c[1]) {
            (fill, align, i) = (c[0], Some(c[1]), 2);
        } else if !c.is_empty() && is_align(c[0]) {
            (align, i) = (Some(c[0]), 1);
        }
        let mut sign = '-';
        if i < c.len() && matches!(c[i], '+' | '-' | ' ') {
            sign = c[i];
            i += 1;
        }
        let alt = i < c.len() && c[i] == '#';
        if alt {
            i += 1;
        }
        if i < c.len() && c[i] == '0' {
            if align.is_none() {
                (fill, align) = ('0', Some('='));
            }
            i += 1;
        }
        let number = |i: &mut usize| -> Result<Option<usize>, CoreError> {
            let begin = *i;
            while *i < c.len() && c[*i].is_ascii_digit() {
                *i += 1;
            }
            if begin == *i {
                return Ok(None);
            }
            let text: String = c[begin..*i].iter().collect();
            text.parse()
                .ok()
                .filter(|&n| n <= i32::MAX as usize)
                .map(Some)
                .ok_or_else(|| {
                    CoreError::Value("Too many decimal digits in format string".to_string())
                })
        };
        let width = number(&mut i)?.unwrap_or(0);
        let mut group = None;
        if i < c.len() && matches!(c[i], ',' | '_') {
            group = Some(c[i]);
            i += 1;
        }
        let mut prec = None;
        if i < c.len() && c[i] == '.' {
            i += 1;
            prec = Some(number(&mut i)?.ok_or_else(|| {
                CoreError::Value("Format specifier missing precision".to_string())
            })?);
        }
        let ty = if i < c.len() { Some(c[i]) } else { None };
        if i + 1 < c.len() {
            return Err(bad());
        }
        py_check_memory(width, fill.len_utf8())?;
        if ty != Some('s') {
            py_check_memory(prec.unwrap_or(0), 1)?;
        }
        Ok(Self {
            fill,
            align,
            sign,
            alt,
            width,
            group,
            prec,
            ty,
        })
    }

    /// Insert group separators into the leading digits of `body` and apply sign and padding.
    fn number(&self, negative: bool, prefix: &str, body: &str, every: usize) -> String {
        let sign = match (negative, self.sign) {
            (true, _) => "-",
            (false, '+') => "+",
            (false, ' ') => " ",
            _ => "",
        };
        let head = format!("{sign}{prefix}");
        let split = body
            .find(|ch: char| !ch.is_ascii_alphanumeric())
            .unwrap_or(body.len());
        let split = if every == 3 {
            body.find(|ch: char| !ch.is_ascii_digit()).unwrap_or(split)
        } else {
            split
        };
        let (int, rest) = body.split_at(split);
        let mut digits = int.to_string();
        if let Some(sep) = self.group {
            let zero_fill = self.fill == '0' && self.align == Some('=');
            let target = self.width.saturating_sub(head.len() + rest.len());
            let grouped_len = |n: usize| n + (n - 1) / every;
            while zero_fill && !digits.is_empty() && grouped_len(digits.len()) < target {
                digits.insert(0, '0');
            }
            let n = digits.len();
            let mut out = String::with_capacity(n + n / every);
            for (k, ch) in digits.chars().enumerate() {
                if k > 0 && (n - k).is_multiple_of(every) {
                    out.push(sep);
                }
                out.push(ch);
            }
            digits = out;
        }
        self.pad(&head, &format!("{digits}{rest}"), '>')
    }

    fn pad(&self, head: &str, body: &str, default_align: char) -> String {
        let len = head.chars().count() + body.chars().count();
        let total = self.width.saturating_sub(len);
        let fill = |n: usize| self.fill.to_string().repeat(n);
        match self.align.unwrap_or(default_align) {
            '<' => format!("{head}{body}{}", fill(total)),
            '^' => format!("{}{head}{body}{}", fill(total / 2), fill(total - total / 2)),
            '=' => format!("{head}{}{body}", fill(total)),
            _ => format!("{}{head}{body}", fill(total)),
        }
    }
}

fn unknown_format_code(ty: char, type_name: &str) -> CoreError {
    CoreError::Value(format!(
        "Unknown format code '{ty}' for object of type '{type_name}'"
    ))
}

pub fn py_format_i64(x: i64, spec: &str) -> Result<String, CoreError> {
    let f = FormatSpec::parse(spec)?;
    let ty = f.ty.unwrap_or('d');
    if matches!(ty, 'e' | 'E' | 'f' | 'F' | 'g' | 'G' | '%') {
        return py_format_f64(x as f64, spec);
    }
    if f.prec.is_some() {
        return Err(CoreError::Value(
            "Precision not allowed in integer format specifier".to_string(),
        ));
    }
    let mag = x.unsigned_abs();
    let (prefix, body, every) = match ty {
        'd' => ("", mag.to_string(), 3),
        'b' => ("0b", format!("{mag:b}"), 4),
        'o' => ("0o", format!("{mag:o}"), 4),
        'x' => ("0x", format!("{mag:x}"), 4),
        'X' => ("0X", format!("{mag:X}"), 4),
        _ => return Err(unknown_format_code(ty, "int")),
    };
    Ok(f.number(x < 0, if f.alt { prefix } else { "" }, &body, every))
}

/// Drop trailing fractional zeros (and a dangling point) from the mantissa.
fn trim_zeros(s: &str) -> String {
    let (mantissa, exp) = s.split_at(s.find('e').unwrap_or(s.len()));
    if !mantissa.contains('.') {
        return s.to_string();
    }
    format!(
        "{}{exp}",
        mantissa.trim_end_matches('0').trim_end_matches('.')
    )
}

/// No `f64` has more decimals than this. Rust itself refuses a precision beyond 65535.
const EXACT_DECIMALS: usize = 1100;

/// `%.{prec}f` for any precision.
fn fixed_point(x: f64, prec: usize) -> String {
    let mut text = format!("{x:.prec$}", prec = prec.min(EXACT_DECIMALS));
    text.extend(std::iter::repeat_n(
        '0',
        prec.saturating_sub(EXACT_DECIMALS),
    ));
    text
}

/// `%.{prec}e` for any precision, with Rust's form of the exponent.
fn scientific(x: f64, prec: usize) -> String {
    let text = format!("{x:.prec$e}", prec = prec.min(EXACT_DECIMALS));
    if prec <= EXACT_DECIMALS {
        return text;
    }
    let (digits, exp) = text.split_at(text.find('e').unwrap_or(text.len()));
    format!("{digits}{}{exp}", "0".repeat(prec - EXACT_DECIMALS))
}

/// C-style `%g` conversion; `dot_zero` selects the variant used when no type code is given.
fn format_general(x: f64, prec: usize, alt: bool, dot_zero: bool) -> String {
    let p = prec.max(1);
    let sci = scientific(x, p - 1);
    let exp: i64 = sci
        .split_once('e')
        .and_then(|(_, e)| e.parse().ok())
        .unwrap_or(0);
    let limit = p as i64 - i64::from(dot_zero);
    if x != 0.0 && (exp < -4 || exp >= limit) {
        let fixed = fix_exponent(&sci);
        return if alt { fixed } else { trim_zeros(&fixed) };
    }
    let text = fixed_point(x, (p as i64 - 1 - exp).max(0) as usize);
    let text = if alt { text } else { trim_zeros(&text) };
    if dot_zero && !text.contains('.') {
        format!("{text}.0")
    } else {
        text
    }
}

pub fn py_format_f64(x: f64, spec: &str) -> Result<String, CoreError> {
    let f = FormatSpec::parse(spec)?;
    let mag = x.abs();
    let prec = f.prec.unwrap_or(6);
    let lower = f.ty.map(|t| t.to_ascii_lowercase());
    if !matches!(f.ty, None | Some('e' | 'E' | 'f' | 'F' | 'g' | 'G' | '%')) {
        return Err(unknown_format_code(f.ty.unwrap_or(' '), "float"));
    }
    let mut body = if x.is_nan() {
        "nan".to_string()
    } else if x.is_infinite() {
        "inf".to_string()
    } else {
        match lower {
            Some('f') => fixed_point(mag, prec),
            Some('%') => fixed_point(mag * 100.0, prec),
            Some('e') => fix_exponent(&scientific(mag, prec)),
            Some(_) => format_general(mag, prec, f.alt, false),
            None => match f.prec {
                Some(p) => format_general(mag, p, f.alt, true),
                None => py_float_str(mag),
            },
        }
    };
    if f.alt && x.is_finite() && !body.contains('.') {
        body.insert(body.find('e').unwrap_or(body.len()), '.'); // `#` keeps the point
    }
    if f.ty == Some('%') {
        body.push('%');
    }
    if matches!(f.ty, Some('E'..='G')) {
        body = body.to_ascii_uppercase();
    }
    let negative = x.is_sign_negative() && !x.is_nan();
    if !x.is_finite() {
        let plain = FormatSpec { group: None, ..f };
        return Ok(plain.number(negative, "", &body, 3));
    }
    Ok(f.number(negative, "", &body, 3))
}

pub fn py_format_str(s: &str, spec: &str) -> Result<String, CoreError> {
    let f = FormatSpec::parse(spec)?;
    if let Some(ty) = f.ty
        && ty != 's'
    {
        return Err(unknown_format_code(ty, "str"));
    }
    if f.align == Some('=') && !(f.fill == '0' && !spec.contains('=')) {
        return Err(CoreError::Value(
            "'=' alignment not allowed in string format specifier".to_string(),
        ));
    }
    let body: String = match f.prec {
        Some(p) => s.chars().take(p).collect(),
        None => s.to_string(),
    };
    // A bare leading zero pads strings on the right, as str.__format__ does.
    let f = if f.align == Some('=') {
        FormatSpec {
            align: Some('<'),
            ..f
        }
    } else {
        f
    };
    Ok(f.pad("", &body, '<'))
}

// ---------------------------------------------------------------------------
// String methods
// ---------------------------------------------------------------------------

/// `str.strip` family. `chars` of `None` strips whitespace.
#[inline]
pub fn py_str_strip(s: &str, chars: Option<&str>, left: bool, right: bool) -> String {
    let matches = |c: char| match chars {
        Some(set) => set.contains(c),
        None => py_is_space(c),
    };
    let mut out = s;
    if left {
        out = out.trim_start_matches(matches);
    }
    if right {
        out = out.trim_end_matches(matches);
    }
    out.to_string()
}

#[inline]
pub fn py_str_split_ws(s: &str) -> Vec<String> {
    s.split(py_is_space)
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}

/// `str.split(sep, maxsplit)`; a negative `maxsplit` means unlimited.
#[inline]
pub fn py_str_splitn(s: &str, sep: &str, maxsplit: i64) -> Result<Vec<String>, CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    let limit = if maxsplit < 0 {
        usize::MAX
    } else {
        (maxsplit as usize).saturating_add(1)
    };
    Ok(s.splitn(limit, sep).map(str::to_string).collect())
}

#[inline]
pub fn py_str_center(s: &str, width: i64) -> Result<String, CoreError> {
    py_str_pad(s, width, " ", '^')
}

// ---------------------------------------------------------------------------
// Character classes, from CPython's own Unicode tables (tools/gen_unicode.py)
// ---------------------------------------------------------------------------

const PY_ALPHA: [(u32, u32); 657] = [
    (0xaa, 0xaa),
    (0xb5, 0xb5),
    (0xba, 0xba),
    (0xc0, 0xd6),
    (0xd8, 0xf6),
    (0xf8, 0x2c1),
    (0x2c6, 0x2d1),
    (0x2e0, 0x2e4),
    (0x2ec, 0x2ec),
    (0x2ee, 0x2ee),
    (0x370, 0x374),
    (0x376, 0x377),
    (0x37a, 0x37d),
    (0x37f, 0x37f),
    (0x386, 0x386),
    (0x388, 0x38a),
    (0x38c, 0x38c),
    (0x38e, 0x3a1),
    (0x3a3, 0x3f5),
    (0x3f7, 0x481),
    (0x48a, 0x52f),
    (0x531, 0x556),
    (0x559, 0x559),
    (0x560, 0x588),
    (0x5d0, 0x5ea),
    (0x5ef, 0x5f2),
    (0x620, 0x64a),
    (0x66e, 0x66f),
    (0x671, 0x6d3),
    (0x6d5, 0x6d5),
    (0x6e5, 0x6e6),
    (0x6ee, 0x6ef),
    (0x6fa, 0x6fc),
    (0x6ff, 0x6ff),
    (0x710, 0x710),
    (0x712, 0x72f),
    (0x74d, 0x7a5),
    (0x7b1, 0x7b1),
    (0x7ca, 0x7ea),
    (0x7f4, 0x7f5),
    (0x7fa, 0x7fa),
    (0x800, 0x815),
    (0x81a, 0x81a),
    (0x824, 0x824),
    (0x828, 0x828),
    (0x840, 0x858),
    (0x860, 0x86a),
    (0x870, 0x887),
    (0x889, 0x88e),
    (0x8a0, 0x8c9),
    (0x904, 0x939),
    (0x93d, 0x93d),
    (0x950, 0x950),
    (0x958, 0x961),
    (0x971, 0x980),
    (0x985, 0x98c),
    (0x98f, 0x990),
    (0x993, 0x9a8),
    (0x9aa, 0x9b0),
    (0x9b2, 0x9b2),
    (0x9b6, 0x9b9),
    (0x9bd, 0x9bd),
    (0x9ce, 0x9ce),
    (0x9dc, 0x9dd),
    (0x9df, 0x9e1),
    (0x9f0, 0x9f1),
    (0x9fc, 0x9fc),
    (0xa05, 0xa0a),
    (0xa0f, 0xa10),
    (0xa13, 0xa28),
    (0xa2a, 0xa30),
    (0xa32, 0xa33),
    (0xa35, 0xa36),
    (0xa38, 0xa39),
    (0xa59, 0xa5c),
    (0xa5e, 0xa5e),
    (0xa72, 0xa74),
    (0xa85, 0xa8d),
    (0xa8f, 0xa91),
    (0xa93, 0xaa8),
    (0xaaa, 0xab0),
    (0xab2, 0xab3),
    (0xab5, 0xab9),
    (0xabd, 0xabd),
    (0xad0, 0xad0),
    (0xae0, 0xae1),
    (0xaf9, 0xaf9),
    (0xb05, 0xb0c),
    (0xb0f, 0xb10),
    (0xb13, 0xb28),
    (0xb2a, 0xb30),
    (0xb32, 0xb33),
    (0xb35, 0xb39),
    (0xb3d, 0xb3d),
    (0xb5c, 0xb5d),
    (0xb5f, 0xb61),
    (0xb71, 0xb71),
    (0xb83, 0xb83),
    (0xb85, 0xb8a),
    (0xb8e, 0xb90),
    (0xb92, 0xb95),
    (0xb99, 0xb9a),
    (0xb9c, 0xb9c),
    (0xb9e, 0xb9f),
    (0xba3, 0xba4),
    (0xba8, 0xbaa),
    (0xbae, 0xbb9),
    (0xbd0, 0xbd0),
    (0xc05, 0xc0c),
    (0xc0e, 0xc10),
    (0xc12, 0xc28),
    (0xc2a, 0xc39),
    (0xc3d, 0xc3d),
    (0xc58, 0xc5a),
    (0xc5d, 0xc5d),
    (0xc60, 0xc61),
    (0xc80, 0xc80),
    (0xc85, 0xc8c),
    (0xc8e, 0xc90),
    (0xc92, 0xca8),
    (0xcaa, 0xcb3),
    (0xcb5, 0xcb9),
    (0xcbd, 0xcbd),
    (0xcdd, 0xcde),
    (0xce0, 0xce1),
    (0xcf1, 0xcf2),
    (0xd04, 0xd0c),
    (0xd0e, 0xd10),
    (0xd12, 0xd3a),
    (0xd3d, 0xd3d),
    (0xd4e, 0xd4e),
    (0xd54, 0xd56),
    (0xd5f, 0xd61),
    (0xd7a, 0xd7f),
    (0xd85, 0xd96),
    (0xd9a, 0xdb1),
    (0xdb3, 0xdbb),
    (0xdbd, 0xdbd),
    (0xdc0, 0xdc6),
    (0xe01, 0xe30),
    (0xe32, 0xe33),
    (0xe40, 0xe46),
    (0xe81, 0xe82),
    (0xe84, 0xe84),
    (0xe86, 0xe8a),
    (0xe8c, 0xea3),
    (0xea5, 0xea5),
    (0xea7, 0xeb0),
    (0xeb2, 0xeb3),
    (0xebd, 0xebd),
    (0xec0, 0xec4),
    (0xec6, 0xec6),
    (0xedc, 0xedf),
    (0xf00, 0xf00),
    (0xf40, 0xf47),
    (0xf49, 0xf6c),
    (0xf88, 0xf8c),
    (0x1000, 0x102a),
    (0x103f, 0x103f),
    (0x1050, 0x1055),
    (0x105a, 0x105d),
    (0x1061, 0x1061),
    (0x1065, 0x1066),
    (0x106e, 0x1070),
    (0x1075, 0x1081),
    (0x108e, 0x108e),
    (0x10a0, 0x10c5),
    (0x10c7, 0x10c7),
    (0x10cd, 0x10cd),
    (0x10d0, 0x10fa),
    (0x10fc, 0x1248),
    (0x124a, 0x124d),
    (0x1250, 0x1256),
    (0x1258, 0x1258),
    (0x125a, 0x125d),
    (0x1260, 0x1288),
    (0x128a, 0x128d),
    (0x1290, 0x12b0),
    (0x12b2, 0x12b5),
    (0x12b8, 0x12be),
    (0x12c0, 0x12c0),
    (0x12c2, 0x12c5),
    (0x12c8, 0x12d6),
    (0x12d8, 0x1310),
    (0x1312, 0x1315),
    (0x1318, 0x135a),
    (0x1380, 0x138f),
    (0x13a0, 0x13f5),
    (0x13f8, 0x13fd),
    (0x1401, 0x166c),
    (0x166f, 0x167f),
    (0x1681, 0x169a),
    (0x16a0, 0x16ea),
    (0x16f1, 0x16f8),
    (0x1700, 0x1711),
    (0x171f, 0x1731),
    (0x1740, 0x1751),
    (0x1760, 0x176c),
    (0x176e, 0x1770),
    (0x1780, 0x17b3),
    (0x17d7, 0x17d7),
    (0x17dc, 0x17dc),
    (0x1820, 0x1878),
    (0x1880, 0x1884),
    (0x1887, 0x18a8),
    (0x18aa, 0x18aa),
    (0x18b0, 0x18f5),
    (0x1900, 0x191e),
    (0x1950, 0x196d),
    (0x1970, 0x1974),
    (0x1980, 0x19ab),
    (0x19b0, 0x19c9),
    (0x1a00, 0x1a16),
    (0x1a20, 0x1a54),
    (0x1aa7, 0x1aa7),
    (0x1b05, 0x1b33),
    (0x1b45, 0x1b4c),
    (0x1b83, 0x1ba0),
    (0x1bae, 0x1baf),
    (0x1bba, 0x1be5),
    (0x1c00, 0x1c23),
    (0x1c4d, 0x1c4f),
    (0x1c5a, 0x1c7d),
    (0x1c80, 0x1c88),
    (0x1c90, 0x1cba),
    (0x1cbd, 0x1cbf),
    (0x1ce9, 0x1cec),
    (0x1cee, 0x1cf3),
    (0x1cf5, 0x1cf6),
    (0x1cfa, 0x1cfa),
    (0x1d00, 0x1dbf),
    (0x1e00, 0x1f15),
    (0x1f18, 0x1f1d),
    (0x1f20, 0x1f45),
    (0x1f48, 0x1f4d),
    (0x1f50, 0x1f57),
    (0x1f59, 0x1f59),
    (0x1f5b, 0x1f5b),
    (0x1f5d, 0x1f5d),
    (0x1f5f, 0x1f7d),
    (0x1f80, 0x1fb4),
    (0x1fb6, 0x1fbc),
    (0x1fbe, 0x1fbe),
    (0x1fc2, 0x1fc4),
    (0x1fc6, 0x1fcc),
    (0x1fd0, 0x1fd3),
    (0x1fd6, 0x1fdb),
    (0x1fe0, 0x1fec),
    (0x1ff2, 0x1ff4),
    (0x1ff6, 0x1ffc),
    (0x2071, 0x2071),
    (0x207f, 0x207f),
    (0x2090, 0x209c),
    (0x2102, 0x2102),
    (0x2107, 0x2107),
    (0x210a, 0x2113),
    (0x2115, 0x2115),
    (0x2119, 0x211d),
    (0x2124, 0x2124),
    (0x2126, 0x2126),
    (0x2128, 0x2128),
    (0x212a, 0x212d),
    (0x212f, 0x2139),
    (0x213c, 0x213f),
    (0x2145, 0x2149),
    (0x214e, 0x214e),
    (0x2183, 0x2184),
    (0x2c00, 0x2ce4),
    (0x2ceb, 0x2cee),
    (0x2cf2, 0x2cf3),
    (0x2d00, 0x2d25),
    (0x2d27, 0x2d27),
    (0x2d2d, 0x2d2d),
    (0x2d30, 0x2d67),
    (0x2d6f, 0x2d6f),
    (0x2d80, 0x2d96),
    (0x2da0, 0x2da6),
    (0x2da8, 0x2dae),
    (0x2db0, 0x2db6),
    (0x2db8, 0x2dbe),
    (0x2dc0, 0x2dc6),
    (0x2dc8, 0x2dce),
    (0x2dd0, 0x2dd6),
    (0x2dd8, 0x2dde),
    (0x2e2f, 0x2e2f),
    (0x3005, 0x3006),
    (0x3031, 0x3035),
    (0x303b, 0x303c),
    (0x3041, 0x3096),
    (0x309d, 0x309f),
    (0x30a1, 0x30fa),
    (0x30fc, 0x30ff),
    (0x3105, 0x312f),
    (0x3131, 0x318e),
    (0x31a0, 0x31bf),
    (0x31f0, 0x31ff),
    (0x3400, 0x4dbf),
    (0x4e00, 0xa48c),
    (0xa4d0, 0xa4fd),
    (0xa500, 0xa60c),
    (0xa610, 0xa61f),
    (0xa62a, 0xa62b),
    (0xa640, 0xa66e),
    (0xa67f, 0xa69d),
    (0xa6a0, 0xa6e5),
    (0xa717, 0xa71f),
    (0xa722, 0xa788),
    (0xa78b, 0xa7ca),
    (0xa7d0, 0xa7d1),
    (0xa7d3, 0xa7d3),
    (0xa7d5, 0xa7d9),
    (0xa7f2, 0xa801),
    (0xa803, 0xa805),
    (0xa807, 0xa80a),
    (0xa80c, 0xa822),
    (0xa840, 0xa873),
    (0xa882, 0xa8b3),
    (0xa8f2, 0xa8f7),
    (0xa8fb, 0xa8fb),
    (0xa8fd, 0xa8fe),
    (0xa90a, 0xa925),
    (0xa930, 0xa946),
    (0xa960, 0xa97c),
    (0xa984, 0xa9b2),
    (0xa9cf, 0xa9cf),
    (0xa9e0, 0xa9e4),
    (0xa9e6, 0xa9ef),
    (0xa9fa, 0xa9fe),
    (0xaa00, 0xaa28),
    (0xaa40, 0xaa42),
    (0xaa44, 0xaa4b),
    (0xaa60, 0xaa76),
    (0xaa7a, 0xaa7a),
    (0xaa7e, 0xaaaf),
    (0xaab1, 0xaab1),
    (0xaab5, 0xaab6),
    (0xaab9, 0xaabd),
    (0xaac0, 0xaac0),
    (0xaac2, 0xaac2),
    (0xaadb, 0xaadd),
    (0xaae0, 0xaaea),
    (0xaaf2, 0xaaf4),
    (0xab01, 0xab06),
    (0xab09, 0xab0e),
    (0xab11, 0xab16),
    (0xab20, 0xab26),
    (0xab28, 0xab2e),
    (0xab30, 0xab5a),
    (0xab5c, 0xab69),
    (0xab70, 0xabe2),
    (0xac00, 0xd7a3),
    (0xd7b0, 0xd7c6),
    (0xd7cb, 0xd7fb),
    (0xf900, 0xfa6d),
    (0xfa70, 0xfad9),
    (0xfb00, 0xfb06),
    (0xfb13, 0xfb17),
    (0xfb1d, 0xfb1d),
    (0xfb1f, 0xfb28),
    (0xfb2a, 0xfb36),
    (0xfb38, 0xfb3c),
    (0xfb3e, 0xfb3e),
    (0xfb40, 0xfb41),
    (0xfb43, 0xfb44),
    (0xfb46, 0xfbb1),
    (0xfbd3, 0xfd3d),
    (0xfd50, 0xfd8f),
    (0xfd92, 0xfdc7),
    (0xfdf0, 0xfdfb),
    (0xfe70, 0xfe74),
    (0xfe76, 0xfefc),
    (0xff21, 0xff3a),
    (0xff41, 0xff5a),
    (0xff66, 0xffbe),
    (0xffc2, 0xffc7),
    (0xffca, 0xffcf),
    (0xffd2, 0xffd7),
    (0xffda, 0xffdc),
    (0x10000, 0x1000b),
    (0x1000d, 0x10026),
    (0x10028, 0x1003a),
    (0x1003c, 0x1003d),
    (0x1003f, 0x1004d),
    (0x10050, 0x1005d),
    (0x10080, 0x100fa),
    (0x10280, 0x1029c),
    (0x102a0, 0x102d0),
    (0x10300, 0x1031f),
    (0x1032d, 0x10340),
    (0x10342, 0x10349),
    (0x10350, 0x10375),
    (0x10380, 0x1039d),
    (0x103a0, 0x103c3),
    (0x103c8, 0x103cf),
    (0x10400, 0x1049d),
    (0x104b0, 0x104d3),
    (0x104d8, 0x104fb),
    (0x10500, 0x10527),
    (0x10530, 0x10563),
    (0x10570, 0x1057a),
    (0x1057c, 0x1058a),
    (0x1058c, 0x10592),
    (0x10594, 0x10595),
    (0x10597, 0x105a1),
    (0x105a3, 0x105b1),
    (0x105b3, 0x105b9),
    (0x105bb, 0x105bc),
    (0x10600, 0x10736),
    (0x10740, 0x10755),
    (0x10760, 0x10767),
    (0x10780, 0x10785),
    (0x10787, 0x107b0),
    (0x107b2, 0x107ba),
    (0x10800, 0x10805),
    (0x10808, 0x10808),
    (0x1080a, 0x10835),
    (0x10837, 0x10838),
    (0x1083c, 0x1083c),
    (0x1083f, 0x10855),
    (0x10860, 0x10876),
    (0x10880, 0x1089e),
    (0x108e0, 0x108f2),
    (0x108f4, 0x108f5),
    (0x10900, 0x10915),
    (0x10920, 0x10939),
    (0x10980, 0x109b7),
    (0x109be, 0x109bf),
    (0x10a00, 0x10a00),
    (0x10a10, 0x10a13),
    (0x10a15, 0x10a17),
    (0x10a19, 0x10a35),
    (0x10a60, 0x10a7c),
    (0x10a80, 0x10a9c),
    (0x10ac0, 0x10ac7),
    (0x10ac9, 0x10ae4),
    (0x10b00, 0x10b35),
    (0x10b40, 0x10b55),
    (0x10b60, 0x10b72),
    (0x10b80, 0x10b91),
    (0x10c00, 0x10c48),
    (0x10c80, 0x10cb2),
    (0x10cc0, 0x10cf2),
    (0x10d00, 0x10d23),
    (0x10e80, 0x10ea9),
    (0x10eb0, 0x10eb1),
    (0x10f00, 0x10f1c),
    (0x10f27, 0x10f27),
    (0x10f30, 0x10f45),
    (0x10f70, 0x10f81),
    (0x10fb0, 0x10fc4),
    (0x10fe0, 0x10ff6),
    (0x11003, 0x11037),
    (0x11071, 0x11072),
    (0x11075, 0x11075),
    (0x11083, 0x110af),
    (0x110d0, 0x110e8),
    (0x11103, 0x11126),
    (0x11144, 0x11144),
    (0x11147, 0x11147),
    (0x11150, 0x11172),
    (0x11176, 0x11176),
    (0x11183, 0x111b2),
    (0x111c1, 0x111c4),
    (0x111da, 0x111da),
    (0x111dc, 0x111dc),
    (0x11200, 0x11211),
    (0x11213, 0x1122b),
    (0x1123f, 0x11240),
    (0x11280, 0x11286),
    (0x11288, 0x11288),
    (0x1128a, 0x1128d),
    (0x1128f, 0x1129d),
    (0x1129f, 0x112a8),
    (0x112b0, 0x112de),
    (0x11305, 0x1130c),
    (0x1130f, 0x11310),
    (0x11313, 0x11328),
    (0x1132a, 0x11330),
    (0x11332, 0x11333),
    (0x11335, 0x11339),
    (0x1133d, 0x1133d),
    (0x11350, 0x11350),
    (0x1135d, 0x11361),
    (0x11400, 0x11434),
    (0x11447, 0x1144a),
    (0x1145f, 0x11461),
    (0x11480, 0x114af),
    (0x114c4, 0x114c5),
    (0x114c7, 0x114c7),
    (0x11580, 0x115ae),
    (0x115d8, 0x115db),
    (0x11600, 0x1162f),
    (0x11644, 0x11644),
    (0x11680, 0x116aa),
    (0x116b8, 0x116b8),
    (0x11700, 0x1171a),
    (0x11740, 0x11746),
    (0x11800, 0x1182b),
    (0x118a0, 0x118df),
    (0x118ff, 0x11906),
    (0x11909, 0x11909),
    (0x1190c, 0x11913),
    (0x11915, 0x11916),
    (0x11918, 0x1192f),
    (0x1193f, 0x1193f),
    (0x11941, 0x11941),
    (0x119a0, 0x119a7),
    (0x119aa, 0x119d0),
    (0x119e1, 0x119e1),
    (0x119e3, 0x119e3),
    (0x11a00, 0x11a00),
    (0x11a0b, 0x11a32),
    (0x11a3a, 0x11a3a),
    (0x11a50, 0x11a50),
    (0x11a5c, 0x11a89),
    (0x11a9d, 0x11a9d),
    (0x11ab0, 0x11af8),
    (0x11c00, 0x11c08),
    (0x11c0a, 0x11c2e),
    (0x11c40, 0x11c40),
    (0x11c72, 0x11c8f),
    (0x11d00, 0x11d06),
    (0x11d08, 0x11d09),
    (0x11d0b, 0x11d30),
    (0x11d46, 0x11d46),
    (0x11d60, 0x11d65),
    (0x11d67, 0x11d68),
    (0x11d6a, 0x11d89),
    (0x11d98, 0x11d98),
    (0x11ee0, 0x11ef2),
    (0x11f02, 0x11f02),
    (0x11f04, 0x11f10),
    (0x11f12, 0x11f33),
    (0x11fb0, 0x11fb0),
    (0x12000, 0x12399),
    (0x12480, 0x12543),
    (0x12f90, 0x12ff0),
    (0x13000, 0x1342f),
    (0x13441, 0x13446),
    (0x14400, 0x14646),
    (0x16800, 0x16a38),
    (0x16a40, 0x16a5e),
    (0x16a70, 0x16abe),
    (0x16ad0, 0x16aed),
    (0x16b00, 0x16b2f),
    (0x16b40, 0x16b43),
    (0x16b63, 0x16b77),
    (0x16b7d, 0x16b8f),
    (0x16e40, 0x16e7f),
    (0x16f00, 0x16f4a),
    (0x16f50, 0x16f50),
    (0x16f93, 0x16f9f),
    (0x16fe0, 0x16fe1),
    (0x16fe3, 0x16fe3),
    (0x17000, 0x187f7),
    (0x18800, 0x18cd5),
    (0x18d00, 0x18d08),
    (0x1aff0, 0x1aff3),
    (0x1aff5, 0x1affb),
    (0x1affd, 0x1affe),
    (0x1b000, 0x1b122),
    (0x1b132, 0x1b132),
    (0x1b150, 0x1b152),
    (0x1b155, 0x1b155),
    (0x1b164, 0x1b167),
    (0x1b170, 0x1b2fb),
    (0x1bc00, 0x1bc6a),
    (0x1bc70, 0x1bc7c),
    (0x1bc80, 0x1bc88),
    (0x1bc90, 0x1bc99),
    (0x1d400, 0x1d454),
    (0x1d456, 0x1d49c),
    (0x1d49e, 0x1d49f),
    (0x1d4a2, 0x1d4a2),
    (0x1d4a5, 0x1d4a6),
    (0x1d4a9, 0x1d4ac),
    (0x1d4ae, 0x1d4b9),
    (0x1d4bb, 0x1d4bb),
    (0x1d4bd, 0x1d4c3),
    (0x1d4c5, 0x1d505),
    (0x1d507, 0x1d50a),
    (0x1d50d, 0x1d514),
    (0x1d516, 0x1d51c),
    (0x1d51e, 0x1d539),
    (0x1d53b, 0x1d53e),
    (0x1d540, 0x1d544),
    (0x1d546, 0x1d546),
    (0x1d54a, 0x1d550),
    (0x1d552, 0x1d6a5),
    (0x1d6a8, 0x1d6c0),
    (0x1d6c2, 0x1d6da),
    (0x1d6dc, 0x1d6fa),
    (0x1d6fc, 0x1d714),
    (0x1d716, 0x1d734),
    (0x1d736, 0x1d74e),
    (0x1d750, 0x1d76e),
    (0x1d770, 0x1d788),
    (0x1d78a, 0x1d7a8),
    (0x1d7aa, 0x1d7c2),
    (0x1d7c4, 0x1d7cb),
    (0x1df00, 0x1df1e),
    (0x1df25, 0x1df2a),
    (0x1e030, 0x1e06d),
    (0x1e100, 0x1e12c),
    (0x1e137, 0x1e13d),
    (0x1e14e, 0x1e14e),
    (0x1e290, 0x1e2ad),
    (0x1e2c0, 0x1e2eb),
    (0x1e4d0, 0x1e4eb),
    (0x1e7e0, 0x1e7e6),
    (0x1e7e8, 0x1e7eb),
    (0x1e7ed, 0x1e7ee),
    (0x1e7f0, 0x1e7fe),
    (0x1e800, 0x1e8c4),
    (0x1e900, 0x1e943),
    (0x1e94b, 0x1e94b),
    (0x1ee00, 0x1ee03),
    (0x1ee05, 0x1ee1f),
    (0x1ee21, 0x1ee22),
    (0x1ee24, 0x1ee24),
    (0x1ee27, 0x1ee27),
    (0x1ee29, 0x1ee32),
    (0x1ee34, 0x1ee37),
    (0x1ee39, 0x1ee39),
    (0x1ee3b, 0x1ee3b),
    (0x1ee42, 0x1ee42),
    (0x1ee47, 0x1ee47),
    (0x1ee49, 0x1ee49),
    (0x1ee4b, 0x1ee4b),
    (0x1ee4d, 0x1ee4f),
    (0x1ee51, 0x1ee52),
    (0x1ee54, 0x1ee54),
    (0x1ee57, 0x1ee57),
    (0x1ee59, 0x1ee59),
    (0x1ee5b, 0x1ee5b),
    (0x1ee5d, 0x1ee5d),
    (0x1ee5f, 0x1ee5f),
    (0x1ee61, 0x1ee62),
    (0x1ee64, 0x1ee64),
    (0x1ee67, 0x1ee6a),
    (0x1ee6c, 0x1ee72),
    (0x1ee74, 0x1ee77),
    (0x1ee79, 0x1ee7c),
    (0x1ee7e, 0x1ee7e),
    (0x1ee80, 0x1ee89),
    (0x1ee8b, 0x1ee9b),
    (0x1eea1, 0x1eea3),
    (0x1eea5, 0x1eea9),
    (0x1eeab, 0x1eebb),
    (0x20000, 0x2a6df),
    (0x2a700, 0x2b739),
    (0x2b740, 0x2b81d),
    (0x2b820, 0x2cea1),
    (0x2ceb0, 0x2ebe0),
    (0x2f800, 0x2fa1d),
    (0x30000, 0x3134a),
    (0x31350, 0x323af),
];

const PY_DECIMAL: [(u32, u32); 63] = [
    (0x660, 0x669),
    (0x6f0, 0x6f9),
    (0x7c0, 0x7c9),
    (0x966, 0x96f),
    (0x9e6, 0x9ef),
    (0xa66, 0xa6f),
    (0xae6, 0xaef),
    (0xb66, 0xb6f),
    (0xbe6, 0xbef),
    (0xc66, 0xc6f),
    (0xce6, 0xcef),
    (0xd66, 0xd6f),
    (0xde6, 0xdef),
    (0xe50, 0xe59),
    (0xed0, 0xed9),
    (0xf20, 0xf29),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x17e0, 0x17e9),
    (0x1810, 0x1819),
    (0x1946, 0x194f),
    (0x19d0, 0x19d9),
    (0x1a80, 0x1a89),
    (0x1a90, 0x1a99),
    (0x1b50, 0x1b59),
    (0x1bb0, 0x1bb9),
    (0x1c40, 0x1c49),
    (0x1c50, 0x1c59),
    (0xa620, 0xa629),
    (0xa8d0, 0xa8d9),
    (0xa900, 0xa909),
    (0xa9d0, 0xa9d9),
    (0xa9f0, 0xa9f9),
    (0xaa50, 0xaa59),
    (0xabf0, 0xabf9),
    (0xff10, 0xff19),
    (0x104a0, 0x104a9),
    (0x10d30, 0x10d39),
    (0x11066, 0x1106f),
    (0x110f0, 0x110f9),
    (0x11136, 0x1113f),
    (0x111d0, 0x111d9),
    (0x112f0, 0x112f9),
    (0x11450, 0x11459),
    (0x114d0, 0x114d9),
    (0x11650, 0x11659),
    (0x116c0, 0x116c9),
    (0x11730, 0x11739),
    (0x118e0, 0x118e9),
    (0x11950, 0x11959),
    (0x11c50, 0x11c59),
    (0x11d50, 0x11d59),
    (0x11da0, 0x11da9),
    (0x11f50, 0x11f59),
    (0x16a60, 0x16a69),
    (0x16ac0, 0x16ac9),
    (0x16b50, 0x16b59),
    (0x1d7ce, 0x1d7ff),
    (0x1e140, 0x1e149),
    (0x1e2f0, 0x1e2f9),
    (0x1e4f0, 0x1e4f9),
    (0x1e950, 0x1e959),
    (0x1fbf0, 0x1fbf9),
];

const PY_DIGIT: [(u32, u32); 82] = [
    (0xb2, 0xb3),
    (0xb9, 0xb9),
    (0x660, 0x669),
    (0x6f0, 0x6f9),
    (0x7c0, 0x7c9),
    (0x966, 0x96f),
    (0x9e6, 0x9ef),
    (0xa66, 0xa6f),
    (0xae6, 0xaef),
    (0xb66, 0xb6f),
    (0xbe6, 0xbef),
    (0xc66, 0xc6f),
    (0xce6, 0xcef),
    (0xd66, 0xd6f),
    (0xde6, 0xdef),
    (0xe50, 0xe59),
    (0xed0, 0xed9),
    (0xf20, 0xf29),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x1371),
    (0x17e0, 0x17e9),
    (0x1810, 0x1819),
    (0x1946, 0x194f),
    (0x19d0, 0x19da),
    (0x1a80, 0x1a89),
    (0x1a90, 0x1a99),
    (0x1b50, 0x1b59),
    (0x1bb0, 0x1bb9),
    (0x1c40, 0x1c49),
    (0x1c50, 0x1c59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247c),
    (0x2488, 0x2490),
    (0x24ea, 0x24ea),
    (0x24f5, 0x24fd),
    (0x24ff, 0x24ff),
    (0x2776, 0x277e),
    (0x2780, 0x2788),
    (0x278a, 0x2792),
    (0xa620, 0xa629),
    (0xa8d0, 0xa8d9),
    (0xa900, 0xa909),
    (0xa9d0, 0xa9d9),
    (0xa9f0, 0xa9f9),
    (0xaa50, 0xaa59),
    (0xabf0, 0xabf9),
    (0xff10, 0xff19),
    (0x104a0, 0x104a9),
    (0x10a40, 0x10a43),
    (0x10d30, 0x10d39),
    (0x10e60, 0x10e68),
    (0x11052, 0x1105a),
    (0x11066, 0x1106f),
    (0x110f0, 0x110f9),
    (0x11136, 0x1113f),
    (0x111d0, 0x111d9),
    (0x112f0, 0x112f9),
    (0x11450, 0x11459),
    (0x114d0, 0x114d9),
    (0x11650, 0x11659),
    (0x116c0, 0x116c9),
    (0x11730, 0x11739),
    (0x118e0, 0x118e9),
    (0x11950, 0x11959),
    (0x11c50, 0x11c59),
    (0x11d50, 0x11d59),
    (0x11da0, 0x11da9),
    (0x11f50, 0x11f59),
    (0x16a60, 0x16a69),
    (0x16ac0, 0x16ac9),
    (0x16b50, 0x16b59),
    (0x1d7ce, 0x1d7ff),
    (0x1e140, 0x1e149),
    (0x1e2f0, 0x1e2f9),
    (0x1e4f0, 0x1e4f9),
    (0x1e950, 0x1e959),
    (0x1f100, 0x1f10a),
    (0x1fbf0, 0x1fbf9),
];

const PY_NUMERIC: [(u32, u32); 208] = [
    (0xb2, 0xb3),
    (0xb9, 0xb9),
    (0xbc, 0xbe),
    (0x660, 0x669),
    (0x6f0, 0x6f9),
    (0x7c0, 0x7c9),
    (0x966, 0x96f),
    (0x9e6, 0x9ef),
    (0x9f4, 0x9f9),
    (0xa66, 0xa6f),
    (0xae6, 0xaef),
    (0xb66, 0xb6f),
    (0xb72, 0xb77),
    (0xbe6, 0xbf2),
    (0xc66, 0xc6f),
    (0xc78, 0xc7e),
    (0xce6, 0xcef),
    (0xd58, 0xd5e),
    (0xd66, 0xd78),
    (0xde6, 0xdef),
    (0xe50, 0xe59),
    (0xed0, 0xed9),
    (0xf20, 0xf33),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x137c),
    (0x16ee, 0x16f0),
    (0x17e0, 0x17e9),
    (0x17f0, 0x17f9),
    (0x1810, 0x1819),
    (0x1946, 0x194f),
    (0x19d0, 0x19da),
    (0x1a80, 0x1a89),
    (0x1a90, 0x1a99),
    (0x1b50, 0x1b59),
    (0x1bb0, 0x1bb9),
    (0x1c40, 0x1c49),
    (0x1c50, 0x1c59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2150, 0x2182),
    (0x2185, 0x2189),
    (0x2460, 0x249b),
    (0x24ea, 0x24ff),
    (0x2776, 0x2793),
    (0x2cfd, 0x2cfd),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303a),
    (0x3192, 0x3195),
    (0x3220, 0x3229),
    (0x3248, 0x324f),
    (0x3251, 0x325f),
    (0x3280, 0x3289),
    (0x32b1, 0x32bf),
    (0x3405, 0x3405),
    (0x3483, 0x3483),
    (0x382a, 0x382a),
    (0x3b4d, 0x3b4d),
    (0x4e00, 0x4e00),
    (0x4e03, 0x4e03),
    (0x4e07, 0x4e07),
    (0x4e09, 0x4e09),
    (0x4e5d, 0x4e5d),
    (0x4e8c, 0x4e8c),
    (0x4e94, 0x4e94),
    (0x4e96, 0x4e96),
    (0x4ebf, 0x4ec0),
    (0x4edf, 0x4edf),
    (0x4ee8, 0x4ee8),
    (0x4f0d, 0x4f0d),
    (0x4f70, 0x4f70),
    (0x5104, 0x5104),
    (0x5146, 0x5146),
    (0x5169, 0x5169),
    (0x516b, 0x516b),
    (0x516d, 0x516d),
    (0x5341, 0x5341),
    (0x5343, 0x5345),
    (0x534c, 0x534c),
    (0x53c1, 0x53c4),
    (0x56db, 0x56db),
    (0x58f1, 0x58f1),
    (0x58f9, 0x58f9),
    (0x5e7a, 0x5e7a),
    (0x5efe, 0x5eff),
    (0x5f0c, 0x5f0e),
    (0x5f10, 0x5f10),
    (0x62fe, 0x62fe),
    (0x634c, 0x634c),
    (0x67d2, 0x67d2),
    (0x6f06, 0x6f06),
    (0x7396, 0x7396),
    (0x767e, 0x767e),
    (0x8086, 0x8086),
    (0x842c, 0x842c),
    (0x8cae, 0x8cae),
    (0x8cb3, 0x8cb3),
    (0x8d30, 0x8d30),
    (0x9621, 0x9621),
    (0x9646, 0x9646),
    (0x964c, 0x964c),
    (0x9678, 0x9678),
    (0x96f6, 0x96f6),
    (0xa620, 0xa629),
    (0xa6e6, 0xa6ef),
    (0xa830, 0xa835),
    (0xa8d0, 0xa8d9),
    (0xa900, 0xa909),
    (0xa9d0, 0xa9d9),
    (0xa9f0, 0xa9f9),
    (0xaa50, 0xaa59),
    (0xabf0, 0xabf9),
    (0xf96b, 0xf96b),
    (0xf973, 0xf973),
    (0xf978, 0xf978),
    (0xf9b2, 0xf9b2),
    (0xf9d1, 0xf9d1),
    (0xf9d3, 0xf9d3),
    (0xf9fd, 0xf9fd),
    (0xff10, 0xff19),
    (0x10107, 0x10133),
    (0x10140, 0x10178),
    (0x1018a, 0x1018b),
    (0x102e1, 0x102fb),
    (0x10320, 0x10323),
    (0x10341, 0x10341),
    (0x1034a, 0x1034a),
    (0x103d1, 0x103d5),
    (0x104a0, 0x104a9),
    (0x10858, 0x1085f),
    (0x10879, 0x1087f),
    (0x108a7, 0x108af),
    (0x108fb, 0x108ff),
    (0x10916, 0x1091b),
    (0x109bc, 0x109bd),
    (0x109c0, 0x109cf),
    (0x109d2, 0x109ff),
    (0x10a40, 0x10a48),
    (0x10a7d, 0x10a7e),
    (0x10a9d, 0x10a9f),
    (0x10aeb, 0x10aef),
    (0x10b58, 0x10b5f),
    (0x10b78, 0x10b7f),
    (0x10ba9, 0x10baf),
    (0x10cfa, 0x10cff),
    (0x10d30, 0x10d39),
    (0x10e60, 0x10e7e),
    (0x10f1d, 0x10f26),
    (0x10f51, 0x10f54),
    (0x10fc5, 0x10fcb),
    (0x11052, 0x1106f),
    (0x110f0, 0x110f9),
    (0x11136, 0x1113f),
    (0x111d0, 0x111d9),
    (0x111e1, 0x111f4),
    (0x112f0, 0x112f9),
    (0x11450, 0x11459),
    (0x114d0, 0x114d9),
    (0x11650, 0x11659),
    (0x116c0, 0x116c9),
    (0x11730, 0x1173b),
    (0x118e0, 0x118f2),
    (0x11950, 0x11959),
    (0x11c50, 0x11c6c),
    (0x11d50, 0x11d59),
    (0x11da0, 0x11da9),
    (0x11f50, 0x11f59),
    (0x11fc0, 0x11fd4),
    (0x12400, 0x1246e),
    (0x16a60, 0x16a69),
    (0x16ac0, 0x16ac9),
    (0x16b50, 0x16b59),
    (0x16b5b, 0x16b61),
    (0x16e80, 0x16e96),
    (0x1d2c0, 0x1d2d3),
    (0x1d2e0, 0x1d2f3),
    (0x1d360, 0x1d378),
    (0x1d7ce, 0x1d7ff),
    (0x1e140, 0x1e149),
    (0x1e2f0, 0x1e2f9),
    (0x1e4f0, 0x1e4f9),
    (0x1e8c7, 0x1e8cf),
    (0x1e950, 0x1e959),
    (0x1ec71, 0x1ecab),
    (0x1ecad, 0x1ecaf),
    (0x1ecb1, 0x1ecb4),
    (0x1ed01, 0x1ed2d),
    (0x1ed2f, 0x1ed3d),
    (0x1f100, 0x1f10c),
    (0x1fbf0, 0x1fbf9),
    (0x20001, 0x20001),
    (0x20064, 0x20064),
    (0x200e2, 0x200e2),
    (0x20121, 0x20121),
    (0x2092a, 0x2092a),
    (0x20983, 0x20983),
    (0x2098c, 0x2098c),
    (0x2099c, 0x2099c),
    (0x20aea, 0x20aea),
    (0x20afd, 0x20afd),
    (0x20b19, 0x20b19),
    (0x22390, 0x22390),
    (0x22998, 0x22998),
    (0x23b1b, 0x23b1b),
    (0x2626d, 0x2626d),
    (0x2f890, 0x2f890),
];

const PY_UNPRINTABLE: [(u32, u32); 711] = [
    (0x80, 0xa0),
    (0xad, 0xad),
    (0x378, 0x379),
    (0x380, 0x383),
    (0x38b, 0x38b),
    (0x38d, 0x38d),
    (0x3a2, 0x3a2),
    (0x530, 0x530),
    (0x557, 0x558),
    (0x58b, 0x58c),
    (0x590, 0x590),
    (0x5c8, 0x5cf),
    (0x5eb, 0x5ee),
    (0x5f5, 0x605),
    (0x61c, 0x61c),
    (0x6dd, 0x6dd),
    (0x70e, 0x70f),
    (0x74b, 0x74c),
    (0x7b2, 0x7bf),
    (0x7fb, 0x7fc),
    (0x82e, 0x82f),
    (0x83f, 0x83f),
    (0x85c, 0x85d),
    (0x85f, 0x85f),
    (0x86b, 0x86f),
    (0x88f, 0x897),
    (0x8e2, 0x8e2),
    (0x984, 0x984),
    (0x98d, 0x98e),
    (0x991, 0x992),
    (0x9a9, 0x9a9),
    (0x9b1, 0x9b1),
    (0x9b3, 0x9b5),
    (0x9ba, 0x9bb),
    (0x9c5, 0x9c6),
    (0x9c9, 0x9ca),
    (0x9cf, 0x9d6),
    (0x9d8, 0x9db),
    (0x9de, 0x9de),
    (0x9e4, 0x9e5),
    (0x9ff, 0xa00),
    (0xa04, 0xa04),
    (0xa0b, 0xa0e),
    (0xa11, 0xa12),
    (0xa29, 0xa29),
    (0xa31, 0xa31),
    (0xa34, 0xa34),
    (0xa37, 0xa37),
    (0xa3a, 0xa3b),
    (0xa3d, 0xa3d),
    (0xa43, 0xa46),
    (0xa49, 0xa4a),
    (0xa4e, 0xa50),
    (0xa52, 0xa58),
    (0xa5d, 0xa5d),
    (0xa5f, 0xa65),
    (0xa77, 0xa80),
    (0xa84, 0xa84),
    (0xa8e, 0xa8e),
    (0xa92, 0xa92),
    (0xaa9, 0xaa9),
    (0xab1, 0xab1),
    (0xab4, 0xab4),
    (0xaba, 0xabb),
    (0xac6, 0xac6),
    (0xaca, 0xaca),
    (0xace, 0xacf),
    (0xad1, 0xadf),
    (0xae4, 0xae5),
    (0xaf2, 0xaf8),
    (0xb00, 0xb00),
    (0xb04, 0xb04),
    (0xb0d, 0xb0e),
    (0xb11, 0xb12),
    (0xb29, 0xb29),
    (0xb31, 0xb31),
    (0xb34, 0xb34),
    (0xb3a, 0xb3b),
    (0xb45, 0xb46),
    (0xb49, 0xb4a),
    (0xb4e, 0xb54),
    (0xb58, 0xb5b),
    (0xb5e, 0xb5e),
    (0xb64, 0xb65),
    (0xb78, 0xb81),
    (0xb84, 0xb84),
    (0xb8b, 0xb8d),
    (0xb91, 0xb91),
    (0xb96, 0xb98),
    (0xb9b, 0xb9b),
    (0xb9d, 0xb9d),
    (0xba0, 0xba2),
    (0xba5, 0xba7),
    (0xbab, 0xbad),
    (0xbba, 0xbbd),
    (0xbc3, 0xbc5),
    (0xbc9, 0xbc9),
    (0xbce, 0xbcf),
    (0xbd1, 0xbd6),
    (0xbd8, 0xbe5),
    (0xbfb, 0xbff),
    (0xc0d, 0xc0d),
    (0xc11, 0xc11),
    (0xc29, 0xc29),
    (0xc3a, 0xc3b),
    (0xc45, 0xc45),
    (0xc49, 0xc49),
    (0xc4e, 0xc54),
    (0xc57, 0xc57),
    (0xc5b, 0xc5c),
    (0xc5e, 0xc5f),
    (0xc64, 0xc65),
    (0xc70, 0xc76),
    (0xc8d, 0xc8d),
    (0xc91, 0xc91),
    (0xca9, 0xca9),
    (0xcb4, 0xcb4),
    (0xcba, 0xcbb),
    (0xcc5, 0xcc5),
    (0xcc9, 0xcc9),
    (0xcce, 0xcd4),
    (0xcd7, 0xcdc),
    (0xcdf, 0xcdf),
    (0xce4, 0xce5),
    (0xcf0, 0xcf0),
    (0xcf4, 0xcff),
    (0xd0d, 0xd0d),
    (0xd11, 0xd11),
    (0xd45, 0xd45),
    (0xd49, 0xd49),
    (0xd50, 0xd53),
    (0xd64, 0xd65),
    (0xd80, 0xd80),
    (0xd84, 0xd84),
    (0xd97, 0xd99),
    (0xdb2, 0xdb2),
    (0xdbc, 0xdbc),
    (0xdbe, 0xdbf),
    (0xdc7, 0xdc9),
    (0xdcb, 0xdce),
    (0xdd5, 0xdd5),
    (0xdd7, 0xdd7),
    (0xde0, 0xde5),
    (0xdf0, 0xdf1),
    (0xdf5, 0xe00),
    (0xe3b, 0xe3e),
    (0xe5c, 0xe80),
    (0xe83, 0xe83),
    (0xe85, 0xe85),
    (0xe8b, 0xe8b),
    (0xea4, 0xea4),
    (0xea6, 0xea6),
    (0xebe, 0xebf),
    (0xec5, 0xec5),
    (0xec7, 0xec7),
    (0xecf, 0xecf),
    (0xeda, 0xedb),
    (0xee0, 0xeff),
    (0xf48, 0xf48),
    (0xf6d, 0xf70),
    (0xf98, 0xf98),
    (0xfbd, 0xfbd),
    (0xfcd, 0xfcd),
    (0xfdb, 0xfff),
    (0x10c6, 0x10c6),
    (0x10c8, 0x10cc),
    (0x10ce, 0x10cf),
    (0x1249, 0x1249),
    (0x124e, 0x124f),
    (0x1257, 0x1257),
    (0x1259, 0x1259),
    (0x125e, 0x125f),
    (0x1289, 0x1289),
    (0x128e, 0x128f),
    (0x12b1, 0x12b1),
    (0x12b6, 0x12b7),
    (0x12bf, 0x12bf),
    (0x12c1, 0x12c1),
    (0x12c6, 0x12c7),
    (0x12d7, 0x12d7),
    (0x1311, 0x1311),
    (0x1316, 0x1317),
    (0x135b, 0x135c),
    (0x137d, 0x137f),
    (0x139a, 0x139f),
    (0x13f6, 0x13f7),
    (0x13fe, 0x13ff),
    (0x1680, 0x1680),
    (0x169d, 0x169f),
    (0x16f9, 0x16ff),
    (0x1716, 0x171e),
    (0x1737, 0x173f),
    (0x1754, 0x175f),
    (0x176d, 0x176d),
    (0x1771, 0x1771),
    (0x1774, 0x177f),
    (0x17de, 0x17df),
    (0x17ea, 0x17ef),
    (0x17fa, 0x17ff),
    (0x180e, 0x180e),
    (0x181a, 0x181f),
    (0x1879, 0x187f),
    (0x18ab, 0x18af),
    (0x18f6, 0x18ff),
    (0x191f, 0x191f),
    (0x192c, 0x192f),
    (0x193c, 0x193f),
    (0x1941, 0x1943),
    (0x196e, 0x196f),
    (0x1975, 0x197f),
    (0x19ac, 0x19af),
    (0x19ca, 0x19cf),
    (0x19db, 0x19dd),
    (0x1a1c, 0x1a1d),
    (0x1a5f, 0x1a5f),
    (0x1a7d, 0x1a7e),
    (0x1a8a, 0x1a8f),
    (0x1a9a, 0x1a9f),
    (0x1aae, 0x1aaf),
    (0x1acf, 0x1aff),
    (0x1b4d, 0x1b4f),
    (0x1b7f, 0x1b7f),
    (0x1bf4, 0x1bfb),
    (0x1c38, 0x1c3a),
    (0x1c4a, 0x1c4c),
    (0x1c89, 0x1c8f),
    (0x1cbb, 0x1cbc),
    (0x1cc8, 0x1ccf),
    (0x1cfb, 0x1cff),
    (0x1f16, 0x1f17),
    (0x1f1e, 0x1f1f),
    (0x1f46, 0x1f47),
    (0x1f4e, 0x1f4f),
    (0x1f58, 0x1f58),
    (0x1f5a, 0x1f5a),
    (0x1f5c, 0x1f5c),
    (0x1f5e, 0x1f5e),
    (0x1f7e, 0x1f7f),
    (0x1fb5, 0x1fb5),
    (0x1fc5, 0x1fc5),
    (0x1fd4, 0x1fd5),
    (0x1fdc, 0x1fdc),
    (0x1ff0, 0x1ff1),
    (0x1ff5, 0x1ff5),
    (0x1fff, 0x200f),
    (0x2028, 0x202f),
    (0x205f, 0x206f),
    (0x2072, 0x2073),
    (0x208f, 0x208f),
    (0x209d, 0x209f),
    (0x20c1, 0x20cf),
    (0x20f1, 0x20ff),
    (0x218c, 0x218f),
    (0x2427, 0x243f),
    (0x244b, 0x245f),
    (0x2b74, 0x2b75),
    (0x2b96, 0x2b96),
    (0x2cf4, 0x2cf8),
    (0x2d26, 0x2d26),
    (0x2d28, 0x2d2c),
    (0x2d2e, 0x2d2f),
    (0x2d68, 0x2d6e),
    (0x2d71, 0x2d7e),
    (0x2d97, 0x2d9f),
    (0x2da7, 0x2da7),
    (0x2daf, 0x2daf),
    (0x2db7, 0x2db7),
    (0x2dbf, 0x2dbf),
    (0x2dc7, 0x2dc7),
    (0x2dcf, 0x2dcf),
    (0x2dd7, 0x2dd7),
    (0x2ddf, 0x2ddf),
    (0x2e5e, 0x2e7f),
    (0x2e9a, 0x2e9a),
    (0x2ef4, 0x2eff),
    (0x2fd6, 0x2fef),
    (0x2ffc, 0x3000),
    (0x3040, 0x3040),
    (0x3097, 0x3098),
    (0x3100, 0x3104),
    (0x3130, 0x3130),
    (0x318f, 0x318f),
    (0x31e4, 0x31ef),
    (0x321f, 0x321f),
    (0xa48d, 0xa48f),
    (0xa4c7, 0xa4cf),
    (0xa62c, 0xa63f),
    (0xa6f8, 0xa6ff),
    (0xa7cb, 0xa7cf),
    (0xa7d2, 0xa7d2),
    (0xa7d4, 0xa7d4),
    (0xa7da, 0xa7f1),
    (0xa82d, 0xa82f),
    (0xa83a, 0xa83f),
    (0xa878, 0xa87f),
    (0xa8c6, 0xa8cd),
    (0xa8da, 0xa8df),
    (0xa954, 0xa95e),
    (0xa97d, 0xa97f),
    (0xa9ce, 0xa9ce),
    (0xa9da, 0xa9dd),
    (0xa9ff, 0xa9ff),
    (0xaa37, 0xaa3f),
    (0xaa4e, 0xaa4f),
    (0xaa5a, 0xaa5b),
    (0xaac3, 0xaada),
    (0xaaf7, 0xab00),
    (0xab07, 0xab08),
    (0xab0f, 0xab10),
    (0xab17, 0xab1f),
    (0xab27, 0xab27),
    (0xab2f, 0xab2f),
    (0xab6c, 0xab6f),
    (0xabee, 0xabef),
    (0xabfa, 0xabff),
    (0xd7a4, 0xd7af),
    (0xd7c7, 0xd7ca),
    (0xd7fc, 0xf8ff),
    (0xfa6e, 0xfa6f),
    (0xfada, 0xfaff),
    (0xfb07, 0xfb12),
    (0xfb18, 0xfb1c),
    (0xfb37, 0xfb37),
    (0xfb3d, 0xfb3d),
    (0xfb3f, 0xfb3f),
    (0xfb42, 0xfb42),
    (0xfb45, 0xfb45),
    (0xfbc3, 0xfbd2),
    (0xfd90, 0xfd91),
    (0xfdc8, 0xfdce),
    (0xfdd0, 0xfdef),
    (0xfe1a, 0xfe1f),
    (0xfe53, 0xfe53),
    (0xfe67, 0xfe67),
    (0xfe6c, 0xfe6f),
    (0xfe75, 0xfe75),
    (0xfefd, 0xff00),
    (0xffbf, 0xffc1),
    (0xffc8, 0xffc9),
    (0xffd0, 0xffd1),
    (0xffd8, 0xffd9),
    (0xffdd, 0xffdf),
    (0xffe7, 0xffe7),
    (0xffef, 0xfffb),
    (0xfffe, 0xffff),
    (0x1000c, 0x1000c),
    (0x10027, 0x10027),
    (0x1003b, 0x1003b),
    (0x1003e, 0x1003e),
    (0x1004e, 0x1004f),
    (0x1005e, 0x1007f),
    (0x100fb, 0x100ff),
    (0x10103, 0x10106),
    (0x10134, 0x10136),
    (0x1018f, 0x1018f),
    (0x1019d, 0x1019f),
    (0x101a1, 0x101cf),
    (0x101fe, 0x1027f),
    (0x1029d, 0x1029f),
    (0x102d1, 0x102df),
    (0x102fc, 0x102ff),
    (0x10324, 0x1032c),
    (0x1034b, 0x1034f),
    (0x1037b, 0x1037f),
    (0x1039e, 0x1039e),
    (0x103c4, 0x103c7),
    (0x103d6, 0x103ff),
    (0x1049e, 0x1049f),
    (0x104aa, 0x104af),
    (0x104d4, 0x104d7),
    (0x104fc, 0x104ff),
    (0x10528, 0x1052f),
    (0x10564, 0x1056e),
    (0x1057b, 0x1057b),
    (0x1058b, 0x1058b),
    (0x10593, 0x10593),
    (0x10596, 0x10596),
    (0x105a2, 0x105a2),
    (0x105b2, 0x105b2),
    (0x105ba, 0x105ba),
    (0x105bd, 0x105ff),
    (0x10737, 0x1073f),
    (0x10756, 0x1075f),
    (0x10768, 0x1077f),
    (0x10786, 0x10786),
    (0x107b1, 0x107b1),
    (0x107bb, 0x107ff),
    (0x10806, 0x10807),
    (0x10809, 0x10809),
    (0x10836, 0x10836),
    (0x10839, 0x1083b),
    (0x1083d, 0x1083e),
    (0x10856, 0x10856),
    (0x1089f, 0x108a6),
    (0x108b0, 0x108df),
    (0x108f3, 0x108f3),
    (0x108f6, 0x108fa),
    (0x1091c, 0x1091e),
    (0x1093a, 0x1093e),
    (0x10940, 0x1097f),
    (0x109b8, 0x109bb),
    (0x109d0, 0x109d1),
    (0x10a04, 0x10a04),
    (0x10a07, 0x10a0b),
    (0x10a14, 0x10a14),
    (0x10a18, 0x10a18),
    (0x10a36, 0x10a37),
    (0x10a3b, 0x10a3e),
    (0x10a49, 0x10a4f),
    (0x10a59, 0x10a5f),
    (0x10aa0, 0x10abf),
    (0x10ae7, 0x10aea),
    (0x10af7, 0x10aff),
    (0x10b36, 0x10b38),
    (0x10b56, 0x10b57),
    (0x10b73, 0x10b77),
    (0x10b92, 0x10b98),
    (0x10b9d, 0x10ba8),
    (0x10bb0, 0x10bff),
    (0x10c49, 0x10c7f),
    (0x10cb3, 0x10cbf),
    (0x10cf3, 0x10cf9),
    (0x10d28, 0x10d2f),
    (0x10d3a, 0x10e5f),
    (0x10e7f, 0x10e7f),
    (0x10eaa, 0x10eaa),
    (0x10eae, 0x10eaf),
    (0x10eb2, 0x10efc),
    (0x10f28, 0x10f2f),
    (0x10f5a, 0x10f6f),
    (0x10f8a, 0x10faf),
    (0x10fcc, 0x10fdf),
    (0x10ff7, 0x10fff),
    (0x1104e, 0x11051),
    (0x11076, 0x1107e),
    (0x110bd, 0x110bd),
    (0x110c3, 0x110cf),
    (0x110e9, 0x110ef),
    (0x110fa, 0x110ff),
    (0x11135, 0x11135),
    (0x11148, 0x1114f),
    (0x11177, 0x1117f),
    (0x111e0, 0x111e0),
    (0x111f5, 0x111ff),
    (0x11212, 0x11212),
    (0x11242, 0x1127f),
    (0x11287, 0x11287),
    (0x11289, 0x11289),
    (0x1128e, 0x1128e),
    (0x1129e, 0x1129e),
    (0x112aa, 0x112af),
    (0x112eb, 0x112ef),
    (0x112fa, 0x112ff),
    (0x11304, 0x11304),
    (0x1130d, 0x1130e),
    (0x11311, 0x11312),
    (0x11329, 0x11329),
    (0x11331, 0x11331),
    (0x11334, 0x11334),
    (0x1133a, 0x1133a),
    (0x11345, 0x11346),
    (0x11349, 0x1134a),
    (0x1134e, 0x1134f),
    (0x11351, 0x11356),
    (0x11358, 0x1135c),
    (0x11364, 0x11365),
    (0x1136d, 0x1136f),
    (0x11375, 0x113ff),
    (0x1145c, 0x1145c),
    (0x11462, 0x1147f),
    (0x114c8, 0x114cf),
    (0x114da, 0x1157f),
    (0x115b6, 0x115b7),
    (0x115de, 0x115ff),
    (0x11645, 0x1164f),
    (0x1165a, 0x1165f),
    (0x1166d, 0x1167f),
    (0x116ba, 0x116bf),
    (0x116ca, 0x116ff),
    (0x1171b, 0x1171c),
    (0x1172c, 0x1172f),
    (0x11747, 0x117ff),
    (0x1183c, 0x1189f),
    (0x118f3, 0x118fe),
    (0x11907, 0x11908),
    (0x1190a, 0x1190b),
    (0x11914, 0x11914),
    (0x11917, 0x11917),
    (0x11936, 0x11936),
    (0x11939, 0x1193a),
    (0x11947, 0x1194f),
    (0x1195a, 0x1199f),
    (0x119a8, 0x119a9),
    (0x119d8, 0x119d9),
    (0x119e5, 0x119ff),
    (0x11a48, 0x11a4f),
    (0x11aa3, 0x11aaf),
    (0x11af9, 0x11aff),
    (0x11b0a, 0x11bff),
    (0x11c09, 0x11c09),
    (0x11c37, 0x11c37),
    (0x11c46, 0x11c4f),
    (0x11c6d, 0x11c6f),
    (0x11c90, 0x11c91),
    (0x11ca8, 0x11ca8),
    (0x11cb7, 0x11cff),
    (0x11d07, 0x11d07),
    (0x11d0a, 0x11d0a),
    (0x11d37, 0x11d39),
    (0x11d3b, 0x11d3b),
    (0x11d3e, 0x11d3e),
    (0x11d48, 0x11d4f),
    (0x11d5a, 0x11d5f),
    (0x11d66, 0x11d66),
    (0x11d69, 0x11d69),
    (0x11d8f, 0x11d8f),
    (0x11d92, 0x11d92),
    (0x11d99, 0x11d9f),
    (0x11daa, 0x11edf),
    (0x11ef9, 0x11eff),
    (0x11f11, 0x11f11),
    (0x11f3b, 0x11f3d),
    (0x11f5a, 0x11faf),
    (0x11fb1, 0x11fbf),
    (0x11ff2, 0x11ffe),
    (0x1239a, 0x123ff),
    (0x1246f, 0x1246f),
    (0x12475, 0x1247f),
    (0x12544, 0x12f8f),
    (0x12ff3, 0x12fff),
    (0x13430, 0x1343f),
    (0x13456, 0x143ff),
    (0x14647, 0x167ff),
    (0x16a39, 0x16a3f),
    (0x16a5f, 0x16a5f),
    (0x16a6a, 0x16a6d),
    (0x16abf, 0x16abf),
    (0x16aca, 0x16acf),
    (0x16aee, 0x16aef),
    (0x16af6, 0x16aff),
    (0x16b46, 0x16b4f),
    (0x16b5a, 0x16b5a),
    (0x16b62, 0x16b62),
    (0x16b78, 0x16b7c),
    (0x16b90, 0x16e3f),
    (0x16e9b, 0x16eff),
    (0x16f4b, 0x16f4e),
    (0x16f88, 0x16f8e),
    (0x16fa0, 0x16fdf),
    (0x16fe5, 0x16fef),
    (0x16ff2, 0x16fff),
    (0x187f8, 0x187ff),
    (0x18cd6, 0x18cff),
    (0x18d09, 0x1afef),
    (0x1aff4, 0x1aff4),
    (0x1affc, 0x1affc),
    (0x1afff, 0x1afff),
    (0x1b123, 0x1b131),
    (0x1b133, 0x1b14f),
    (0x1b153, 0x1b154),
    (0x1b156, 0x1b163),
    (0x1b168, 0x1b16f),
    (0x1b2fc, 0x1bbff),
    (0x1bc6b, 0x1bc6f),
    (0x1bc7d, 0x1bc7f),
    (0x1bc89, 0x1bc8f),
    (0x1bc9a, 0x1bc9b),
    (0x1bca0, 0x1ceff),
    (0x1cf2e, 0x1cf2f),
    (0x1cf47, 0x1cf4f),
    (0x1cfc4, 0x1cfff),
    (0x1d0f6, 0x1d0ff),
    (0x1d127, 0x1d128),
    (0x1d173, 0x1d17a),
    (0x1d1eb, 0x1d1ff),
    (0x1d246, 0x1d2bf),
    (0x1d2d4, 0x1d2df),
    (0x1d2f4, 0x1d2ff),
    (0x1d357, 0x1d35f),
    (0x1d379, 0x1d3ff),
    (0x1d455, 0x1d455),
    (0x1d49d, 0x1d49d),
    (0x1d4a0, 0x1d4a1),
    (0x1d4a3, 0x1d4a4),
    (0x1d4a7, 0x1d4a8),
    (0x1d4ad, 0x1d4ad),
    (0x1d4ba, 0x1d4ba),
    (0x1d4bc, 0x1d4bc),
    (0x1d4c4, 0x1d4c4),
    (0x1d506, 0x1d506),
    (0x1d50b, 0x1d50c),
    (0x1d515, 0x1d515),
    (0x1d51d, 0x1d51d),
    (0x1d53a, 0x1d53a),
    (0x1d53f, 0x1d53f),
    (0x1d545, 0x1d545),
    (0x1d547, 0x1d549),
    (0x1d551, 0x1d551),
    (0x1d6a6, 0x1d6a7),
    (0x1d7cc, 0x1d7cd),
    (0x1da8c, 0x1da9a),
    (0x1daa0, 0x1daa0),
    (0x1dab0, 0x1deff),
    (0x1df1f, 0x1df24),
    (0x1df2b, 0x1dfff),
    (0x1e007, 0x1e007),
    (0x1e019, 0x1e01a),
    (0x1e022, 0x1e022),
    (0x1e025, 0x1e025),
    (0x1e02b, 0x1e02f),
    (0x1e06e, 0x1e08e),
    (0x1e090, 0x1e0ff),
    (0x1e12d, 0x1e12f),
    (0x1e13e, 0x1e13f),
    (0x1e14a, 0x1e14d),
    (0x1e150, 0x1e28f),
    (0x1e2af, 0x1e2bf),
    (0x1e2fa, 0x1e2fe),
    (0x1e300, 0x1e4cf),
    (0x1e4fa, 0x1e7df),
    (0x1e7e7, 0x1e7e7),
    (0x1e7ec, 0x1e7ec),
    (0x1e7ef, 0x1e7ef),
    (0x1e7ff, 0x1e7ff),
    (0x1e8c5, 0x1e8c6),
    (0x1e8d7, 0x1e8ff),
    (0x1e94c, 0x1e94f),
    (0x1e95a, 0x1e95d),
    (0x1e960, 0x1ec70),
    (0x1ecb5, 0x1ed00),
    (0x1ed3e, 0x1edff),
    (0x1ee04, 0x1ee04),
    (0x1ee20, 0x1ee20),
    (0x1ee23, 0x1ee23),
    (0x1ee25, 0x1ee26),
    (0x1ee28, 0x1ee28),
    (0x1ee33, 0x1ee33),
    (0x1ee38, 0x1ee38),
    (0x1ee3a, 0x1ee3a),
    (0x1ee3c, 0x1ee41),
    (0x1ee43, 0x1ee46),
    (0x1ee48, 0x1ee48),
    (0x1ee4a, 0x1ee4a),
    (0x1ee4c, 0x1ee4c),
    (0x1ee50, 0x1ee50),
    (0x1ee53, 0x1ee53),
    (0x1ee55, 0x1ee56),
    (0x1ee58, 0x1ee58),
    (0x1ee5a, 0x1ee5a),
    (0x1ee5c, 0x1ee5c),
    (0x1ee5e, 0x1ee5e),
    (0x1ee60, 0x1ee60),
    (0x1ee63, 0x1ee63),
    (0x1ee65, 0x1ee66),
    (0x1ee6b, 0x1ee6b),
    (0x1ee73, 0x1ee73),
    (0x1ee78, 0x1ee78),
    (0x1ee7d, 0x1ee7d),
    (0x1ee7f, 0x1ee7f),
    (0x1ee8a, 0x1ee8a),
    (0x1ee9c, 0x1eea0),
    (0x1eea4, 0x1eea4),
    (0x1eeaa, 0x1eeaa),
    (0x1eebc, 0x1eeef),
    (0x1eef2, 0x1efff),
    (0x1f02c, 0x1f02f),
    (0x1f094, 0x1f09f),
    (0x1f0af, 0x1f0b0),
    (0x1f0c0, 0x1f0c0),
    (0x1f0d0, 0x1f0d0),
    (0x1f0f6, 0x1f0ff),
    (0x1f1ae, 0x1f1e5),
    (0x1f203, 0x1f20f),
    (0x1f23c, 0x1f23f),
    (0x1f249, 0x1f24f),
    (0x1f252, 0x1f25f),
    (0x1f266, 0x1f2ff),
    (0x1f6d8, 0x1f6db),
    (0x1f6ed, 0x1f6ef),
    (0x1f6fd, 0x1f6ff),
    (0x1f777, 0x1f77a),
    (0x1f7da, 0x1f7df),
    (0x1f7ec, 0x1f7ef),
    (0x1f7f1, 0x1f7ff),
    (0x1f80c, 0x1f80f),
    (0x1f848, 0x1f84f),
    (0x1f85a, 0x1f85f),
    (0x1f888, 0x1f88f),
    (0x1f8ae, 0x1f8af),
    (0x1f8b2, 0x1f8ff),
    (0x1fa54, 0x1fa5f),
    (0x1fa6e, 0x1fa6f),
    (0x1fa7d, 0x1fa7f),
    (0x1fa89, 0x1fa8f),
    (0x1fabe, 0x1fabe),
    (0x1fac6, 0x1facd),
    (0x1fadc, 0x1fadf),
    (0x1fae9, 0x1faef),
    (0x1faf9, 0x1faff),
    (0x1fb93, 0x1fb93),
    (0x1fbcb, 0x1fbef),
    (0x1fbfa, 0x1ffff),
    (0x2a6e0, 0x2a6ff),
    (0x2b73a, 0x2b73f),
    (0x2b81e, 0x2b81f),
    (0x2cea2, 0x2ceaf),
    (0x2ebe1, 0x2f7ff),
    (0x2fa1e, 0x2ffff),
    (0x3134b, 0x3134f),
    (0x323b0, 0xe00ff),
    (0xe01f0, 0x10ffff),
];

const PY_TITLE: [(u32, &str); 135] = [
    (0xdf, "\u{53}\u{73}"),
    (0x1c4, "\u{1c5}"),
    (0x1c5, "\u{1c5}"),
    (0x1c6, "\u{1c5}"),
    (0x1c7, "\u{1c8}"),
    (0x1c8, "\u{1c8}"),
    (0x1c9, "\u{1c8}"),
    (0x1ca, "\u{1cb}"),
    (0x1cb, "\u{1cb}"),
    (0x1cc, "\u{1cb}"),
    (0x1f1, "\u{1f2}"),
    (0x1f2, "\u{1f2}"),
    (0x1f3, "\u{1f2}"),
    (0x587, "\u{535}\u{582}"),
    (0x10d0, "\u{10d0}"),
    (0x10d1, "\u{10d1}"),
    (0x10d2, "\u{10d2}"),
    (0x10d3, "\u{10d3}"),
    (0x10d4, "\u{10d4}"),
    (0x10d5, "\u{10d5}"),
    (0x10d6, "\u{10d6}"),
    (0x10d7, "\u{10d7}"),
    (0x10d8, "\u{10d8}"),
    (0x10d9, "\u{10d9}"),
    (0x10da, "\u{10da}"),
    (0x10db, "\u{10db}"),
    (0x10dc, "\u{10dc}"),
    (0x10dd, "\u{10dd}"),
    (0x10de, "\u{10de}"),
    (0x10df, "\u{10df}"),
    (0x10e0, "\u{10e0}"),
    (0x10e1, "\u{10e1}"),
    (0x10e2, "\u{10e2}"),
    (0x10e3, "\u{10e3}"),
    (0x10e4, "\u{10e4}"),
    (0x10e5, "\u{10e5}"),
    (0x10e6, "\u{10e6}"),
    (0x10e7, "\u{10e7}"),
    (0x10e8, "\u{10e8}"),
    (0x10e9, "\u{10e9}"),
    (0x10ea, "\u{10ea}"),
    (0x10eb, "\u{10eb}"),
    (0x10ec, "\u{10ec}"),
    (0x10ed, "\u{10ed}"),
    (0x10ee, "\u{10ee}"),
    (0x10ef, "\u{10ef}"),
    (0x10f0, "\u{10f0}"),
    (0x10f1, "\u{10f1}"),
    (0x10f2, "\u{10f2}"),
    (0x10f3, "\u{10f3}"),
    (0x10f4, "\u{10f4}"),
    (0x10f5, "\u{10f5}"),
    (0x10f6, "\u{10f6}"),
    (0x10f7, "\u{10f7}"),
    (0x10f8, "\u{10f8}"),
    (0x10f9, "\u{10f9}"),
    (0x10fa, "\u{10fa}"),
    (0x10fd, "\u{10fd}"),
    (0x10fe, "\u{10fe}"),
    (0x10ff, "\u{10ff}"),
    (0x1f80, "\u{1f88}"),
    (0x1f81, "\u{1f89}"),
    (0x1f82, "\u{1f8a}"),
    (0x1f83, "\u{1f8b}"),
    (0x1f84, "\u{1f8c}"),
    (0x1f85, "\u{1f8d}"),
    (0x1f86, "\u{1f8e}"),
    (0x1f87, "\u{1f8f}"),
    (0x1f88, "\u{1f88}"),
    (0x1f89, "\u{1f89}"),
    (0x1f8a, "\u{1f8a}"),
    (0x1f8b, "\u{1f8b}"),
    (0x1f8c, "\u{1f8c}"),
    (0x1f8d, "\u{1f8d}"),
    (0x1f8e, "\u{1f8e}"),
    (0x1f8f, "\u{1f8f}"),
    (0x1f90, "\u{1f98}"),
    (0x1f91, "\u{1f99}"),
    (0x1f92, "\u{1f9a}"),
    (0x1f93, "\u{1f9b}"),
    (0x1f94, "\u{1f9c}"),
    (0x1f95, "\u{1f9d}"),
    (0x1f96, "\u{1f9e}"),
    (0x1f97, "\u{1f9f}"),
    (0x1f98, "\u{1f98}"),
    (0x1f99, "\u{1f99}"),
    (0x1f9a, "\u{1f9a}"),
    (0x1f9b, "\u{1f9b}"),
    (0x1f9c, "\u{1f9c}"),
    (0x1f9d, "\u{1f9d}"),
    (0x1f9e, "\u{1f9e}"),
    (0x1f9f, "\u{1f9f}"),
    (0x1fa0, "\u{1fa8}"),
    (0x1fa1, "\u{1fa9}"),
    (0x1fa2, "\u{1faa}"),
    (0x1fa3, "\u{1fab}"),
    (0x1fa4, "\u{1fac}"),
    (0x1fa5, "\u{1fad}"),
    (0x1fa6, "\u{1fae}"),
    (0x1fa7, "\u{1faf}"),
    (0x1fa8, "\u{1fa8}"),
    (0x1fa9, "\u{1fa9}"),
    (0x1faa, "\u{1faa}"),
    (0x1fab, "\u{1fab}"),
    (0x1fac, "\u{1fac}"),
    (0x1fad, "\u{1fad}"),
    (0x1fae, "\u{1fae}"),
    (0x1faf, "\u{1faf}"),
    (0x1fb2, "\u{1fba}\u{345}"),
    (0x1fb3, "\u{1fbc}"),
    (0x1fb4, "\u{386}\u{345}"),
    (0x1fb7, "\u{391}\u{342}\u{345}"),
    (0x1fbc, "\u{1fbc}"),
    (0x1fc2, "\u{1fca}\u{345}"),
    (0x1fc3, "\u{1fcc}"),
    (0x1fc4, "\u{389}\u{345}"),
    (0x1fc7, "\u{397}\u{342}\u{345}"),
    (0x1fcc, "\u{1fcc}"),
    (0x1ff2, "\u{1ffa}\u{345}"),
    (0x1ff3, "\u{1ffc}"),
    (0x1ff4, "\u{38f}\u{345}"),
    (0x1ff7, "\u{3a9}\u{342}\u{345}"),
    (0x1ffc, "\u{1ffc}"),
    (0xfb00, "\u{46}\u{66}"),
    (0xfb01, "\u{46}\u{69}"),
    (0xfb02, "\u{46}\u{6c}"),
    (0xfb03, "\u{46}\u{66}\u{69}"),
    (0xfb04, "\u{46}\u{66}\u{6c}"),
    (0xfb05, "\u{53}\u{74}"),
    (0xfb06, "\u{53}\u{74}"),
    (0xfb13, "\u{544}\u{576}"),
    (0xfb14, "\u{544}\u{565}"),
    (0xfb15, "\u{544}\u{56b}"),
    (0xfb16, "\u{54e}\u{576}"),
    (0xfb17, "\u{544}\u{56d}"),
];

fn in_table(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
pub fn py_str_isalpha(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            if c.is_ascii() {
                c.is_ascii_alphabetic()
            } else {
                in_table(&PY_ALPHA, c)
            }
        })
}

#[inline]
pub fn py_str_isdecimal(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            if c.is_ascii() {
                c.is_ascii_digit()
            } else {
                in_table(&PY_DECIMAL, c)
            }
        })
}

#[inline]
pub fn py_str_isdigit(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            if c.is_ascii() {
                c.is_ascii_digit()
            } else {
                in_table(&PY_DIGIT, c)
            }
        })
}

#[inline]
pub fn py_str_isnumeric(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            if c.is_ascii() {
                c.is_ascii_digit()
            } else {
                in_table(&PY_NUMERIC, c)
            }
        })
}

#[inline]
pub fn py_str_isalnum(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            if c.is_ascii() {
                c.is_ascii_alphanumeric()
            } else {
                in_table(&PY_ALPHA, c) || in_table(&PY_NUMERIC, c)
            }
        })
}

fn push_title(out: &mut String, c: char) {
    match PY_TITLE.binary_search_by_key(&(c as u32), |&(cp, _)| cp) {
        Ok(i) => out.push_str(PY_TITLE[i].1),
        Err(_) => out.extend(c.to_uppercase()),
    }
}

/// The lowercase form of every sigma in `s`, in order; it depends on the neighbouring letters.
fn lower_sigmas(s: &str) -> std::vec::IntoIter<char> {
    let found: Vec<char> = if s.contains('Σ') {
        s.to_lowercase()
            .chars()
            .filter(|c| matches!(c, 'σ' | 'ς'))
            .collect()
    } else {
        Vec::new()
    };
    found.into_iter()
}

/// Titlecase letters such as U+01C5, which are neither upper nor lower case.
fn is_titlecase(c: char) -> bool {
    matches!(
        c as u32,
        0x01c5
            | 0x01c8
            | 0x01cb
            | 0x01f2
            | 0x1f88..=0x1f8f
            | 0x1f98..=0x1f9f
            | 0x1fa8..=0x1faf
            | 0x1fbc
            | 0x1fcc
            | 0x1ffc
    )
}

#[inline]
pub fn py_str_islower(s: &str) -> bool {
    let mut has_cased = false;
    for c in s.chars() {
        if c.is_uppercase() || is_titlecase(c) {
            return false;
        }
        has_cased |= c.is_lowercase();
    }
    has_cased
}

#[inline]
pub fn py_str_isupper(s: &str) -> bool {
    let mut has_cased = false;
    for c in s.chars() {
        if c.is_lowercase() || is_titlecase(c) {
            return false;
        }
        has_cased |= c.is_uppercase();
    }
    has_cased
}

// ---------------------------------------------------------------------------
// str methods with optional arguments
// ---------------------------------------------------------------------------

/// The part of `s` that `s.find(sub, start, stop)` searches, and its offset in characters.
/// `None` when `start` lies beyond the end, where even an empty string is not found.
fn str_window(s: &str, start: i64, stop: Option<i64>) -> Option<(&str, i64)> {
    let len = s.chars().count() as i64;
    let clamp = |i: i64| if i < 0 { (i + len).max(0) } else { i };
    let from = clamp(start);
    let to = clamp(stop.unwrap_or(len)).min(len);
    if from > to {
        return None;
    }
    let byte = |i: i64| s.char_indices().nth(i as usize).map_or(s.len(), |(b, _)| b);
    Some((&s[byte(from)..byte(to)], from))
}

#[inline]
pub fn py_str_find_in(s: &str, sub: &str, start: i64, stop: Option<i64>) -> i64 {
    match str_window(s, start, stop) {
        Some((part, offset)) => match py_str_find(part, sub) {
            -1 => -1,
            i => i + offset,
        },
        None => -1,
    }
}

#[inline]
pub fn py_str_rfind_in(s: &str, sub: &str, start: i64, stop: Option<i64>) -> i64 {
    match str_window(s, start, stop) {
        Some((part, offset)) => match py_str_rfind(part, sub) {
            -1 => -1,
            i => i + offset,
        },
        None => -1,
    }
}

#[inline]
pub fn py_str_found(idx: i64) -> Result<i64, CoreError> {
    if idx < 0 {
        Err(CoreError::Value("substring not found".to_string()))
    } else {
        Ok(idx)
    }
}

#[inline]
pub fn py_str_count_in(s: &str, sub: &str, start: i64, stop: Option<i64>) -> i64 {
    str_window(s, start, stop).map_or(0, |(part, _)| part.matches(sub).count() as i64)
}

#[inline]
pub fn py_str_startswith_in(s: &str, prefix: &str, start: i64, stop: Option<i64>) -> bool {
    str_window(s, start, stop).is_some_and(|(part, _)| part.starts_with(prefix))
}

#[inline]
pub fn py_str_endswith_in(s: &str, suffix: &str, start: i64, stop: Option<i64>) -> bool {
    str_window(s, start, stop).is_some_and(|(part, _)| part.ends_with(suffix))
}

#[inline]
pub fn py_str_replacen(s: &str, old: &str, new: &str, count: i64) -> Result<String, CoreError> {
    if count < 0 {
        return py_str_replace(s, old, new);
    }
    py_check_replace(s, old, new, count as usize)?;
    Ok(s.replacen(old, new, count as usize))
}

fn fill_char(fill: &str) -> Result<char, CoreError> {
    let mut chars = fill.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(CoreError::Type(
            "The fill character must be exactly one character long".to_string(),
        )),
    }
}

/// `ljust`, `rjust` and `center` with an explicit fill character.
#[inline]
pub fn py_str_pad(s: &str, width: i64, fill: &str, align: char) -> Result<String, CoreError> {
    let fill = fill_char(fill)?;
    let len = s.chars().count() as i64;
    if width <= len {
        return Ok(s.to_string());
    }
    let pad = width - len;
    let left = match align {
        '<' => 0,
        '>' => pad,
        _ => pad / 2 + (pad & width & 1),
    };
    py_check_memory(pad as usize, fill.len_utf8())?;
    let run = |n: i64| std::iter::repeat_n(fill, n as usize).collect::<String>();
    Ok(format!("{}{s}{}", run(left), run(pad - left)))
}

/// `str.rsplit(sep, maxsplit)`.
#[inline]
pub fn py_str_rsplitn(s: &str, sep: &str, maxsplit: i64) -> Result<Vec<String>, CoreError> {
    if maxsplit < 0 {
        return py_str_rsplit(s, sep);
    }
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    let limit = (maxsplit as usize).saturating_add(1);
    let mut parts: Vec<String> = s.rsplitn(limit, sep).map(str::to_string).collect();
    parts.reverse();
    Ok(parts)
}

/// `str.split(None, maxsplit)`.
#[inline]
pub fn py_str_splitn_ws(s: &str, maxsplit: i64) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s.trim_start_matches(py_is_space);
    while !rest.is_empty() {
        if maxsplit >= 0 && out.len() as i64 >= maxsplit {
            out.push(rest.to_string());
            break;
        }
        let end = rest.find(py_is_space).unwrap_or(rest.len());
        out.push(rest[..end].to_string());
        rest = rest[end..].trim_start_matches(py_is_space);
    }
    out
}

#[inline]
pub fn py_str_expandtabs(s: &str, tabsize: i64) -> Result<String, CoreError> {
    if i32::try_from(tabsize).is_err() {
        return Err(CoreError::Overflow(
            "Python int too large to convert to C int".to_string(),
        ));
    }
    let tabs = s.bytes().filter(|b| *b == b'\t').count();
    py_check_memory(tabs, tabsize.max(0) as usize)?;
    let mut out = String::with_capacity(s.len());
    let mut col = 0_i64;
    for c in s.chars() {
        match c {
            '\t' => {
                if tabsize > 0 {
                    let n = tabsize - col % tabsize;
                    out.extend(std::iter::repeat_n(' ', n as usize));
                    col += n;
                }
            }
            '\n' | '\r' => {
                out.push(c);
                col = 0;
            }
            _ => {
                out.push(c);
                col += 1;
            }
        }
    }
    Ok(out)
}

/// `value in range(start, stop, step)`.
#[inline]
pub fn py_range_contains(val: i64, start: i64, stop: i64, step: i64) -> Result<bool, CoreError> {
    if step == 0 {
        return Err(CoreError::Value(
            "range() arg 3 must not be zero".to_string(),
        ));
    }
    let inside = if step > 0 {
        start <= val && val < stop
    } else {
        stop < val && val <= start
    };
    Ok(inside && (val as i128 - start as i128) % step as i128 == 0)
}

// ---------------------------------------------------------------------------
// Containers
// ---------------------------------------------------------------------------

#[inline]
pub fn py_set_pop<T>(s: &mut SetTable<T>) -> Result<T, CoreError> {
    s.pop()
        .ok_or_else(|| CoreError::Key("pop from an empty set".to_string()))
}

#[inline]
pub fn py_dict_merge<K: Eq + std::hash::Hash + Clone, V: Clone>(
    a: &PyDictMap<K, V>,
    b: &PyDictMap<K, V>,
) -> PyDictMap<K, V> {
    let mut out = a.clone();
    for (k, v) in b {
        out.insert(k.clone(), v.clone());
    }
    out
}

/// `xs[start:stop] = values`.
#[inline]
pub fn py_list_set_slice<T>(
    xs: &mut Vec<T>,
    start: Option<i64>,
    stop: Option<i64>,
    values: Vec<T>,
) {
    let len = xs.len() as i64;
    let clamp = |i: i64| if i < 0 { (i + len).max(0) } else { i.min(len) };
    let from = clamp(start.unwrap_or(0));
    let to = clamp(stop.unwrap_or(len)).max(from);
    xs.splice(from as usize..to as usize, values);
}

/// Length check behind `a, b = some_list`; Python 3.14 tells how many values there are.
#[inline]
pub fn py_check_unpack(got: usize, want: usize) -> Result<(), CoreError> {
    if got > want && python_minor() >= 14 {
        return Err(CoreError::Value(format!(
            "too many values to unpack (expected {want}, got {got})"
        )));
    }
    py_check_unpack_items(got, want)
}

/// The same for values that Python takes one by one, such as the characters of a text.
#[inline]
pub fn py_check_unpack_items(got: usize, want: usize) -> Result<(), CoreError> {
    if got < want {
        return Err(CoreError::Value(format!(
            "not enough values to unpack (expected {want}, got {got})"
        )));
    }
    if got > want {
        return Err(CoreError::Value(format!(
            "too many values to unpack (expected {want})"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Recursion guard
// ---------------------------------------------------------------------------

/// How many steps loops take before they look for signals, such as Ctrl-C.
pub const PY_STEPS: u32 = 4096;

/// Take `by` steps from those that are left; whether it is time to look for signals.
#[inline]
pub fn py_is_due(left: &mut u32, by: u32) -> bool {
    let rest = left.checked_sub(by);
    *left = rest.unwrap_or(PY_STEPS);
    rest.is_none()
}

/// `start..stop` in parts of at most 4096 steps, so that the steps themselves need no counter.
pub struct PyParts {
    next: i64,
    stop: i64,
}

impl PyParts {
    #[inline]
    pub fn new(start: i64, stop: i64) -> Self {
        Self { next: start, stop }
    }
}

impl Iterator for PyParts {
    type Item = std::ops::Range<i64>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.stop {
            return None;
        }
        let part = self.next..self.stop.min(self.next.saturating_add(4096));
        self.next = part.end;
        Some(part)
    }
}

thread_local! {
    /// The lowest address that calls may use on this thread, and how many calls there were.
    static PYRS_STACK: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Stops recursion before it can overflow the C stack and kill the process. Functions that call
/// themselves hand it on, because finding the thread's own data again takes longer than a call.
pub struct PyStack {
    lowest: usize,
    calls: std::cell::Cell<u32>,
}

impl PyStack {
    pub fn here() -> Self {
        let marker = 0_u8;
        let (mut lowest, calls) = PYRS_STACK.get();
        if lowest == 0 {
            lowest = py_stack_end(std::ptr::from_ref(&marker) as usize);
        }
        PYRS_STACK.set((lowest, calls.wrapping_add(1)));
        Self {
            lowest,
            calls: std::cell::Cell::new(calls),
        }
    }

    /// Raise `RecursionError` if the stack is used up; `true` now and then, when it is time to
    /// look for signals.
    #[inline(always)]
    pub fn check(&self) -> Result<bool, Box<CoreError>> {
        let marker = 0_u8;
        let here = std::ptr::from_ref(std::hint::black_box(&marker)) as usize;
        if here < self.lowest {
            return Err(py_too_deep());
        }
        let calls = self.calls.get().wrapping_add(1);
        self.calls.set(calls);
        Ok(calls.is_multiple_of(1 << 14))
    }
}

#[cold]
#[inline(never)]
fn py_too_deep() -> Box<CoreError> {
    Box::new(CoreError::Recursion(
        "maximum recursion depth exceeded".to_string(),
    ))
}

/// Threads can have much smaller stacks than the main one, and only the system knows how large
/// they are. Some room is left for what a function calls, such as `print`.
#[cold]
fn py_stack_end(here: usize) -> usize {
    const ROOM: usize = 128 * 1024;
    let left = stacker::remaining_stack().unwrap_or(1024 * 1024);
    here.saturating_sub(left)
        .saturating_add(ROOM.min(left / 2))
        .max(1)
}

// ---------------------------------------------------------------------------
// Fields that hold another instance of their own class
// ---------------------------------------------------------------------------

thread_local! {
    /// Where the outermost operation on nested objects started, and the stack it may use.
    static PYRS_NESTING: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Run `f`, on a new and larger stack once nested calls of this function have used a lot of it.
#[inline]
fn on_deep_stack<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    const FIRST: usize = 128 * 1024;
    let marker = 0_u8;
    let here = std::ptr::from_ref(&marker) as usize;
    let (start, room) = PYRS_NESTING.get();
    if start == 0 || here > start {
        let left = stacker::remaining_stack().unwrap_or(FIRST * 2);
        if left < 96 * 1024 {
            return on_new_stack(f);
        }
        PYRS_NESTING.set((here, FIRST.min(left / 2)));
        let result = f();
        PYRS_NESTING.set((0, 0));
        return result;
    }
    if start - here <= room {
        return f();
    }
    on_new_stack(f)
}

#[cold]
#[inline(never)]
fn on_new_stack<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    const SIZE: usize = 64 * 1024 * 1024;
    let work = || {
        let marker = 0_u8;
        PYRS_NESTING.set((std::ptr::from_ref(&marker) as usize, SIZE - SIZE / 8));
        f()
    };
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(SIZE)
            .spawn_scoped(scope, work)
            .expect("cannot start a thread for deeply nested objects")
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// `Node | None` inside a `Node`. Chains of any length can be copied, compared and dropped.
pub struct Link<T: Send + Sync + 'static>(Option<Box<Option<T>>>);

impl<T: Send + Sync + 'static> Link<T> {
    #[inline]
    pub fn new(value: Option<T>) -> Self {
        Link(value.map(|v| Box::new(Some(v))))
    }

    /// Move the value out, leaving `None`.
    #[inline]
    pub fn take(&mut self) -> Option<T> {
        self.0.take().and_then(|b| *b)
    }

    /// Consume the link and move the value out without cloning.
    #[inline]
    pub fn into_inner(mut self) -> Option<T> {
        self.take()
    }
}

impl<T: Send + Sync + 'static> std::ops::Deref for Link<T> {
    type Target = Option<T>;
    #[inline]
    fn deref(&self) -> &Option<T> {
        match &self.0 {
            Some(b) => b,
            None => &None,
        }
    }
}

impl<T: Send + Sync + 'static> std::ops::DerefMut for Link<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Option<T> {
        self.0.get_or_insert_with(|| Box::new(None))
    }
}

impl<T: Send + Sync + 'static> Drop for Link<T> {
    #[inline]
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            on_deep_stack(move || drop(b));
        }
    }
}

impl<T: Clone + Send + Sync + 'static> Clone for Link<T> {
    fn clone(&self) -> Self {
        match &self.0 {
            Some(b) => on_deep_stack(|| Link(Some(b.clone()))),
            None => Link(None),
        }
    }
}

impl<T: std::fmt::Debug + Send + Sync + 'static> std::fmt::Debug for Link<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&on_deep_stack(|| format!("{:?}", **self)))
    }
}

impl<T: PartialEq + Send + Sync + 'static> PartialEq for Link<T> {
    fn eq(&self, other: &Self) -> bool {
        on_deep_stack(|| **self == **other)
    }
}

impl<T: Eq + Send + Sync + 'static> Eq for Link<T> {}

impl<T: PartialOrd + Send + Sync + 'static> PartialOrd for Link<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        on_deep_stack(|| (**self).partial_cmp(&**other))
    }
}

impl<T: Ord + Send + Sync + 'static> Ord for Link<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        on_deep_stack(|| (**self).cmp(&**other))
    }
}

impl<T: std::hash::Hash + Send + Sync + 'static> std::hash::Hash for Link<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

/// A field that contains its own class in another way, such as `Num | Add` inside an `Add`.
///
/// Always holds a value; it is an `Option` only so that `drop` can take the box out.
pub struct Boxed<T: Send + Sync + 'static>(Option<Box<T>>);

impl<T: Send + Sync + 'static> Boxed<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Boxed(Some(Box::new(value)))
    }

    /// Consume the box and move the value out without cloning.
    #[inline]
    pub fn into_inner(mut self) -> T {
        *self.0.take().expect("a boxed field is never empty")
    }
}

impl<T: Send + Sync + 'static> std::ops::Deref for Boxed<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        self.0.as_ref().expect("a boxed field is never empty")
    }
}

impl<T: Send + Sync + 'static> std::ops::DerefMut for Boxed<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        self.0.as_mut().expect("a boxed field is never empty")
    }
}

impl<T: Send + Sync + 'static> Drop for Boxed<T> {
    #[inline]
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            on_deep_stack(move || drop(b));
        }
    }
}

impl<T: Clone + Send + Sync + 'static> Clone for Boxed<T> {
    fn clone(&self) -> Self {
        on_deep_stack(|| Boxed::new((**self).clone()))
    }
}

impl<T: std::fmt::Debug + Send + Sync + 'static> std::fmt::Debug for Boxed<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&on_deep_stack(|| format!("{:?}", **self)))
    }
}

impl<T: PartialEq + Send + Sync + 'static> PartialEq for Boxed<T> {
    fn eq(&self, other: &Self) -> bool {
        on_deep_stack(|| **self == **other)
    }
}

impl<T: Eq + Send + Sync + 'static> Eq for Boxed<T> {}

impl<T: PartialOrd + Send + Sync + 'static> PartialOrd for Boxed<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        on_deep_stack(|| (**self).partial_cmp(&**other))
    }
}

impl<T: Ord + Send + Sync + 'static> Ord for Boxed<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        on_deep_stack(|| (**self).cmp(&**other))
    }
}

impl<T: std::hash::Hash + Send + Sync + 'static> std::hash::Hash for Boxed<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

/// `repr()` of a boxed or linked value.
pub fn py_boxed_repr<T: PyRepr + Sync>(value: &T) -> String {
    on_deep_stack(|| value.py_repr())
}

// ---------------------------------------------------------------------------
// functools.lru_cache
// ---------------------------------------------------------------------------

/// The most recently used results of a function, or all of them without a limit.
pub struct LruCache<K, V> {
    limit: Option<usize>,
    clock: u64,
    items: std::collections::HashMap<K, (V, u64)>,
    order: std::collections::BTreeMap<u64, K>,
}

impl<K: Clone + Eq + std::hash::Hash, V: Clone> LruCache<K, V> {
    pub fn new(limit: Option<usize>) -> Self {
        Self {
            limit,
            clock: 0,
            items: std::collections::HashMap::new(),
            order: std::collections::BTreeMap::new(),
        }
    }

    pub fn get(&mut self, key: &K) -> Option<V> {
        let (value, used) = self.items.get_mut(key)?;
        if self.limit.is_some() {
            self.order.remove(used);
            self.clock += 1;
            *used = self.clock;
            self.order.insert(self.clock, key.clone());
        }
        Some(value.clone())
    }

    pub fn insert(&mut self, key: K, value: V) {
        if self.items.contains_key(&key) {
            return; // a recursive call has already stored it
        }
        if let Some(limit) = self.limit {
            if self.items.len() >= limit
                && let Some((_, oldest)) = self.order.pop_first()
            {
                self.items.remove(&oldest);
            }
            self.clock += 1;
            self.order.insert(self.clock, key.clone());
        }
        self.items.insert(key, (value, self.clock));
    }
}

#[cfg(test)]
mod tests {
    #[derive(Clone, PartialEq)]
    struct Item {
        value: i64,
        next: Link<Item>,
    }

    #[test]
    fn impossible_allocations_are_errors() {
        assert_eq!(py_check_memory(10, 8), Ok(()));
        let failed = Err(CoreError::Memory(String::new()));
        assert_eq!(py_check_memory(usize::MAX, 8), failed);
        assert_eq!(py_check_memory(1 << 58, 8), failed);
        assert!(py_list_repeat(&[0_i64], 1 << 58).is_err());
        assert!(py_collect(0..i64::MAX).is_err());
        assert!(py_collect(PyRange::new(i64::MAX, i64::MIN, -1).unwrap()).is_err());
    }

    #[test]
    fn ranges_know_their_length() {
        for (start, stop, step) in [(0, 10, 3), (10, 0, -3), (5, 5, 1), (0, 9, 3), (1, 0, 1)] {
            let range = PyRange::new(start, stop, step).unwrap();
            let (low, high) = range.size_hint();
            assert_eq!(high, Some(low));
            assert_eq!(range.count(), low);
        }
    }

    #[test]
    fn parts_cover_a_range() {
        for (start, stop) in [
            (0, 0),
            (-5, 9000),
            (0, 4096),
            (i64::MAX - 5000, i64::MAX),
            (3, 1),
        ] {
            let all: Vec<i64> = PyParts::new(start, stop).flatten().collect();
            assert_eq!(all, (start..stop).collect::<Vec<_>>());
        }
    }

    #[test]
    fn floats_print_like_cpython() {
        assert_eq!(
            py_float_str(-855_344_932_257_178.0 - 0.25),
            "-855344932257178.2"
        );
        assert_eq!(
            py_float_str(8_388_608.0 + 1.0 / 1024.0),
            "8388608.000976562"
        );
        assert_eq!(py_float_str(0.1), "0.1");
        assert_eq!(py_float_str(1e16), "1e+16");
    }

    #[test]
    fn long_chains_do_not_overflow_the_stack() {
        let mut head: Option<Item> = None;
        for value in 0..1_000_000 {
            head = Some(Item {
                value,
                next: Link::new(head),
            });
        }
        let copy = head.clone();
        assert!(copy == head);
        let mut count = 0;
        while let Some(mut item) = head {
            assert_eq!(item.value, 999_999 - count);
            count += 1;
            head = item.next.take();
        }
        assert_eq!(count, 1_000_000);
        assert!(copy != head);
    }

    use super::*;

    #[test]
    fn lru_cache_drops_the_least_recently_used_result() {
        let mut cache = LruCache::new(Some(2));
        cache.insert(1, "a");
        cache.insert(2, "b");
        assert_eq!(cache.get(&1), Some("a"));
        cache.insert(3, "c");
        assert_eq!(
            (cache.get(&1), cache.get(&2), cache.get(&3)),
            (Some("a"), None, Some("c"))
        );
    }

    #[test]
    fn parse_int_fast_path_agrees_with_slow_path() {
        for (text, want) in [
            ("0", 0),
            ("007", 7),
            ("999999999999999999", 999_999_999_999_999_999),
        ] {
            assert_eq!(py_parse_int(text, 10), Ok(want));
            assert_eq!(py_parse_int(&format!(" {text}"), 10), Ok(want));
        }
        assert!(py_parse_int("", 10).is_err());
        assert_eq!(py_parse_int("9223372036854775807", 10), Ok(i64::MAX));
    }

    #[test]
    fn pyrange_does_not_overflow_near_max() {
        let mut r = PyRange::new(i64::MAX - 2, i64::MAX, 5).unwrap();
        assert_eq!(r.next(), Some(i64::MAX - 2));
        assert_eq!(r.next(), None);
        assert_eq!(r.next(), None);
    }

    #[test]
    fn pyrange_does_not_underflow_near_min() {
        let mut r = PyRange::new(i64::MIN + 2, i64::MIN, -5).unwrap();
        assert_eq!(r.next(), Some(i64::MIN + 2));
        assert_eq!(r.next(), None);
    }

    #[test]
    fn arr_dim_rejects_negative() {
        assert!(matches!(py_arr_dim(-1), Err(CoreError::Value(_))));
        assert_eq!(py_arr_dim(0), Ok(0));
        assert_eq!(py_arr_dim(8), Ok(8));
    }

    #[test]
    fn slice_step_matches_cpython() {
        let xs = vec![0, 1, 2, 3, 4];
        assert_eq!(
            py_list_slice_step(&xs, None, None, -1).unwrap(),
            vec![4, 3, 2, 1, 0]
        );
        assert_eq!(
            py_list_slice_step(&xs, None, None, 2).unwrap(),
            vec![0, 2, 4]
        );
        assert_eq!(
            py_list_slice_step(&xs, Some(3), Some(0), -1).unwrap(),
            vec![3, 2, 1]
        );
        assert!(matches!(
            py_list_slice_step(&xs, None, None, 0),
            Err(CoreError::Value(_))
        ));
        assert_eq!(py_str_slice_step("héllo", None, None, -1).unwrap(), "olléh");
    }

    #[test]
    fn str_and_int_builtins_match_cpython() {
        assert_eq!(py_str_repr("a'b"), "\"a'b\"");
        assert_eq!(py_str_repr("a\x00b\n"), "'a\\x00b\\n'");
        assert_eq!(
            py_str_splitlines("a\rb\r\nc\x0bd\u{2028}e"),
            vec!["a", "b", "c", "d", "e"]
        );
        assert_eq!(py_chr(65).unwrap(), "A");
        assert!(py_chr(-1).is_err());
        assert_eq!(py_ord("é").unwrap(), 0xe9);
        assert!(py_ord("ab").is_err());
        assert_eq!(py_hex(-255), "-0xff");
        assert_eq!(py_oct(8), "0o10");
        assert_eq!(py_bin(-5), "-0b101");
        assert_eq!(py_int_bit_length(0), 0);
        assert_eq!(py_int_bit_length(-37), 6);
        assert_eq!(py_int_bit_count(-7), 3);
        assert_eq!(py_str_title("hello world"), "Hello World");
        assert_eq!(py_str_center("ab", 5).unwrap(), "  ab ");
        assert!(py_str_isdigit("²3"));
        assert!(!py_str_isdigit("½"));
        assert_eq!(
            py_str_rpartition("a/b/c", "/").unwrap(),
            ("a/b".into(), "/".into(), "c".into())
        );
    }
}

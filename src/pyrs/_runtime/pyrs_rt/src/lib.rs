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
    Custom(u32, String),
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
            | CoreError::Custom(_, m) => m.clone(),
        }
    }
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
pub fn py_floor_div_i64(a: i64, b: i64) -> Result<i64, CoreError> {
    if b == 0 {
        return Err(CoreError::ZeroDivision("integer division or modulo by zero".to_string()));
    }
    if a == i64::MIN && b == -1 {
        return Err(CoreError::Limit("integer overflow in floor division".to_string()));
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) { Ok(q - 1) } else { Ok(q) }
}

#[inline]
pub fn py_mod_i64(a: i64, b: i64) -> Result<i64, CoreError> {
    if b == 0 {
        return Err(CoreError::ZeroDivision("integer modulo by zero".to_string()));
    }
    if a == i64::MIN && b == -1 {
        return Ok(0);
    }
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) { Ok(r + b) } else { Ok(r) }
}

#[inline]
pub fn py_rshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
    if b < 0 {
        return Err(CoreError::Value("negative shift count".to_string()));
    }
    if b >= 64 {
        return Ok(if a < 0 { -1 } else { 0 });
    }
    Ok(a >> (b as u32))
}

#[inline]
pub fn py_abs_i64(a: i64) -> Result<i64, CoreError> {
    a.checked_abs().ok_or_else(|| CoreError::Limit("integer overflow in abs()".to_string()))
}

#[inline]
pub fn py_checked_add(a: i64, b: i64) -> Result<i64, CoreError> {
    a.checked_add(b)
        .ok_or_else(|| CoreError::Limit("integer overflow in addition".to_string()))
}

#[inline]
pub fn py_checked_sub(a: i64, b: i64) -> Result<i64, CoreError> {
    a.checked_sub(b)
        .ok_or_else(|| CoreError::Limit("integer overflow in subtraction".to_string()))
}

#[inline]
pub fn py_checked_mul(a: i64, b: i64) -> Result<i64, CoreError> {
    a.checked_mul(b)
        .ok_or_else(|| CoreError::Limit("integer overflow in multiplication".to_string()))
}

#[inline]
pub fn py_checked_neg(a: i64) -> Result<i64, CoreError> {
    a.checked_neg()
        .ok_or_else(|| CoreError::Limit("integer overflow in negation".to_string()))
}

#[inline]
pub fn py_list_get<T: Clone>(xs: &[T], idx: i64) -> Result<T, CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("list index out of range".to_string()));
    }
    Ok(xs[norm as usize].clone())
}

#[inline]
pub fn py_list_get_ref<T>(xs: &[T], idx: i64) -> Result<&T, CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("list index out of range".to_string()));
    }
    Ok(&xs[norm as usize])
}

#[inline]
pub fn py_list_get_mut<T>(xs: &mut [T], idx: i64) -> Result<&mut T, CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("list index out of range".to_string()));
    }
    Ok(&mut xs[norm as usize])
}

#[inline]
pub fn py_list_set<T>(xs: &mut [T], idx: i64, val: T) -> Result<(), CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("list assignment index out of range".to_string()));
    }
    xs[norm as usize] = val;
    Ok(())
}

#[inline]
pub fn py_list_swap<T>(xs: &mut [T], i: i64, j: i64) -> Result<(), CoreError> {
    let len = xs.len() as i64;
    let a = if i < 0 { i + len } else { i };
    let b = if j < 0 { j + len } else { j };
    if a < 0 || a >= len || b < 0 || b >= len {
        return Err(CoreError::Index("list index out of range".to_string()));
    }
    xs.swap(a as usize, b as usize);
    Ok(())
}

#[inline]
pub fn py_list_pop<T>(xs: &mut Vec<T>) -> Result<T, CoreError> {
    xs.pop().ok_or_else(|| CoreError::Index("pop from empty list".to_string()))
}

#[inline]
pub fn py_list_pop_at<T>(xs: &mut Vec<T>, idx: i64) -> Result<T, CoreError> {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("pop index out of range".to_string()));
    }
    Ok(xs.remove(norm as usize))
}

#[inline]
pub fn py_list_insert<T>(xs: &mut Vec<T>, idx: i64, val: T) {
    let len = xs.len() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    let pos = if norm <= 0 { 0 } else if norm >= len { xs.len() } else { norm as usize };
    xs.insert(pos, val);
}

#[inline]
pub fn py_list_index<T: PartialEq>(xs: &[T], val: &T) -> Result<i64, CoreError> {
    xs.iter()
        .position(|x| x == val)
        .map(|i| i as i64)
        .ok_or_else(|| CoreError::Value("value is not in list".to_string()))
}

#[inline]
pub fn py_list_slice<T: Clone>(xs: &[T], start: Option<i64>, stop: Option<i64>) -> Vec<T> {
    let len = xs.len() as i64;
    let clamp = |v: i64| -> usize {
        let norm = if v < 0 { v + len } else { v };
        if norm < 0 { 0 } else if norm > len { len as usize } else { norm as usize }
    };
    let lo = start.map(clamp).unwrap_or(0);
    let hi = stop.map(clamp).unwrap_or(xs.len());
    if lo >= hi { Vec::new() } else { xs[lo..hi].to_vec() }
}

#[inline]
pub fn py_float_to_i64(x: f64) -> Result<i64, CoreError> {
    if x.is_nan() {
        return Err(CoreError::Value("cannot convert float NaN to integer".to_string()));
    }
    if x.is_infinite() || x < (i64::MIN as f64) || x >= (i64::MAX as f64) {
        return Err(float_to_int_error(x));
    }
    Ok(x as i64)
}

#[inline]
pub fn py_math_floor(x: f64) -> Result<i64, CoreError> {
    if x.is_nan() {
        return Err(CoreError::Value("cannot convert float NaN to integer".to_string()));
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
        return Err(CoreError::Value("cannot convert float NaN to integer".to_string()));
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
        return Err(CoreError::Value("cannot convert float NaN to integer".to_string()));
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
        return Err(CoreError::ZeroDivision("integer division or modulo by zero".to_string()));
    }
    if a == i64::MIN && b == -1 {
        return Err(CoreError::Limit("integer overflow in divmod".to_string()));
    }
    let q = a / b;
    let r = a % b;
    if r != 0 && (r < 0) != (b < 0) { Ok((q - 1, r + b)) } else { Ok((q, r)) }
}

#[inline]
pub fn py_pow_mod_i64(base: i64, exp: i64, modulus: i64) -> Result<i64, CoreError> {
    if modulus == 0 {
        return Err(CoreError::Value("pow() 3rd argument cannot be 0".to_string()));
    }
    if exp < 0 {
        return Err(CoreError::Value(
            "negative exponent in 3-arg pow() not supported".to_string(),
        ));
    }
    let m = modulus as i128;
    let mut result: i128 = 1 % m;
    let mut b: i128 = (base as i128).rem_euclid(m.abs());
    let mut e = exp as u64;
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
pub fn py_str_get(s: &str, idx: i64) -> Result<String, CoreError> {
    if s.is_ascii() {
        let b = s.as_bytes();
        let len = b.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("string index out of range".to_string()));
        }
        return Ok((b[norm as usize] as char).to_string());
    }
    let len = s.chars().count() as i64;
    let norm = if idx < 0 { idx + len } else { idx };
    if norm < 0 || norm >= len {
        return Err(CoreError::Index("string index out of range".to_string()));
    }
    Ok(s.chars().nth(norm as usize).unwrap().to_string())
}

#[inline]
pub fn py_str_slice(s: &str, start: Option<i64>, stop: Option<i64>) -> String {
    if s.is_ascii() {
        let len = s.len() as i64;
        let clamp = |v: i64| -> usize {
            let norm = if v < 0 { v + len } else { v };
            if norm < 0 { 0 } else if norm > len { len as usize } else { norm as usize }
        };
        let lo = start.map(clamp).unwrap_or(0);
        let hi = stop.map(clamp).unwrap_or(s.len());
        return if lo >= hi { String::new() } else { s[lo..hi].to_string() };
    }
    let len = s.chars().count() as i64;
    let clamp = |v: i64| -> usize {
        let norm = if v < 0 { v + len } else { v };
        if norm < 0 { 0 } else if norm > len { len as usize } else { norm as usize }
    };
    let lo = start.map(clamp).unwrap_or(0);
    let hi = stop.map(clamp).unwrap_or(len as usize);
    if lo >= hi { String::new() } else { s.chars().skip(lo).take(hi - lo).collect() }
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
pub fn py_str_zfill(s: &str, width: i64) -> String {
    let len = s.chars().count() as i64;
    if width <= len {
        return s.to_string();
    }
    let pad = (width - len) as usize;
    if let Some(rest) = s.strip_prefix('-') {
        format!("-{}{rest}", "0".repeat(pad))
    } else if let Some(rest) = s.strip_prefix('+') {
        format!("+{}{rest}", "0".repeat(pad))
    } else {
        format!("{}{s}", "0".repeat(pad))
    }
}

#[inline]
pub fn py_str_ljust(s: &str, width: i64) -> String {
    let len = s.chars().count() as i64;
    if width <= len { s.to_string() } else { format!("{s}{}", " ".repeat((width - len) as usize)) }
}

#[inline]
pub fn py_str_rjust(s: &str, width: i64) -> String {
    let len = s.chars().count() as i64;
    if width <= len { s.to_string() } else { format!("{}{s}", " ".repeat((width - len) as usize)) }
}

#[inline]
pub fn py_str_partition(s: &str, sep: &str) -> Result<(String, String, String), CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    match s.find(sep) {
        Some(idx) => Ok((s[..idx].to_string(), sep.to_string(), s[idx + sep.len()..].to_string())),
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
            '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{0085}' | '\u{2028}'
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
    Ok((start.map(clamp).unwrap_or(def_start), stop.map(clamp).unwrap_or(def_stop), step))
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
        None => Err(CoreError::Value("list.remove(x): x not in list".to_string())),
    }
}

#[inline]
pub fn py_list_repeat<T: Clone>(xs: &[T], n: i64) -> Vec<T> {
    if n <= 0 || xs.is_empty() {
        return Vec::new();
    }
    let count = n as usize;
    let mut out = Vec::with_capacity(xs.len().saturating_mul(count));
    for _ in 0..count {
        out.extend_from_slice(xs);
    }
    out
}

#[inline]
pub fn py_str_repeat(s: &str, n: i64) -> String {
    if n <= 0 || s.is_empty() {
        return String::new();
    }
    s.repeat(n as usize)
}

#[inline]
pub fn py_chr(code: i64) -> Result<String, CoreError> {
    if !(0..=0x10_FFFF).contains(&code) {
        return Err(CoreError::Value("chr() arg not in range(0x110000)".to_string()));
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
pub fn py_str_isdigit(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_digit()
                || (c.is_numeric()
                    && !matches!(
                        c,
                        '\u{00bc}'..='\u{00be}'
                            | '\u{09f4}'..='\u{09f9}'
                            | '\u{2150}'..='\u{2189}'
                    ))
        })
}

#[inline]
pub fn py_str_isalnum(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric())
}

#[inline]
pub fn py_str_islower(s: &str) -> bool {
    let mut has_cased = false;
    for c in s.chars() {
        if c.is_uppercase() {
            return false;
        }
        if c.is_lowercase() {
            has_cased = true;
        }
    }
    has_cased
}

#[inline]
pub fn py_str_isupper(s: &str) -> bool {
    let mut has_cased = false;
    for c in s.chars() {
        if c.is_lowercase() {
            return false;
        }
        if c.is_uppercase() {
            has_cased = true;
        }
    }
    has_cased
}

#[inline]
pub fn py_str_capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
    }
}

#[inline]
pub fn py_str_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for c in s.chars() {
        if prev_cased {
            out.extend(c.to_lowercase());
        } else {
            out.extend(c.to_uppercase());
        }
        prev_cased = c.is_alphabetic();
    }
    out
}

#[inline]
pub fn py_str_swapcase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_lowercase() {
            out.extend(c.to_uppercase());
        } else if c.is_uppercase() {
            out.extend(c.to_lowercase());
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
        Some(idx) => Ok((s[..idx].to_string(), sep.to_string(), s[idx + sep.len()..].to_string())),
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
        return Err(CoreError::Value("negative dimensions are not allowed".to_string()));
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
            return Err(CoreError::Value("range() arg 3 must not be zero".to_string()));
        }
        Ok(Self { current: start, stop, step, done: false })
    }
}

impl Iterator for PyRange {
    type Item = i64;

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
        return Err(CoreError::Value(
            "negative exponent requires float operands in py-rs".to_string(),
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
pub fn py_lshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
    if b < 0 {
        return Err(CoreError::Value("negative shift count".to_string()));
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
    Err(CoreError::Limit("integer overflow in left shift".to_string()))
}

/// Correctly rounded `int / int`, matching CPython for operands beyond 2**53.
#[inline]
pub fn py_div_i64(a: i64, b: i64) -> Result<f64, CoreError> {
    const EXACT: u64 = 1 << 53;
    if b == 0 {
        return Err(CoreError::ZeroDivision("division by zero".to_string()));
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
    Ok(if (a < 0) != (b < 0) { -magnitude } else { magnitude })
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
    i64::try_from(q * unit)
        .map_err(|_| CoreError::Limit("integer overflow in round()".to_string()))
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
        return Err(CoreError::Value("isqrt() argument must be nonnegative".to_string()));
    }
    Ok(n.isqrt())
}

#[inline]
pub fn py_factorial(n: i64) -> Result<i64, CoreError> {
    if n < 0 {
        return Err(CoreError::Value("factorial() not defined for negative values".to_string()));
    }
    (2..=n)
        .try_fold(1_i64, |acc, k| acc.checked_mul(k))
        .ok_or_else(|| CoreError::Limit("integer overflow in factorial()".to_string()))
}

#[inline]
pub fn py_comb(n: i64, k: i64) -> Result<i64, CoreError> {
    if n < 0 {
        return Err(CoreError::Value("n must be a non-negative integer".to_string()));
    }
    if k < 0 {
        return Err(CoreError::Value("k must be a non-negative integer".to_string()));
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
pub fn py_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float division by zero".to_string()));
    }
    Ok(a / b)
}

/// Port of CPython's `_float_div_mod`, including signed zeros and quotient snapping.
#[inline]
pub fn py_divmod_f64(a: f64, b: f64) -> Result<(f64, f64), CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float divmod()".to_string()));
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
pub fn py_floor_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float floor division by zero".to_string()));
    }
    Ok(py_divmod_f64(a, b)?.0)
}

#[inline]
pub fn py_mod_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float modulo by zero".to_string()));
    }
    let r = a % b;
    if r == 0.0 {
        return Ok(0.0_f64.copysign(b));
    }
    if (r < 0.0) != (b < 0.0) { Ok(r + b) } else { Ok(r) }
}

/// The `**` operator on floats.
#[inline]
pub fn py_pow_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    let r = a.powf(b);
    if r.is_finite() || !a.is_finite() || !b.is_finite() {
        return Ok(r);
    }
    if a == 0.0 {
        return Err(CoreError::ZeroDivision(
            "0.0 cannot be raised to a negative power".to_string(),
        ));
    }
    if r.is_nan() {
        return Err(CoreError::Limit(
            "negative number raised to a fractional power is complex; not supported".to_string(),
        ));
    }
    Err(CoreError::Overflow("(34, 'Numerical result out of range')".to_string()))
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
        format!("{sign}{}{}", String::from_utf8_lossy(&kept), "0".repeat(drop))
    };
    let rounded = text.parse::<f64>().unwrap_or(x);
    if rounded.is_infinite() {
        return Err(CoreError::Overflow("rounded value too large to represent".to_string()));
    }
    Ok(rounded)
}

/// Total order used by `sorted()`: numeric order, `-0.0 == 0.0`, NaN last.
#[inline]
pub fn py_cmp_f64(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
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
        Self { total: start, comp: 0.0 }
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
        if self.comp != 0.0 && self.comp.is_finite() { self.total + self.comp } else { self.total }
    }
}

// ---------------------------------------------------------------------------
// math module
// ---------------------------------------------------------------------------

/// Apply CPython's libm error policy: new NaN is a domain error, new infinity is a range error.
#[inline]
pub fn py_math_check(x: f64, r: f64) -> Result<f64, CoreError> {
    if r.is_finite() || !x.is_finite() && !r.is_nan() || x.is_nan() {
        return Ok(r);
    }
    if r.is_nan() {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Err(CoreError::Overflow("math range error".to_string()))
}

#[inline]
pub fn py_math_sqrt(x: f64) -> Result<f64, CoreError> {
    if x < 0.0 {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Ok(x.sqrt())
}

/// Shared domain check for `log`, `log2`, `log10`.
#[inline]
pub fn py_math_log_arg(x: f64) -> Result<f64, CoreError> {
    if x <= 0.0 {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Ok(x)
}

#[inline]
pub fn py_math_log1p(x: f64) -> Result<f64, CoreError> {
    if x <= -1.0 {
        return Err(CoreError::Value("math domain error".to_string()));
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
        i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_alphanumeric() && b[i + 1].is_ascii_alphanumeric()
    });
    if ok { Some(s.replace('_', "")) } else { None }
}

pub fn py_parse_int(s: &str, base: i64) -> Result<i64, CoreError> {
    // Plain short decimals cannot overflow and need no normalisation.
    if base == 10 && (1..=18).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(s.bytes().fold(0, |n, b| n * 10 + i64::from(b - b'0')));
    }
    if base != 0 && !(2..=36).contains(&base) {
        return Err(CoreError::Value("int() base must be >= 2 and <= 36, or 0".to_string()));
    }
    let invalid = || {
        CoreError::Value(format!("invalid literal for int() with base {base}: {}", py_str_repr(s)))
    };
    let t = s.trim_matches(py_is_space);
    if t.chars().any(|c| !c.is_ascii() && c.is_numeric()) {
        return Err(CoreError::Limit("int() of non-ASCII digits is not supported".to_string()));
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
        return Err(CoreError::Limit("float() of non-ASCII digits is not supported".to_string()));
    }
    strip_underscores(t)
        .and_then(|v| v.parse::<f64>().ok())
        .ok_or_else(|| {
            CoreError::Value(format!("could not convert string to float: {}", py_str_repr(s)))
        })
}

/// `repr(float)`: shortest round-trip digits with CPython's exponent thresholds.
pub fn py_float_str(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let abs = x.abs();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        return fix_exponent(&format!("{x:e}"));
    }
    let s = format!("{x}");
    if s.contains('.') { s } else { format!("{s}.0") }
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
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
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
                // The leading letter keeps combining marks from being escaped on their own.
                let printable =
                    !ch.is_ascii_control() && !format!("{:?}", format!("a{ch}")).contains("\\u{");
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
        if *self { "True".to_string() } else { "False".to_string() }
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

impl<K: PyRepr, V: PyRepr> PyRepr for indexmap::IndexMap<K, V> {
    fn py_repr(&self) -> String {
        let items: Vec<String> =
            self.iter().map(|(k, v)| format!("{}: {}", k.py_repr(), v.py_repr())).collect();
        format!("{{{}}}", items.join(", "))
    }
}

impl<T: PyRepr> PyRepr for std::collections::HashSet<T> {
    fn py_repr(&self) -> String {
        if self.is_empty() {
            return "set()".to_string();
        }
        let items: Vec<String> = self.iter().map(PyRepr::py_repr).collect();
        format!("{{{}}}", items.join(", "))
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
            text.parse().ok().filter(|&n| n <= i32::MAX as usize).map(Some).ok_or_else(|| {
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
        Ok(Self { fill, align, sign, alt, width, group, prec, ty })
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
        let split = body.find(|ch: char| !ch.is_ascii_alphanumeric()).unwrap_or(body.len());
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
    CoreError::Value(format!("Unknown format code '{ty}' for object of type '{type_name}'"))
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
    format!("{}{exp}", mantissa.trim_end_matches('0').trim_end_matches('.'))
}

/// C-style `%g` conversion; `dot_zero` selects the variant used when no type code is given.
fn format_general(x: f64, prec: usize, alt: bool, dot_zero: bool) -> String {
    let p = prec.max(1);
    let sci = format!("{x:.prec$e}", prec = p - 1);
    let exp: i64 = sci.split_once('e').and_then(|(_, e)| e.parse().ok()).unwrap_or(0);
    let limit = p as i64 - i64::from(dot_zero);
    if x != 0.0 && (exp < -4 || exp >= limit) {
        let fixed = fix_exponent(&sci);
        return if alt { fixed } else { trim_zeros(&fixed) };
    }
    let text = format!("{x:.prec$}", prec = (p as i64 - 1 - exp).max(0) as usize);
    let text = if alt { text } else { trim_zeros(&text) };
    if dot_zero && !text.contains('.') { format!("{text}.0") } else { text }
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
            Some('f') => format!("{mag:.prec$}"),
            Some('%') => format!("{:.prec$}", mag * 100.0),
            Some('e') => fix_exponent(&format!("{mag:.prec$e}")),
            Some(_) => format_general(mag, prec, f.alt, false),
            None => match f.prec {
                Some(p) => format_general(mag, p, f.alt, true),
                None => py_float_str(mag),
            },
        }
    };
    if f.ty == Some('%') {
        body.push('%');
    }
    if matches!(f.ty, Some('E' | 'F' | 'G')) {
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
    let f = if f.align == Some('=') { FormatSpec { align: Some('<'), ..f } } else { f };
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
    s.split(py_is_space).filter(|p| !p.is_empty()).map(str::to_string).collect()
}

/// `str.split(sep, maxsplit)`; a negative `maxsplit` means unlimited.
#[inline]
pub fn py_str_splitn(s: &str, sep: &str, maxsplit: i64) -> Result<Vec<String>, CoreError> {
    if sep.is_empty() {
        return Err(CoreError::Value("empty separator".to_string()));
    }
    let limit = if maxsplit < 0 { usize::MAX } else { (maxsplit as usize).saturating_add(1) };
    Ok(s.splitn(limit, sep).map(str::to_string).collect())
}

#[inline]
pub fn py_str_center(s: &str, width: i64) -> String {
    let len = s.chars().count() as i64;
    if width <= len {
        return s.to_string();
    }
    let pad = width - len;
    let left = pad / 2 + (pad & width & 1);
    format!("{}{s}{}", " ".repeat(left as usize), " ".repeat((pad - left) as usize))
}

// ---------------------------------------------------------------------------
// Containers
// ---------------------------------------------------------------------------

#[inline]
pub fn py_set_pop<T: Eq + std::hash::Hash + Clone>(
    s: &mut std::collections::HashSet<T>,
) -> Result<T, CoreError> {
    let val = s
        .iter()
        .next()
        .cloned()
        .ok_or_else(|| CoreError::Key("pop from an empty set".to_string()))?;
    s.remove(&val);
    Ok(val)
}

#[inline]
pub fn py_dict_merge<K: Eq + std::hash::Hash + Clone, V: Clone>(
    a: &indexmap::IndexMap<K, V>,
    b: &indexmap::IndexMap<K, V>,
) -> indexmap::IndexMap<K, V> {
    let mut out = a.clone();
    for (k, v) in b {
        out.insert(k.clone(), v.clone());
    }
    out
}

/// `xs[start:stop] = values`.
#[inline]
pub fn py_list_set_slice<T>(xs: &mut Vec<T>, start: Option<i64>, stop: Option<i64>, values: Vec<T>) {
    let len = xs.len() as i64;
    let clamp = |i: i64| if i < 0 { (i + len).max(0) } else { i.min(len) };
    let from = clamp(start.unwrap_or(0));
    let to = clamp(stop.unwrap_or(len)).max(from);
    xs.splice(from as usize..to as usize, values);
}

/// Length check behind `a, b = some_list`.
#[inline]
pub fn py_check_unpack(got: usize, want: usize) -> Result<(), CoreError> {
    if got < want {
        return Err(CoreError::Value(format!(
            "not enough values to unpack (expected {want}, got {got})"
        )));
    }
    if got > want {
        return Err(CoreError::Value(format!("too many values to unpack (expected {want})")));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Recursion guard
// ---------------------------------------------------------------------------

thread_local! {
    static PYRS_STACK_BASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Raise `RecursionError` before native recursion can overflow the C stack and kill the process.
#[inline(never)]
pub fn py_check_recursion() -> Result<(), CoreError> {
    const LIMIT: usize = if cfg!(windows) { 768 * 1024 } else { 4 * 1024 * 1024 };
    let marker = 0_u8;
    let here = std::ptr::from_ref(&marker) as usize;
    let base = PYRS_STACK_BASE.get();
    if base == 0 || here > base {
        PYRS_STACK_BASE.set(here);
        return Ok(());
    }
    if base - here > LIMIT {
        return Err(CoreError::Recursion("maximum recursion depth exceeded".to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_int_fast_path_agrees_with_slow_path() {
        for (text, want) in [("0", 0), ("007", 7), ("999999999999999999", 999_999_999_999_999_999)] {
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
        assert_eq!(py_list_slice_step(&xs, None, None, -1).unwrap(), vec![4, 3, 2, 1, 0]);
        assert_eq!(py_list_slice_step(&xs, None, None, 2).unwrap(), vec![0, 2, 4]);
        assert_eq!(py_list_slice_step(&xs, Some(3), Some(0), -1).unwrap(), vec![3, 2, 1]);
        assert!(matches!(py_list_slice_step(&xs, None, None, 0), Err(CoreError::Value(_))));
        assert_eq!(py_str_slice_step("héllo", None, None, -1).unwrap(), "olléh");
    }

    #[test]
    fn str_and_int_builtins_match_cpython() {
        assert_eq!(py_str_repr("a'b"), "\"a'b\"");
        assert_eq!(py_str_repr("a\x00b\n"), "'a\\x00b\\n'");
        assert_eq!(py_str_splitlines("a\rb\r\nc\x0bd\u{2028}e"), vec!["a", "b", "c", "d", "e"]);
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
        assert_eq!(py_str_center("ab", 5), "  ab ");
        assert!(py_str_isdigit("²3"));
        assert!(!py_str_isdigit("½"));
        assert_eq!(py_str_rpartition("a/b/c", "/").unwrap(), ("a/b".into(), "/".into(), "c".into()));
    }
}

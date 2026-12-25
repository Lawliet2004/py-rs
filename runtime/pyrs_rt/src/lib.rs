//! Prebuilt safe Rust runtime helpers for py-rs compiled modules.
#![forbid(unsafe_code)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    ZeroDivision(String),
    Value(String),
    Overflow(String),
    Index(String),
    Key(String),
    Type(String),
    Runtime(String),
    Assertion(String),
    NotImplemented(String),
    Custom(u32, String),
}

impl CoreError {
    #[inline]
    pub fn message(&self) -> String {
        match self {
            CoreError::ZeroDivision(m)
            | CoreError::Value(m)
            | CoreError::Overflow(m)
            | CoreError::Index(m)
            | CoreError::Key(m)
            | CoreError::Type(m)
            | CoreError::Runtime(m)
            | CoreError::Assertion(m)
            | CoreError::NotImplemented(m)
            | CoreError::Custom(_, m) => m.clone(),
        }
    }

    #[inline]
    pub fn with_location(self, loc: &str) -> Self {
        let tag = |m: String| if m.is_empty() { format!("[{loc}]") } else { format!("{m} [{loc}]") };
        match self {
            CoreError::ZeroDivision(m) => CoreError::ZeroDivision(tag(m)),
            CoreError::Value(m) => CoreError::Value(tag(m)),
            CoreError::Overflow(m) => CoreError::Overflow(tag(m)),
            CoreError::Index(m) => CoreError::Index(tag(m)),
            CoreError::Key(m) => CoreError::Key(tag(m)),
            CoreError::Type(m) => CoreError::Type(tag(m)),
            CoreError::Runtime(m) => CoreError::Runtime(tag(m)),
            CoreError::Assertion(m) => CoreError::Assertion(tag(m)),
            CoreError::NotImplemented(m) => CoreError::NotImplemented(tag(m)),
            CoreError::Custom(id, m) => CoreError::Custom(id, tag(m)),
        }
    }
}

#[inline]
pub fn py_floor_div_i64(a: i64, b: i64) -> Result<i64, CoreError> {
    if b == 0 {
        return Err(CoreError::ZeroDivision("integer division or modulo by zero".to_string()));
    }
    if a == i64::MIN && b == -1 {
        return Err(CoreError::Overflow("integer overflow in floor division".to_string()));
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
pub fn py_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float division by zero".to_string()));
    }
    Ok(a / b)
}

#[inline]
pub fn py_floor_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float floor division by zero".to_string()));
    }
    Ok((a / b).floor())
}

#[inline]
pub fn py_mod_f64(a: f64, b: f64) -> Result<f64, CoreError> {
    if b == 0.0 {
        return Err(CoreError::ZeroDivision("float modulo by zero".to_string()));
    }
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) { Ok(r + b) } else { Ok(r) }
}

#[inline]
pub fn py_pow_i64(base: i64, exp: i64) -> Result<i64, CoreError> {
    if exp < 0 {
        return Err(CoreError::Value(
            "negative exponent requires float operands in py-rs".to_string(),
        ));
    }
    let exp_u32 = u32::try_from(exp)
        .map_err(|_| CoreError::Overflow("exponent out of range for i64".to_string()))?;
    base.checked_pow(exp_u32)
        .ok_or_else(|| CoreError::Overflow("integer overflow in exponentiation".to_string()))
}

#[inline]
pub fn py_lshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
    if b < 0 {
        return Err(CoreError::Value("negative shift count".to_string()));
    }
    let shift = u32::try_from(b)
        .map_err(|_| CoreError::Overflow("shift count out of range for i64".to_string()))?;
    a.checked_shl(shift)
        .ok_or_else(|| CoreError::Overflow("shift count out of range for i64".to_string()))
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
    a.checked_abs().ok_or_else(|| CoreError::Overflow("integer overflow in abs()".to_string()))
}

#[inline]
pub fn py_checked_add(a: i64, b: i64) -> Result<i64, CoreError> {
    a.checked_add(b)
        .ok_or_else(|| CoreError::Overflow("integer overflow in addition".to_string()))
}

#[inline]
pub fn py_checked_sub(a: i64, b: i64) -> Result<i64, CoreError> {
    a.checked_sub(b)
        .ok_or_else(|| CoreError::Overflow("integer overflow in subtraction".to_string()))
}

#[inline]
pub fn py_checked_mul(a: i64, b: i64) -> Result<i64, CoreError> {
    a.checked_mul(b)
        .ok_or_else(|| CoreError::Overflow("integer overflow in multiplication".to_string()))
}

#[inline]
pub fn py_checked_neg(a: i64) -> Result<i64, CoreError> {
    a.checked_neg()
        .ok_or_else(|| CoreError::Overflow("integer overflow in negation".to_string()))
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
        return Err(CoreError::Overflow(
            "cannot convert float infinity or out-of-range to integer".to_string(),
        ));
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
        return Err(CoreError::Overflow(
            "cannot convert float infinity or out-of-range to integer".to_string(),
        ));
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
        return Err(CoreError::Overflow(
            "cannot convert float infinity or out-of-range to integer".to_string(),
        ));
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
        return Err(CoreError::Overflow(
            "cannot convert float infinity or out-of-range to integer".to_string(),
        ));
    }
    Ok(r as i64)
}

#[inline]
pub fn py_round_ndigits(x: f64, ndigits: i64) -> f64 {
    let factor = 10_f64.powi(ndigits as i32);
    (x * factor).round_ties_even() / factor
}

#[inline]
pub fn py_divmod_i64(a: i64, b: i64) -> Result<(i64, i64), CoreError> {
    if b == 0 {
        return Err(CoreError::ZeroDivision("integer division or modulo by zero".to_string()));
    }
    if a == i64::MIN && b == -1 {
        return Err(CoreError::Overflow("integer overflow in divmod".to_string()));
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
pub fn py_parse_int(s: &str, base: i64) -> Result<i64, CoreError> {
    let t = s.trim();
    if base != 0 && !(2..=36).contains(&base) {
        return Err(CoreError::Value("int() base must be >= 2 and <= 36, or 0".to_string()));
    }
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r)
    } else {
        (false, t)
    };
    let (radix, digits) = if base == 0 {
        if let Some(d) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            (16u32, d)
        } else if let Some(d) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
            (2u32, d)
        } else if let Some(d) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
            (8u32, d)
        } else {
            (10u32, rest)
        }
    } else if base == 16 {
        (16u32, rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")).unwrap_or(rest))
    } else if base == 2 {
        (2u32, rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")).unwrap_or(rest))
    } else if base == 8 {
        (8u32, rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")).unwrap_or(rest))
    } else {
        (base as u32, rest)
    };
    let signed = if neg { format!("-{digits}") } else { digits.to_string() };
    i64::from_str_radix(&signed, radix)
        .map_err(|_| CoreError::Value(format!("invalid literal for int() with base {base}: '{s}'")))
}

#[inline]
pub fn py_parse_float(s: &str) -> Result<f64, CoreError> {
    s.trim()
        .parse::<f64>()
        .map_err(|_| CoreError::Value(format!("could not convert string to float: '{s}'")))
}

#[inline]
pub fn py_float_str(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { "inf".to_string() } else { "-inf".to_string() };
    }
    let s = format!("{x}");
    if s.contains('.') || s.contains('e') || s.contains('E') { s } else { format!("{s}.0") }
}

#[inline]
pub fn py_str_repr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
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
    s.lines().map(|l| l.to_string()).collect()
}

#[inline]
pub fn py_math_sqrt(x: f64) -> Result<f64, CoreError> {
    if x < 0.0 {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Ok(x.sqrt())
}

#[inline]
pub fn py_math_log(x: f64) -> Result<f64, CoreError> {
    if x <= 0.0 {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Ok(x.ln())
}

#[inline]
pub fn py_math_log10(x: f64) -> Result<f64, CoreError> {
    if x <= 0.0 {
        return Err(CoreError::Value("math domain error".to_string()));
    }
    Ok(x.log10())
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

#[cfg(test)]
mod tests {
    use super::*;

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
}

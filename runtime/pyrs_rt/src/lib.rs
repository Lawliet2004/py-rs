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
            c if (c as u32) < 0x20 || c == '\x7f' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            _ => out.push(ch),
        }
    }
    out.push(quote);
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
pub fn py_str_center(s: &str, width: i64) -> String {
    let len = s.chars().count() as i64;
    if width <= len {
        return s.to_string();
    }
    let total = (width - len) as usize;
    let left = total / 2;
    let right = total - left;
    format!("{}{s}{}", " ".repeat(left), " ".repeat(right))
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
    a: &std::collections::HashMap<K, V>,
    b: &std::collections::HashMap<K, V>,
) -> std::collections::HashMap<K, V> {
    let mut out = a.clone();
    for (k, v) in b {
        out.insert(k.clone(), v.clone());
    }
    out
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
        assert_eq!(py_str_center("ab", 5), " ab  ");
        assert!(py_str_isdigit("²3"));
        assert!(!py_str_isdigit("½"));
        assert_eq!(py_str_rpartition("a/b/c", "/").unwrap(), ("a/b".into(), "/".into(), "c".into()));
    }
}

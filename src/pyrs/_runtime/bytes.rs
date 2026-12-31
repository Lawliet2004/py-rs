//! `bytes` and `bytearray`, kept as lists of numbers from 0 to 255.
use super::{CoreError, py_check_memory};

fn value(text: &str) -> CoreError {
    CoreError::Value(text.to_string())
}

/// One value that is stored in a `bytearray`.
pub fn byte(v: i64) -> Result<i64, CoreError> {
    if (0..256).contains(&v) { Ok(v) } else { Err(value("byte must be in range(0, 256)")) }
}

/// `bytes(items)` and `bytearray(items)`.
pub fn from_items(items: &[i64], kind: &str) -> Result<Vec<i64>, CoreError> {
    if items.iter().all(|v| (0..256).contains(v)) {
        return Ok(items.to_vec());
    }
    Err(CoreError::Value(format!("{kind} must be in range(0, 256)")))
}

pub fn zeros(n: i64) -> Result<Vec<i64>, CoreError> {
    if n < 0 {
        return Err(value("negative count"));
    }
    py_check_memory(n as usize, size_of::<i64>())?;
    Ok(vec![0; n as usize])
}

fn position(len: usize, index: i64, text: &str) -> Result<usize, CoreError> {
    let at = if index < 0 { index + len as i64 } else { index };
    if at < 0 || at >= len as i64 {
        return Err(CoreError::Index(text.to_string()));
    }
    Ok(at as usize)
}

pub fn get(b: &[i64], index: i64, text: &str) -> Result<i64, CoreError> {
    Ok(b[position(b.len(), index, text)?])
}

pub fn set(b: &mut [i64], index: i64, v: i64) -> Result<(), CoreError> {
    let v = byte(v)?;
    let at = position(b.len(), index, "bytearray index out of range")?;
    b[at] = v;
    Ok(())
}

/// The bytes as Python wants them.
pub fn raw(b: &[i64]) -> Vec<u8> {
    b.iter().map(|v| *v as u8).collect()
}

pub fn text(b: &[i64]) -> Option<String> {
    String::from_utf8(raw(b)).ok()
}

pub fn encode(s: &str) -> Vec<i64> {
    s.bytes().map(i64::from).collect()
}

pub fn hex(b: &[i64]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(b.len() * 2);
    for v in b {
        let _ = write!(out, "{v:02x}");
    }
    out
}

/// `repr()` of `bytes`; a `bytearray` puts a backslash before every single quote.
pub fn repr(b: &[i64], escape: bool) -> String {
    use std::fmt::Write;
    let quote = if b.contains(&39) && !b.contains(&34) { '"' } else { '\'' };
    let mut out = format!("b{quote}");
    for v in b {
        match *v as u8 {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            c if c as char == quote || (escape && c == b'\'') => {
                out.push('\\');
                out.push(c as char);
            }
            c @ 32..=126 => out.push(c as char),
            c => {
                let _ = write!(out, "\\x{c:02x}");
            }
        }
    }
    out.push(quote);
    out
}

pub fn find(b: &[i64], part: &[i64]) -> i64 {
    if part.is_empty() {
        return 0;
    }
    b.windows(part.len()).position(|w| w == part).map_or(-1, |i| i as i64)
}

pub fn rfind(b: &[i64], part: &[i64]) -> i64 {
    if part.is_empty() {
        return b.len() as i64;
    }
    b.windows(part.len()).rposition(|w| w == part).map_or(-1, |i| i as i64)
}

pub fn index(b: &[i64], part: &[i64]) -> Result<i64, CoreError> {
    let at = find(b, part);
    if at < 0 { Err(value("subsection not found")) } else { Ok(at) }
}

pub fn contains(b: &[i64], part: &[i64]) -> bool {
    find(b, part) >= 0
}

pub fn has(b: &[i64], v: i64) -> Result<bool, CoreError> {
    Ok(b.contains(&byte(v)?))
}

pub fn count(b: &[i64], part: &[i64]) -> i64 {
    if part.is_empty() { b.len() as i64 + 1 } else { pieces(b, part).len() as i64 - 1 }
}

pub fn startswith(b: &[i64], part: &[i64]) -> bool {
    b.starts_with(part)
}

pub fn endswith(b: &[i64], part: &[i64]) -> bool {
    b.ends_with(part)
}

/// What is between the places where `sep`, which is not empty, occurs.
fn pieces(b: &[i64], sep: &[i64]) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let (mut start, mut at) = (0, 0);
    while at + sep.len() <= b.len() {
        if b[at..].starts_with(sep) {
            out.push(b[start..at].to_vec());
            at += sep.len();
            start = at;
        } else {
            at += 1;
        }
    }
    out.push(b[start..].to_vec());
    out
}

pub fn split(b: &[i64], sep: &[i64]) -> Result<Vec<Vec<i64>>, CoreError> {
    if sep.is_empty() { Err(value("empty separator")) } else { Ok(pieces(b, sep)) }
}

fn is_space(v: &i64) -> bool {
    matches!(v, 9..=13 | 32)
}

pub fn words(b: &[i64]) -> Vec<Vec<i64>> {
    b.split(is_space).filter(|w| !w.is_empty()).map(<[i64]>::to_vec).collect()
}

pub fn join(sep: &[i64], parts: &[Vec<i64>]) -> Result<Vec<i64>, CoreError> {
    py_check_memory(parts.len(), size_of_val(sep))?;
    Ok(parts.join(sep))
}

pub fn replace(b: &[i64], old: &[i64], new: &[i64]) -> Result<Vec<i64>, CoreError> {
    if !old.is_empty() {
        return join(new, &pieces(b, old));
    }
    py_check_memory(b.len() + 1, size_of_val(new))?;
    let mut out = new.to_vec();
    for v in b {
        out.push(*v);
        out.extend_from_slice(new);
    }
    Ok(out)
}

fn strip_where(b: &[i64], left: bool, right: bool, drop: impl Fn(&i64) -> bool) -> Vec<i64> {
    let start = if left { b.iter().take_while(|v| drop(v)).count() } else { 0 };
    let rest = &b[start..];
    let end = if right { rest.iter().rev().take_while(|v| drop(v)).count() } else { 0 };
    rest[..rest.len() - end].to_vec()
}

pub fn strip(b: &[i64]) -> Vec<i64> {
    strip_where(b, true, true, is_space)
}

pub fn lstrip(b: &[i64]) -> Vec<i64> {
    strip_where(b, true, false, is_space)
}

pub fn rstrip(b: &[i64]) -> Vec<i64> {
    strip_where(b, false, true, is_space)
}

pub fn strip_these(b: &[i64], these: &[i64]) -> Vec<i64> {
    strip_where(b, true, true, |v| these.contains(v))
}

pub fn lstrip_these(b: &[i64], these: &[i64]) -> Vec<i64> {
    strip_where(b, true, false, |v| these.contains(v))
}

pub fn rstrip_these(b: &[i64], these: &[i64]) -> Vec<i64> {
    strip_where(b, false, true, |v| these.contains(v))
}

pub fn upper(b: &[i64]) -> Vec<i64> {
    b.iter().map(|v| if (97..123).contains(v) { v - 32 } else { *v }).collect()
}

pub fn lower(b: &[i64]) -> Vec<i64> {
    b.iter().map(|v| if (65..91).contains(v) { v + 32 } else { *v }).collect()
}

fn is_little(order: &str) -> Result<bool, CoreError> {
    match order {
        "little" => Ok(true),
        "big" => Ok(false),
        _ => Err(value("byteorder must be either 'little' or 'big'")),
    }
}

/// `int.from_bytes(b, order, signed=signed)`.
pub fn to_int(b: &[i64], order: &str, signed: bool) -> Result<i64, CoreError> {
    let little = is_little(order)?;
    let mut big: Vec<u8> = raw(b);
    if little {
        big.reverse();
    }
    let negative = signed && big.first().is_some_and(|v| *v >= 128);
    let fill = if negative { 255 } else { 0 };
    let extra = big.len().saturating_sub(8);
    let mut all = [fill; 8];
    for (to, from) in all.iter_mut().rev().zip(big.iter().rev()) {
        *to = *from;
    }
    let found = i64::from_be_bytes(all);
    if big[..extra].iter().any(|v| *v != fill) || (found < 0) != negative {
        return Err(CoreError::Limit("integer does not fit into 64 bits".to_string()));
    }
    Ok(found)
}

/// `n.to_bytes(length, order, signed=signed)`.
pub fn of_int(n: i64, length: i64, order: &str, signed: bool) -> Result<Vec<i64>, CoreError> {
    let little = is_little(order)?;
    if length < 0 {
        return Err(value("length argument must be non-negative"));
    }
    if n < 0 && !signed {
        return Err(CoreError::Overflow("can't convert negative int to unsigned".to_string()));
    }
    let bits = 8 * i128::from(length) - i128::from(signed);
    let needed = if n < 0 { 64 - (!n).leading_zeros() } else { 64 - n.leading_zeros() };
    if i128::from(needed) > bits && !(n == 0 && length == 0) {
        return Err(CoreError::Overflow("int too big to convert".to_string()));
    }
    py_check_memory(length as usize, size_of::<i64>())?;
    let all = n.to_be_bytes();
    let fill = if n < 0 { 255 } else { 0 };
    let mut out: Vec<i64> = (0..length as usize)
        .map(|back| if back < 8 { i64::from(all[7 - back]) } else { fill })
        .collect();
    if !little {
        out.reverse();
    }
    Ok(out)
}

/// Marks numbers that Python shows as `bytes`.
#[derive(PartialEq, Eq, Hash)]
pub struct ByteString(pub Vec<i64>);

impl super::PyRepr for ByteString {
    fn py_repr(&self) -> String {
        repr(&self.0, false)
    }
}

/// Marks numbers that Python shows as a `bytearray`.
#[derive(PartialEq, Eq, Hash)]
pub struct ByteList(pub Vec<i64>);

impl super::PyRepr for ByteList {
    fn py_repr(&self) -> String {
        format!("bytearray({})", repr(&self.0, true))
    }
}

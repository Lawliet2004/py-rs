"""Emit safe Rust 2024 + PyO3 0.30 code from py-rs Typed IR."""

from __future__ import annotations

import math

from pyrs.ir import (
    ArrayAllocExpr,
    ArrayAttrExpr,
    ArrayType,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    BreakStmt,
    CallExpr,
    ClassIR,
    ClassType,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ConstRefExpr,
    ConstructExpr,
    ContinueStmt,
    DeclLocalStmt,
    DictCompExpr,
    DictLitExpr,
    DictType,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    FieldAssignStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    FStringExpr,
    FStringPart,
    FunctionIR,
    GenReduceExpr,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    IsInstanceExpr,
    ListCompExpr,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MathConstExpr,
    MethodCallExpr,
    MethodIR,
    ModuleIR,
    NoneExpr,
    OptionalType,
    ParamMode,
    PassStmt,
    PyrsType,
    RaiseStmt,
    ReturnStmt,
    SetCompExpr,
    SetLitExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    UnionType,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
)

RUST_KEYWORDS = frozenset(
    {
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "dyn",
        "else",
        "enum",
        "extern",
        "false",
        "fn",
        "for",
        "gen",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "static",
        "struct",
        "trait",
        "true",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
        "abstract",
        "become",
        "box",
        "do",
        "final",
        "macro",
        "override",
        "priv",
        "try",
        "typeof",
        "unsized",
        "virtual",
        "yield",
    }
)


def _rust_ident(name: str) -> str:
    return f"r#{name}" if name in RUST_KEYWORDS else name


def _strip_outer_parens(code: str) -> str:
    """Remove redundant matching outermost parentheses (e.g., `(a < b)` -> `a < b`)."""
    while len(code) >= 2 and code[0] == "(" and code[-1] == ")":
        depth = 0
        matched_end = False
        for idx, ch in enumerate(code):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    matched_end = idx == len(code) - 1
                    break
        if matched_end:
            code = code[1:-1]
        else:
            break
    return code


def _rust_string_literal(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("\0", "\\0")
    )
    return f'"{escaped}".to_string()'


def _rust_float_literal(value: float) -> str:
    if math.isnan(value):
        return "f64::NAN"
    if math.isinf(value):
        return "f64::INFINITY" if value > 0 else "f64::NEG_INFINITY"
    text = repr(float(value))
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}_f64"


HELPER_DEFS: dict[str, str] = {
    "py_floor_div_i64": """\
    #[inline]
    fn py_floor_div_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b == 0 {
            return Err(CoreError::ZeroDivision("integer division or modulo by zero".to_string()));
        }
        if a == i64::MIN && b == -1 {
            return Err(CoreError::Overflow("integer overflow in floor division".to_string()));
        }
        let q = a / b;
        let r = a % b;
        if r != 0 && (r < 0) != (b < 0) {
            Ok(q - 1)
        } else {
            Ok(q)
        }
    }""",
    "py_mod_i64": """\
    #[inline]
    fn py_mod_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b == 0 {
            return Err(CoreError::ZeroDivision("integer modulo by zero".to_string()));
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
    }""",
    "py_div_f64": """\
    #[inline]
    fn py_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
        if b == 0.0 {
            return Err(CoreError::ZeroDivision("float division by zero".to_string()));
        }
        Ok(a / b)
    }""",
    "py_floor_div_f64": """\
    #[inline]
    fn py_floor_div_f64(a: f64, b: f64) -> Result<f64, CoreError> {
        if b == 0.0 {
            return Err(CoreError::ZeroDivision("float floor division by zero".to_string()));
        }
        Ok((a / b).floor())
    }""",
    "py_mod_f64": """\
    #[inline]
    fn py_mod_f64(a: f64, b: f64) -> Result<f64, CoreError> {
        if b == 0.0 {
            return Err(CoreError::ZeroDivision("float modulo by zero".to_string()));
        }
        let r = a % b;
        if r != 0.0 && (r < 0.0) != (b < 0.0) {
            Ok(r + b)
        } else {
            Ok(r)
        }
    }""",
    "py_pow_i64": """\
    #[inline]
    fn py_pow_i64(base: i64, exp: i64) -> Result<i64, CoreError> {
        if exp < 0 {
            return Err(CoreError::Value(
                "negative exponent requires float operands in py-rs".to_string(),
            ));
        }
        let exp_u32 = u32::try_from(exp)
            .map_err(|_| CoreError::Overflow("exponent out of range for i64".to_string()))?;
        base.checked_pow(exp_u32)
            .ok_or_else(|| CoreError::Overflow("integer overflow in exponentiation".to_string()))
    }""",
    "py_lshift_i64": """\
    #[inline]
    fn py_lshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b < 0 {
            return Err(CoreError::Value("negative shift count".to_string()));
        }
        let shift = u32::try_from(b)
            .map_err(|_| CoreError::Overflow("shift count out of range for i64".to_string()))?;
        a.checked_shl(shift)
            .ok_or_else(|| CoreError::Overflow("shift count out of range for i64".to_string()))
    }""",
    "py_rshift_i64": """\
    #[inline]
    fn py_rshift_i64(a: i64, b: i64) -> Result<i64, CoreError> {
        if b < 0 {
            return Err(CoreError::Value("negative shift count".to_string()));
        }
        if b >= 64 {
            return Ok(if a < 0 { -1 } else { 0 });
        }
        Ok(a >> (b as u32))
    }""",
    "py_abs_i64": """\
    #[inline]
    fn py_abs_i64(a: i64) -> Result<i64, CoreError> {
        a.checked_abs()
            .ok_or_else(|| CoreError::Overflow("integer overflow in abs()".to_string()))
    }""",
    "py_checked_add": """\
    #[inline]
    fn py_checked_add(a: i64, b: i64) -> Result<i64, CoreError> {
        a.checked_add(b)
            .ok_or_else(|| CoreError::Overflow("integer overflow in addition".to_string()))
    }""",
    "py_checked_sub": """\
    #[inline]
    fn py_checked_sub(a: i64, b: i64) -> Result<i64, CoreError> {
        a.checked_sub(b)
            .ok_or_else(|| CoreError::Overflow("integer overflow in subtraction".to_string()))
    }""",
    "py_checked_mul": """\
    #[inline]
    fn py_checked_mul(a: i64, b: i64) -> Result<i64, CoreError> {
        a.checked_mul(b)
            .ok_or_else(|| CoreError::Overflow("integer overflow in multiplication".to_string()))
    }""",
    "py_checked_neg": """\
    #[inline]
    fn py_checked_neg(a: i64) -> Result<i64, CoreError> {
        a.checked_neg()
            .ok_or_else(|| CoreError::Overflow("integer overflow in negation".to_string()))
    }""",
    "py_list_get": """\
    #[inline]
    fn py_list_get<T: Clone>(xs: &[T], idx: i64) -> Result<T, CoreError> {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("list index out of range".to_string()));
        }
        Ok(xs[norm as usize].clone())
    }""",
    "py_list_get_mut": """\
    #[inline]
    fn py_list_get_mut<T>(xs: &mut [T], idx: i64) -> Result<&mut T, CoreError> {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("list index out of range".to_string()));
        }
        Ok(&mut xs[norm as usize])
    }""",
    "py_float_to_i64": """\
    #[inline]
    fn py_float_to_i64(x: f64) -> Result<i64, CoreError> {
        if x.is_nan() {
            return Err(CoreError::Value("cannot convert float NaN to integer".to_string()));
        }
        if x.is_infinite() || x < (i64::MIN as f64) || x >= (i64::MAX as f64) {
            return Err(CoreError::Overflow(
                "cannot convert float infinity or out-of-range to integer".to_string(),
            ));
        }
        Ok(x as i64)
    }""",
    "py_math_floor": """\
    #[inline]
    fn py_math_floor(x: f64) -> Result<i64, CoreError> {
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
    }""",
    "py_math_ceil": """\
    #[inline]
    fn py_math_ceil(x: f64) -> Result<i64, CoreError> {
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
    }""",
    "py_round_i64": """\
    #[inline]
    fn py_round_i64(x: f64) -> Result<i64, CoreError> {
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
    }""",
    "py_list_set": """\
    #[inline]
    fn py_list_set<T>(xs: &mut [T], idx: i64, val: T) -> Result<(), CoreError> {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("list assignment index out of range".to_string()));
        }
        xs[norm as usize] = val;
        Ok(())
    }""",
    "py_list_pop": """\
    #[inline]
    fn py_list_pop<T>(xs: &mut Vec<T>) -> Result<T, CoreError> {
        xs.pop().ok_or_else(|| CoreError::Index("pop from empty list".to_string()))
    }""",
    "py_list_pop_at": """\
    #[inline]
    fn py_list_pop_at<T>(xs: &mut Vec<T>, idx: i64) -> Result<T, CoreError> {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("pop index out of range".to_string()));
        }
        Ok(xs.remove(norm as usize))
    }""",
    "py_list_insert": """\
    #[inline]
    fn py_list_insert<T>(xs: &mut Vec<T>, idx: i64, val: T) {
        let len = xs.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        let pos = if norm <= 0 { 0 } else if norm >= len { xs.len() } else { norm as usize };
        xs.insert(pos, val);
    }""",
    "py_list_index": """\
    #[inline]
    fn py_list_index<T: PartialEq>(xs: &[T], val: &T) -> Result<i64, CoreError> {
        xs.iter()
            .position(|x| x == val)
            .map(|i| i as i64)
            .ok_or_else(|| CoreError::Value("value is not in list".to_string()))
    }""",
    "py_parse_int": """\
    #[inline]
    fn py_parse_int(s: &str, base: i64) -> Result<i64, CoreError> {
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
        i64::from_str_radix(&signed, radix).map_err(|_| {
            CoreError::Value(format!("invalid literal for int() with base {base}: '{s}'"))
        })
    }""",
    "py_parse_float": """\
    #[inline]
    fn py_parse_float(s: &str) -> Result<f64, CoreError> {
        s.trim()
            .parse::<f64>()
            .map_err(|_| CoreError::Value(format!("could not convert string to float: '{s}'")))
    }""",
    "py_float_str": """\
    #[inline]
    fn py_float_str(x: f64) -> String {
        if x.is_nan() {
            return "nan".to_string();
        }
        if x.is_infinite() {
            return if x.is_sign_positive() { "inf".to_string() } else { "-inf".to_string() };
        }
        let s = format!("{x}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    }""",
    "py_str_repr": """\
    #[inline]
    fn py_str_repr(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('\\'');
        for ch in s.chars() {
            match ch {
                '\\\\' => out.push_str("\\\\\\\\"),
                '\\'' => out.push_str("\\\\'"),
                '\\n' => out.push_str("\\\\n"),
                '\\r' => out.push_str("\\\\r"),
                '\\t' => out.push_str("\\\\t"),
                _ => out.push(ch),
            }
        }
        out.push('\\'');
        out
    }""",
    "py_round_ndigits": """\
    #[inline]
    fn py_round_ndigits(x: f64, ndigits: i64) -> f64 {
        let factor = 10_f64.powi(ndigits as i32);
        (x * factor).round_ties_even() / factor
    }""",
    "py_divmod_i64": """\
    #[inline]
    fn py_divmod_i64(a: i64, b: i64) -> Result<(i64, i64), CoreError> {
        if b == 0 {
            return Err(CoreError::ZeroDivision("integer division or modulo by zero".to_string()));
        }
        if a == i64::MIN && b == -1 {
            return Err(CoreError::Overflow("integer overflow in divmod".to_string()));
        }
        let q = a / b;
        let r = a % b;
        if r != 0 && (r < 0) != (b < 0) {
            Ok((q - 1, r + b))
        } else {
            Ok((q, r))
        }
    }""",
    "py_pow_mod_i64": """\
    #[inline]
    fn py_pow_mod_i64(base: i64, exp: i64, modulus: i64) -> Result<i64, CoreError> {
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
    }""",
    "py_str_find": """\
    #[inline]
    fn py_str_find(s: &str, sub: &str) -> i64 {
        match s.find(sub) {
            Some(byte_idx) => s[..byte_idx].chars().count() as i64,
            None => -1,
        }
    }""",
    "py_str_zfill": """\
    #[inline]
    fn py_str_zfill(s: &str, width: i64) -> String {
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
    }""",
    "py_str_ljust": """\
    #[inline]
    fn py_str_ljust(s: &str, width: i64) -> String {
        let len = s.chars().count() as i64;
        if width <= len {
            s.to_string()
        } else {
            format!("{s}{}", " ".repeat((width - len) as usize))
        }
    }""",
    "py_str_rjust": """\
    #[inline]
    fn py_str_rjust(s: &str, width: i64) -> String {
        let len = s.chars().count() as i64;
        if width <= len {
            s.to_string()
        } else {
            format!("{}{s}", " ".repeat((width - len) as usize))
        }
    }""",
    "py_str_partition": """\
    #[inline]
    fn py_str_partition(s: &str, sep: &str) -> Result<(String, String, String), CoreError> {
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
    }""",
    "py_str_splitlines": """\
    #[inline]
    fn py_str_splitlines(s: &str) -> Vec<String> {
        s.lines().map(|l| l.to_string()).collect()
    }""",
    "py_arr1_get": """\
    #[inline]
    fn py_arr1_get<T: Copy>(a: ndarray::ArrayView1<'_, T>, idx: i64) -> Result<T, CoreError> {
        let len = a.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("array index out of range".to_string()));
        }
        Ok(a[norm as usize])
    }""",
    "py_arr1_set": """\
    #[inline]
    fn py_arr1_set<T>(
        mut a: ndarray::ArrayViewMut1<'_, T>,
        idx: i64,
        val: T,
    ) -> Result<(), CoreError> {
        let len = a.len() as i64;
        let norm = if idx < 0 { idx + len } else { idx };
        if norm < 0 || norm >= len {
            return Err(CoreError::Index("array assignment index out of range".to_string()));
        }
        a[norm as usize] = val;
        Ok(())
    }""",
    "py_arr2_get": """\
    #[inline]
    fn py_arr2_get<T: Copy>(
        a: ndarray::ArrayView2<'_, T>,
        i: i64,
        j: i64,
    ) -> Result<T, CoreError> {
        let (rows, cols) = (a.nrows() as i64, a.ncols() as i64);
        let ri = if i < 0 { i + rows } else { i };
        let cj = if j < 0 { j + cols } else { j };
        if ri < 0 || ri >= rows || cj < 0 || cj >= cols {
            return Err(CoreError::Index("2D array index out of range".to_string()));
        }
        Ok(a[[ri as usize, cj as usize]])
    }""",
    "py_arr2_set": """\
    #[inline]
    fn py_arr2_set<T>(
        mut a: ndarray::ArrayViewMut2<'_, T>,
        i: i64,
        j: i64,
        val: T,
    ) -> Result<(), CoreError> {
        let (rows, cols) = (a.nrows() as i64, a.ncols() as i64);
        let ri = if i < 0 { i + rows } else { i };
        let cj = if j < 0 { j + cols } else { j };
        if ri < 0 || ri >= rows || cj < 0 || cj >= cols {
            return Err(CoreError::Index("2D array assignment index out of range".to_string()));
        }
        a[[ri as usize, cj as usize]] = val;
        Ok(())
    }""",
    "py_list_slice": """\
    #[inline]
    fn py_list_slice<T: Clone>(xs: &[T], start: Option<i64>, stop: Option<i64>) -> Vec<T> {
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
    }""",
    "py_str_get": """\
    #[inline]
    fn py_str_get(s: &str, idx: i64) -> Result<String, CoreError> {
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
    }""",
    "py_str_slice": """\
    #[inline]
    fn py_str_slice(s: &str, start: Option<i64>, stop: Option<i64>) -> String {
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
            return if lo >= hi { String::new() } else { s[lo..hi].to_string() };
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
    }""",
    "py_str_split": """\
    #[inline]
    fn py_str_split(s: &str, sep: &str) -> Result<Vec<String>, CoreError> {
        if sep.is_empty() {
            return Err(CoreError::Value("empty separator".to_string()));
        }
        Ok(s.split(sep).map(|part| part.to_string()).collect())
    }""",
    "py_math_sqrt": """\
    #[inline]
    fn py_math_sqrt(x: f64) -> Result<f64, CoreError> {
        if x < 0.0 {
            return Err(CoreError::Value("math domain error".to_string()));
        }
        Ok(x.sqrt())
    }""",
    "py_math_log": """\
    #[inline]
    fn py_math_log(x: f64) -> Result<f64, CoreError> {
        if x <= 0.0 {
            return Err(CoreError::Value("math domain error".to_string()));
        }
        Ok(x.ln())
    }""",
    "py_math_log10": """\
    #[inline]
    fn py_math_log10(x: f64) -> Result<f64, CoreError> {
        if x <= 0.0 {
            return Err(CoreError::Value("math domain error".to_string()));
        }
        Ok(x.log10())
    }""",
    "PyRange": """\
    struct PyRange {
        current: i64,
        stop: i64,
        step: i64,
    }

    impl PyRange {
        #[inline]
        fn new(start: i64, stop: i64, step: i64) -> Result<Self, CoreError> {
            if step == 0 {
                return Err(CoreError::Value("range() arg 3 must not be zero".to_string()));
            }
            Ok(Self {
                current: start,
                stop,
                step,
            })
        }
    }

    impl Iterator for PyRange {
        type Item = i64;

        #[inline]
        fn next(&mut self) -> Option<i64> {
            if (self.step > 0 && self.current < self.stop)
                || (self.step < 0 && self.current > self.stop)
            {
                let val = self.current;
                self.current = self.current.wrapping_add(self.step);
                Some(val)
            } else {
                None
            }
        }
    }""",
}

INDEX_ERROR_HELPERS = frozenset(
    {
        "py_list_get",
        "py_list_get_mut",
        "py_list_set",
        "py_list_pop",
        "py_list_pop_at",
        "py_str_get",
        "py_arr1_get",
        "py_arr1_set",
        "py_arr2_get",
        "py_arr2_set",
    }
)


EXC_TO_VARIANT: dict[str, str] = {
    "ZeroDivisionError": "ZeroDivision",
    "ValueError": "Value",
    "OverflowError": "Overflow",
    "IndexError": "Index",
    "KeyError": "Key",
    "TypeError": "Type",
    "RuntimeError": "Runtime",
    "AssertionError": "Assertion",
    "NotImplementedError": "NotImplemented",
}

EXC_TO_PYO3: dict[str, str] = {
    "Exception": "pyo3::exceptions::PyException",
    "ZeroDivisionError": "pyo3::exceptions::PyZeroDivisionError",
    "ValueError": "pyo3::exceptions::PyValueError",
    "OverflowError": "pyo3::exceptions::PyOverflowError",
    "IndexError": "pyo3::exceptions::PyIndexError",
    "KeyError": "pyo3::exceptions::PyKeyError",
    "TypeError": "pyo3::exceptions::PyTypeError",
    "RuntimeError": "pyo3::exceptions::PyRuntimeError",
    "AssertionError": "pyo3::exceptions::PyAssertionError",
    "NotImplementedError": "pyo3::exceptions::PyNotImplementedError",
    "LookupError": "pyo3::exceptions::PyLookupError",
    "ArithmeticError": "pyo3::exceptions::PyArithmeticError",
}


class _RustEmitter:
    def __init__(
        self,
        module: ModuleIR,
        *,
        use_runtime_crate: bool = False,
        source_locations: bool = False,
    ) -> None:
        self.module = module
        self._use_runtime_crate = use_runtime_crate
        self._source_locations = source_locations
        self._func_map: dict[str, FunctionIR] = {fn.name: fn for fn in module.functions}
        self._exc_map = {e.name: e for e in module.exceptions}
        self._class_map: dict[str, ClassIR] = {c.name: c for c in module.classes}
        self._union_types: dict[str, UnionType] = {}
        self._cur_param_modes: dict[str, ParamMode] = {}
        self._loop_break_flag: str | None = None
        self._try_label: str | None = None
        self._active_exc_var: str | None = None
        self._finally_stack: list[tuple[Stmt, ...]] = []
        self._helpers: list[str] = []
        self._helper_set: set[str] = set()
        self._tmp_counter = 0
        self._uses_index_error = False
        self._uses_key_error = False
        self._uses_type_error = False
        self._uses_runtime_error = False
        self._uses_assertion_error = False
        self._uses_not_implemented_error = False
        self._uses_error_message = False

    def _use_helper(self, name: str) -> str:
        if name in INDEX_ERROR_HELPERS:
            self._uses_index_error = True
        if name not in self._helper_set:
            self._helper_set.add(name)
            self._helpers.append(name)
        return name

    def _mark_exc_used(self, exc_name: str) -> None:
        if exc_name == "IndexError":
            self._uses_index_error = True
        elif exc_name == "KeyError":
            self._uses_key_error = True
        elif exc_name == "TypeError":
            self._uses_type_error = True
        elif exc_name == "RuntimeError":
            self._uses_runtime_error = True
        elif exc_name == "AssertionError":
            self._uses_assertion_error = True
        elif exc_name == "NotImplementedError":
            self._uses_not_implemented_error = True
        elif exc_name == "LookupError":
            self._uses_index_error = True
            self._uses_key_error = True

    def _prop(self, expr_code: str) -> str:
        """Propagate a Result: `?` outside try, or `break 'try_N Err(e)` inside try."""
        if self._try_label is None:
            return f"{expr_code}?"
        return (
            f"match {expr_code} {{ Ok(__v) => __v, Err(__e) => break '{self._try_label} Err(__e) }}"
        )

    def _raise_err_expr(self, err_code: str, *, pad: str, indent: int, checked: bool) -> list[str]:
        if self._try_label is not None:
            return [f"{pad}break '{self._try_label} Err({err_code});"]
        lines: list[str] = []
        if self._finally_stack:
            tmp = self._next_tmp("err")
            lines.append(f"{pad}let {tmp} = {err_code};")
            saved_f = self._finally_stack
            self._finally_stack = []
            try:
                for fb in reversed(saved_f):
                    for s in fb:
                        lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
            finally:
                self._finally_stack = saved_f
            lines.append(f"{pad}return Err({tmp});")
            return lines
        return [f"{pad}return Err({err_code});"]

    def _exc_ancestors(self, exc_name: str) -> set[str]:
        out = {exc_name}
        cur = exc_name
        while cur in self._exc_map:
            cur = self._exc_map[cur].base
            out.add(cur)
        if cur in ("IndexError", "KeyError"):
            out.add("LookupError")
        if cur in ("ZeroDivisionError", "OverflowError"):
            out.add("ArithmeticError")
        out.add("Exception")
        return out

    def _matching_patterns(self, exc_names: tuple[str, ...]) -> str:
        if not exc_names or "Exception" in exc_names:
            return "_"
        pats: list[str] = []
        target_set = set(exc_names)
        for ename in target_set:
            self._mark_exc_used(ename)
        for bname, variant in EXC_TO_VARIANT.items():
            if self._exc_ancestors(bname) & target_set:
                self._mark_exc_used(bname)
                pats.append(f"CoreError::{variant}(_)")
        for ce in self.module.exceptions:
            if self._exc_ancestors(ce.name) & target_set:
                pats.append(f"CoreError::Custom({ce.exc_id}_u32, _)")
        return " | ".join(pats) if pats else "_"

    def _next_tmp(self, prefix: str = "tmp") -> str:
        idx = self._tmp_counter
        self._tmp_counter += 1
        return f"__pyrs_{prefix}_{idx}"

    def _register_type(self, ty: PyrsType) -> None:
        if isinstance(ty, UnionType):
            if ty.enum_name not in self._union_types:
                self._union_types[ty.enum_name] = ty
            for v in ty.variants:
                self._register_type(v)
        elif isinstance(ty, (ListType, SetType)):
            self._register_type(ty.elem)
        elif isinstance(ty, OptionalType):
            self._register_type(ty.inner)
        elif isinstance(ty, DictType):
            self._register_type(ty.key)
            self._register_type(ty.value)
        elif isinstance(ty, TupleType):
            for e in ty.elems:
                self._register_type(e)

    def _collect_all_unions(self) -> None:
        for cls in self.module.classes:
            for fld in cls.fields:
                self._register_type(fld.ty)
            for m in cls.methods:
                for p in m.params:
                    self._register_type(p.ty)
                self._register_type(m.return_ty)
        for fn in self.module.functions:
            for p in fn.params:
                self._register_type(p.ty)
            self._register_type(fn.return_ty)

    def _emit_core_union(self, uty: UnionType) -> str:
        lines = [
            "    #[allow(non_camel_case_types, dead_code)]",
            "    #[derive(Debug, Clone, PartialEq)]",
            f"    pub enum {uty.enum_name} {{",
        ]
        for v in uty.variants:
            lines.append(f"        {uty.variant_name(v)}({v.rust_type()}),")
        lines.append("    }")
        return "\n".join(lines)

    def _emit_py_union(self, uty: UnionType) -> str:
        py_name = f"Py{uty.enum_name}"
        lines = [
            "    #[allow(non_camel_case_types)]",
            "    #[derive(FromPyObject, IntoPyObject, Clone)]",
            f"    enum {py_name} {{",
        ]
        for v in uty.variants:
            lines.append(f"        {uty.variant_name(v)}({self._py_rust_type(v)}),")
        lines.append("    }")
        lines.append(f"    impl From<{py_name}> for core_impl::{uty.enum_name} {{")
        lines.append(f"        fn from(val: {py_name}) -> Self {{")
        lines.append("            match val {")
        for v in uty.variants:
            vn = uty.variant_name(v)
            conv = self._py_to_core(v, "__v")
            lines.append(f"                {py_name}::{vn}(__v) => Self::{vn}({conv}),")
        lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        lines.append(f"    impl From<core_impl::{uty.enum_name}> for {py_name} {{")
        lines.append(f"        fn from(val: core_impl::{uty.enum_name}) -> Self {{")
        lines.append("            match val {")
        for v in uty.variants:
            vn = uty.variant_name(v)
            conv = self._core_to_py(v, "__v")
            lines.append(
                f"                core_impl::{uty.enum_name}::{vn}(__v) => Self::{vn}({conv}),"
            )
        lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        return "\n".join(lines)

    def _contains_class(self, ty: PyrsType) -> bool:
        if isinstance(ty, (ClassType, UnionType)):
            return True
        if isinstance(ty, (ListType, SetType)):
            return self._contains_class(ty.elem)
        if isinstance(ty, OptionalType):
            return self._contains_class(ty.inner)
        if isinstance(ty, DictType):
            return self._contains_class(ty.key) or self._contains_class(ty.value)
        if isinstance(ty, TupleType):
            return any(self._contains_class(e) for e in ty.elems)
        return False

    def _py_rust_type(self, ty: PyrsType) -> str:
        if isinstance(ty, ClassType):
            return f"Py{ty.name}"
        if isinstance(ty, UnionType):
            return f"Py{ty.enum_name}"
        if isinstance(ty, ListType):
            return f"Vec<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, SetType):
            return f"std::collections::HashSet<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, DictType):
            return (
                f"std::collections::HashMap<{self._py_rust_type(ty.key)}, "
                f"{self._py_rust_type(ty.value)}>"
            )
        if isinstance(ty, OptionalType):
            return f"Option<{self._py_rust_type(ty.inner)}>"
        if isinstance(ty, TupleType):
            if len(ty.elems) == 1:
                return f"({self._py_rust_type(ty.elems[0])},)"
            return "(" + ", ".join(self._py_rust_type(e) for e in ty.elems) + ")"
        return ty.rust_type()

    def _py_to_core(self, ty: PyrsType, expr: str) -> str:
        if not self._contains_class(ty):
            return expr
        if isinstance(ty, ClassType):
            return f"({expr}).inner"
        if isinstance(ty, UnionType):
            return f"({expr}).into()"
        if isinstance(ty, ListType):
            inner = self._py_to_core(ty.elem, "__v")
            return f"({expr}).into_iter().map(|__v| {inner}).collect::<Vec<_>>()"
        if isinstance(ty, OptionalType):
            inner = self._py_to_core(ty.inner, "__v")
            return f"({expr}).map(|__v| {inner})"
        if isinstance(ty, DictType):
            kc = self._py_to_core(ty.key, "__k")
            vc = self._py_to_core(ty.value, "__v")
            return (
                f"({expr}).into_iter().map(|(__k, __v)| ({kc}, {vc}))"
                ".collect::<std::collections::HashMap<_, _>>()"
            )
        if isinstance(ty, TupleType):
            parts = ", ".join(self._py_to_core(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            if len(ty.elems) == 1:
                parts += ","
            return f"{{ let __t = {expr}; ({parts}) }}"
        return expr

    def _core_to_py(self, ty: PyrsType, expr: str) -> str:
        if not self._contains_class(ty):
            return expr
        if isinstance(ty, ClassType):
            return f"Py{ty.name} {{ inner: {expr} }}"
        if isinstance(ty, UnionType):
            return f"Py{ty.enum_name}::from({expr})"
        if isinstance(ty, ListType):
            inner = self._core_to_py(ty.elem, "__v")
            return f"({expr}).into_iter().map(|__v| {inner}).collect::<Vec<_>>()"
        if isinstance(ty, OptionalType):
            inner = self._core_to_py(ty.inner, "__v")
            return f"({expr}).map(|__v| {inner})"
        if isinstance(ty, DictType):
            kc = self._core_to_py(ty.key, "__k")
            vc = self._core_to_py(ty.value, "__v")
            return (
                f"({expr}).into_iter().map(|(__k, __v)| ({kc}, {vc}))"
                ".collect::<std::collections::HashMap<_, _>>()"
            )
        if isinstance(ty, TupleType):
            parts = ", ".join(self._core_to_py(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            if len(ty.elems) == 1:
                parts += ","
            return f"{{ let __t = {expr}; ({parts}) }}"
        return expr

    def emit(self) -> str:
        self._collect_all_unions()
        class_blocks = [self._emit_core_class(cls) for cls in self.module.classes]
        func_blocks = [self._emit_core_function(fn) for fn in self.module.functions]

        core_error_variants = [
            "        ZeroDivision(String),",
            "        Value(String),",
            "        Overflow(String),",
        ]
        if self._uses_index_error:
            core_error_variants.append("        Index(String),")
        if self._uses_key_error:
            core_error_variants.append("        Key(String),")
        if self._uses_type_error:
            core_error_variants.append("        Type(String),")
        if self._uses_runtime_error:
            core_error_variants.append("        Runtime(String),")
        if self._uses_assertion_error:
            core_error_variants.append("        Assertion(String),")
        if self._uses_not_implemented_error:
            core_error_variants.append("        NotImplemented(String),")
        if self.module.exceptions:
            core_error_variants.append("        Custom(u32, String),")

        lines: list[str] = [
            "// Generated by py-rs. Do not edit manually.",
            "",
            "mod core_impl {",
            "    #![forbid(unsafe_code)]",
            "",
        ]
        if self._use_runtime_crate:
            lines.append("    #[allow(unused_imports)]")
            lines.append("    pub use pyrs_rt::*;")
        else:
            lines.extend(
                [
                    "    #[allow(dead_code)]",
                    "    #[derive(Debug, Clone, PartialEq, Eq)]",
                    "    pub enum CoreError {",
                    *core_error_variants,
                    "    }",
                ]
            )

        if self._uses_error_message and not self._use_runtime_crate:
            msg_arms = [
                "                CoreError::ZeroDivision(m) => m.clone(),",
                "                CoreError::Value(m) => m.clone(),",
                "                CoreError::Overflow(m) => m.clone(),",
            ]
            if self._uses_index_error:
                msg_arms.append("                CoreError::Index(m) => m.clone(),")
            if self._uses_key_error:
                msg_arms.append("                CoreError::Key(m) => m.clone(),")
            if self._uses_type_error:
                msg_arms.append("                CoreError::Type(m) => m.clone(),")
            if self._uses_runtime_error:
                msg_arms.append("                CoreError::Runtime(m) => m.clone(),")
            if self._uses_assertion_error:
                msg_arms.append("                CoreError::Assertion(m) => m.clone(),")
            if self._uses_not_implemented_error:
                msg_arms.append("                CoreError::NotImplemented(m) => m.clone(),")
            if self.module.exceptions:
                msg_arms.append("                CoreError::Custom(_, m) => m.clone(),")
            lines.extend(
                [
                    "",
                    "    impl CoreError {",
                    "        #[allow(dead_code)]",
                    "        pub fn message(&self) -> String {",
                    "            match self {",
                    *msg_arms,
                    "            }",
                    "        }",
                    "    }",
                ]
            )

        for c in self.module.constants:
            cname = _rust_ident(c.name)
            if c.ty == Type.STR:
                assert isinstance(c.value.value, str)
                esc = (
                    c.value.value.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                    .replace("\t", "\\t")
                )
                lines.append(f'    pub const {cname}: &str = "{esc}";')
            else:
                lit = self._emit_expr(c.value, checked=False)
                lines.append(f"    pub const {cname}: {c.ty.rust_type()} = {lit};")

        if not self._use_runtime_crate:
            for helper_name in self._helpers:
                lines.append("")
                lines.append(HELPER_DEFS[helper_name])

        for uty in self._union_types.values():
            lines.append("")
            lines.append(self._emit_core_union(uty))

        for block in class_blocks:
            lines.append("")
            lines.append(block)

        for block in func_blocks:
            lines.append("")
            lines.append(block)

        if self._use_runtime_crate:
            exc_imports = [
                "PyAssertionError",
                "PyIndexError",
                "PyKeyError",
                "PyNotImplementedError",
                "PyOverflowError",
                "PyRuntimeError",
                "PyTypeError",
                "PyValueError",
                "PyZeroDivisionError",
            ]
            map_err_arms = [
                "            CoreError::ZeroDivision(msg) => PyZeroDivisionError::new_err(msg),",
                "            CoreError::Value(msg) => PyValueError::new_err(msg),",
                "            CoreError::Overflow(msg) => PyOverflowError::new_err(msg),",
                "            CoreError::Index(msg) => PyIndexError::new_err(msg),",
                "            CoreError::Key(msg) => PyKeyError::new_err(msg),",
                "            CoreError::Type(msg) => PyTypeError::new_err(msg),",
                "            CoreError::Runtime(msg) => PyRuntimeError::new_err(msg),",
                "            CoreError::Assertion(msg) => PyAssertionError::new_err(msg),",
                "            CoreError::NotImplemented(msg) => "
                "PyNotImplementedError::new_err(msg),",
            ]
            for ce in self.module.exceptions:
                map_err_arms.append(
                    f"            CoreError::Custom({ce.exc_id}_u32, msg) => "
                    f"super::{_rust_ident(ce.name)}::new_err(msg),"
                )
            map_err_arms.append(
                "            CoreError::Custom(_, msg) => "
                "pyo3::exceptions::PyException::new_err(msg),"
            )
        else:
            exc_imports = ["PyOverflowError", "PyValueError", "PyZeroDivisionError"]
            if self._uses_index_error:
                exc_imports.append("PyIndexError")
            if self._uses_key_error:
                exc_imports.append("PyKeyError")
            if self._uses_type_error:
                exc_imports.append("PyTypeError")
            if self._uses_runtime_error:
                exc_imports.append("PyRuntimeError")
            if self._uses_assertion_error:
                exc_imports.append("PyAssertionError")
            if self._uses_not_implemented_error:
                exc_imports.append("PyNotImplementedError")
            exc_imports.sort()

            map_err_arms = [
                "            CoreError::ZeroDivision(msg) => PyZeroDivisionError::new_err(msg),",
                "            CoreError::Value(msg) => PyValueError::new_err(msg),",
                "            CoreError::Overflow(msg) => PyOverflowError::new_err(msg),",
            ]
            if self._uses_index_error:
                map_err_arms.append(
                    "            CoreError::Index(msg) => PyIndexError::new_err(msg),"
                )
            if self._uses_key_error:
                map_err_arms.append("            CoreError::Key(msg) => PyKeyError::new_err(msg),")
            if self._uses_type_error:
                map_err_arms.append(
                    "            CoreError::Type(msg) => PyTypeError::new_err(msg),"
                )
            if self._uses_runtime_error:
                map_err_arms.append(
                    "            CoreError::Runtime(msg) => PyRuntimeError::new_err(msg),"
                )
            if self._uses_assertion_error:
                map_err_arms.append(
                    "            CoreError::Assertion(msg) => PyAssertionError::new_err(msg),"
                )
            if self._uses_not_implemented_error:
                map_err_arms.append(
                    "            CoreError::NotImplemented(msg) => "
                    "PyNotImplementedError::new_err(msg),"
                )
            for ce in self.module.exceptions:
                map_err_arms.append(
                    f"            CoreError::Custom({ce.exc_id}_u32, msg) => "
                    f"super::{_rust_ident(ce.name)}::new_err(msg),"
                )
            if self.module.exceptions:
                map_err_arms.append(
                    "            CoreError::Custom(_, msg) => "
                    "pyo3::exceptions::PyException::new_err(msg),"
                )

        lines.append("}")
        if self.module.exceptions:
            lines.append("")
            for ce in self.module.exceptions:
                base_rust = EXC_TO_PYO3.get(ce.base, _rust_ident(ce.base))
                lines.append(
                    f"pyo3::create_exception!({_rust_ident(self.module.name)}, "
                    f"{_rust_ident(ce.name)}, {base_rust});"
                )

        lines.extend(
            [
                "",
                "#[pyo3::pymodule]",
                f"mod {_rust_ident(self.module.name)} {{",
                "    use super::core_impl::{self, CoreError};",
                f"    use pyo3::exceptions::{{{', '.join(exc_imports)}}};",
                "    use pyo3::prelude::*;",
            ]
        )
        if self.module.uses_numpy:
            lines.append("    use numpy::IntoPyArray;")
        for ce in self.module.exceptions:
            lines.append("    #[pymodule_export]")
            lines.append(f"    use super::{_rust_ident(ce.name)};")
        lines.extend(
            [
                "",
                "    fn map_err(err: CoreError) -> PyErr {",
                "        match err {",
                *map_err_arms,
                "        }",
                "    }",
            ]
        )

        for cls in self.module.classes:
            lines.append("")
            lines.append(self._emit_py_class(cls))

        for uty in self._union_types.values():
            lines.append("")
            lines.append(self._emit_py_union(uty))

        for fn in self.module.functions:
            if fn.is_private:
                continue
            lines.append("")
            lines.append(self._emit_py_wrapper(fn))

        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def _emit_py_wrapper(self, fn: FunctionIR) -> str:
        has_array = any(isinstance(p.ty, ArrayType) for p in fn.params) or isinstance(
            fn.return_ty, ArrayType
        )
        lt = "<'py>" if has_array else ""
        py_lt = "'py" if has_array else "'_"
        py_params = [f"py: Python<{py_lt}>"]
        pre_lines: list[str] = []
        call_arg_list: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            if isinstance(p.ty, ArrayType):
                if p.mode == ParamMode.BORROW_MUT:
                    py_params.append(f"mut {ident}: {p.ty.py_param_type(mutable=True)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array_mut();")
                    call_arg_list.append(c_var)
                elif p.mode == ParamMode.BORROW:
                    py_params.append(f"{ident}: {p.ty.py_param_type(mutable=False)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array();")
                    call_arg_list.append(c_var)
                else:
                    py_params.append(f"{ident}: {p.ty.py_param_type(mutable=False)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array().to_owned();")
                    call_arg_list.append(c_var)
            else:
                py_params.append(f"{ident}: {self._py_rust_type(p.ty)}")
                if self._contains_class(p.ty):
                    conv = self._py_to_core(p.ty, ident)
                    c_var = f"__c_{p.name}"
                    pre_lines.append(f"        let {c_var} = {conv};")
                    call_arg_list.append(f"&{c_var}" if p.mode == ParamMode.BORROW else c_var)
                else:
                    call_arg_list.append(f"&{ident}" if p.mode == ParamMode.BORROW else ident)

        params_sig = ", ".join(py_params)
        call_args = ", ".join(call_arg_list)
        ret_rust = (
            fn.return_ty.py_return_type()
            if isinstance(fn.return_ty, ArrayType)
            else self._py_rust_type(fn.return_ty)
        )
        fname = _rust_ident(fn.name)
        call_expr = f"py.detach(|| core_impl::{fname}({call_args})).map_err(map_err)"
        if isinstance(fn.return_ty, ArrayType):
            body = "\n".join(
                [
                    *pre_lines,
                    f"        let __res = {call_expr}?;",
                    "        Ok(__res.into_pyarray(py))",
                ]
            )
        elif self._contains_class(fn.return_ty):
            wrapped = self._core_to_py(fn.return_ty, "__res")
            body = "\n".join(
                [
                    *pre_lines,
                    f"        let __res = {call_expr}?;",
                    f"        Ok({wrapped})",
                ]
            )
        else:
            body = "\n".join([*pre_lines, f"        {call_expr}"])
        return (
            "    #[pyfunction]\n"
            f"    fn {fname}{lt}({params_sig}) -> PyResult<{ret_rust}> {{\n"
            f"{body}\n"
            "    }"
        )

    def _emit_core_class(self, cls: ClassIR) -> str:
        derives = ["Debug", "Clone", "PartialEq"]
        if cls.order:
            derives.append("PartialOrd")
        cname = _rust_ident(cls.name)
        lines: list[str] = [
            f"    #[derive({', '.join(derives)})]",
            f"    pub struct {cname} {{",
        ]
        for fld in cls.fields:
            fname = _rust_ident(fld.name)
            if fld.is_boxed:
                assert isinstance(fld.ty, OptionalType)
                rty = f"Option<Box<{fld.ty.inner.rust_type()}>>"
            else:
                rty = fld.ty.rust_type()
            lines.append(f"        pub {fname}: {rty},")
        lines.append("    }")

        if cls.methods:
            lines.append("")
            lines.append(f"    impl {cname} {{")
            for m in cls.methods:
                lines.append(self._emit_core_method(cls, m))
            lines.append("    }")
        return "\n".join(lines)

    def _emit_core_method(self, cls: ClassIR, m: MethodIR) -> str:
        self._cur_param_modes = {p.name: p.mode for p in m.params}
        param_parts: list[str] = []
        if m.kind in ("instance", "property"):
            self._cur_param_modes["self"] = ParamMode.BORROW_MUT if m.self_mut else ParamMode.BORROW
            param_parts.append("&mut self" if m.self_mut else "&self")
        for p in m.params:
            ident = _rust_ident(p.name)
            rty = p.ty.rust_type()
            mut_kw = "mut " if p.is_mut else ""
            param_parts.append(f"{mut_kw}{ident}: {rty}")
        params_sig = ", ".join(param_parts)
        ret_rust = m.return_ty.rust_type()
        mname = _rust_ident(m.name)
        body_lines: list[str] = []
        for idx, stmt in enumerate(m.body):
            is_tail = idx == len(m.body) - 1 and isinstance(stmt, ReturnStmt)
            if is_tail:
                assert isinstance(stmt, ReturnStmt)
                body_lines.extend(
                    self._emit_tail_return(stmt, indent=12, checked=m.checked_overflow)
                )
            else:
                body_lines.extend(self._emit_stmt(stmt, indent=12, checked=m.checked_overflow))
        if m.return_ty == Type.VOID and (not m.body or not isinstance(m.body[-1], ReturnStmt)):
            body_lines.append("            Ok(())")
        header = f"        pub fn {mname}({params_sig}) -> Result<{ret_rust}, CoreError> {{"
        if not body_lines:
            return f"{header}\n            Ok(())\n        }}"
        return f"{header}\n" + "\n".join(body_lines) + "\n        }"

    def _emit_py_repr_field(self, var_expr: str, ty: PyrsType) -> str:
        if ty == Type.STR:
            return f"format!(\"'{{}}'\", {var_expr})"
        if ty == Type.BOOL:
            return f'(if {var_expr} {{ "True".to_string() }} else {{ "False".to_string() }})'
        if ty == Type.FLOAT:
            return (
                f'{{ let __s = format!("{{}}", {var_expr}); '
                "if __s.contains('.') || __s.contains('e') { __s } else { format!(\"{__s}.0\") } }"
            )
        if isinstance(ty, ClassType):
            return f"Py{ty.name} {{ inner: ({var_expr}).clone() }}.__repr__()"
        if isinstance(ty, OptionalType):
            inner_r = self._emit_py_repr_field("__v", ty.inner)
            return f'match &{var_expr} {{ Some(__v) => {inner_r}, None => "None".to_string() }}'
        return f'format!("{{:?}}", {var_expr})'

    def _emit_py_class(self, cls: ClassIR) -> str:
        py_name = f"Py{cls.name}"
        cname = _rust_ident(cls.name)
        pyclass_attrs = [f'name = "{cls.name}"', "eq"]
        if cls.order:
            pyclass_attrs.append("ord")
        pyclass_attrs.append("from_py_object")
        py_derives = ["Clone", "PartialEq"]
        if cls.order:
            py_derives.append("PartialOrd")
        lines: list[str] = [
            f"    #[pyclass({', '.join(pyclass_attrs)})]",
            f"    #[derive({', '.join(py_derives)})]",
            f"    struct {py_name} {{",
            f"        inner: core_impl::{cname},",
            "    }",
            "",
            "    #[pymethods]",
            f"    impl {py_name} {{",
        ]

        # #[new] constructor with signature for default values
        sig_parts: list[str] = []
        new_params: list[str] = []
        field_inits: list[str] = []
        has_defaults = any(
            f.default is not None or f.default_factory is not None for f in cls.fields
        )
        for fld in cls.fields:
            fname = _rust_ident(fld.name)
            py_ty = self._py_rust_type(fld.ty)
            if fld.default is not None or fld.default_factory is not None:
                sig_parts.append(f"{fname}=None")
                # If field is already OptionalType, still accept Option<PyInner> = None
                if isinstance(fld.ty, OptionalType):
                    new_params.append(f"{fname}: {py_ty}")
                    val_core = self._py_to_core(fld.ty, fname)
                    if fld.default is not None and not isinstance(fld.default, NoneExpr):
                        def_code = self._emit_expr(fld.default, checked=False)
                        val_core = f"({val_core}).or_else(|| {def_code})"
                else:
                    new_params.append(f"{fname}: Option<{py_ty}>")
                    if fld.default_factory == "list":
                        def_code = "Vec::new()"
                    elif fld.default_factory == "dict":
                        def_code = "std::collections::HashMap::new()"
                    elif fld.default_factory == "set":
                        def_code = "std::collections::HashSet::new()"
                    else:
                        assert fld.default is not None
                        def_code = self._emit_expr(fld.default, checked=False)
                    conv = self._py_to_core(fld.ty, "__v")
                    val_core = f"{fname}.map(|__v| {conv}).unwrap_or_else(|| {def_code})"
            else:
                sig_parts.append(fname)
                new_params.append(f"{fname}: {py_ty}")
                val_core = self._py_to_core(fld.ty, fname)

            if fld.is_boxed:
                field_inits.append(f"{fname}: ({val_core}).map(Box::new)")
            elif val_core == fname:
                field_inits.append(fname)
            else:
                field_inits.append(f"{fname}: {val_core}")

        lines.append("        #[new]")
        if has_defaults:
            lines.append(f"        #[pyo3(signature = ({', '.join(sig_parts)}))]")
        lines.append(f"        fn new({', '.join(new_params)}) -> Self {{")
        lines.append(
            f"            Self {{ inner: core_impl::{cname} {{ {', '.join(field_inits)} }} }}"
        )
        lines.append("        }")

        # Getters and setters
        for fld in cls.fields:
            fname = _rust_ident(fld.name)
            py_ty = self._py_rust_type(fld.ty)
            if fld.is_boxed:
                core_val = f"self.inner.{fname}.as_deref().cloned()"
            elif fld.ty.is_copy:
                core_val = f"self.inner.{fname}"
            else:
                core_val = f"self.inner.{fname}.clone()"
            ret_expr = self._core_to_py(fld.ty, core_val)
            lines.append("        #[getter]")
            lines.append(f"        fn {fname}(&self) -> {py_ty} {{")
            lines.append(f"            {ret_expr}")
            lines.append("        }")
            if not cls.frozen:
                conv_in = self._py_to_core(fld.ty, "value")
                assign_val = f"({conv_in}).map(Box::new)" if fld.is_boxed else conv_in
                lines.append(f"        #[setter({fld.name})]")
                lines.append(f"        fn set_{fld.name}(&mut self, value: {py_ty}) {{")
                lines.append(f"            self.inner.{fname} = {assign_val};")
                lines.append("        }")

        # Auto __repr__ unless user defined __repr__
        user_methods = {m.name for m in cls.methods}
        if "__repr__" not in user_methods:
            repr_parts: list[str] = []
            for fld in cls.fields:
                fname = _rust_ident(fld.name)
                if fld.is_boxed:
                    acc = f"self.inner.{fname}.as_deref().cloned()"
                else:
                    acc = f"self.inner.{fname}"
                r_expr = self._emit_py_repr_field(acc, fld.ty)
                repr_parts.append(f'format!("{fld.name}={{}}", {r_expr})')
            joined = ", ".join(repr_parts)
            lines.append("        fn __repr__(&self) -> String {")
            if repr_parts:
                lines.append(f'            format!("{cls.name}({{}})", [{joined}].join(", "))')
            else:
                lines.append(f'            "{cls.name}()".to_string()')
            lines.append("        }")

        # User-defined methods
        for m in cls.methods:
            mname = _rust_ident(m.name)
            ret_rust = self._py_rust_type(m.return_ty)
            if m.name == "__len__":
                lines.append("        fn __len__(&self) -> PyResult<usize> {")
                lines.append(
                    "            self.inner.__len__().map(|v| v as usize).map_err(map_err)"
                )
                lines.append("        }")
                continue
            if m.kind == "property":
                lines.append("        #[getter]")
                lines.append(f"        fn {mname}(&self) -> PyResult<{ret_rust}> {{")
                call = f"self.inner.{mname}().map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")
            elif m.kind == "staticmethod":
                lines.append("        #[staticmethod]")
                p_sig = ", ".join(
                    f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in m.params
                )
                c_args = ", ".join(self._py_to_core(p.ty, _rust_ident(p.name)) for p in m.params)
                lines.append(f"        fn {mname}({p_sig}) -> PyResult<{ret_rust}> {{")
                call = f"core_impl::{cname}::{mname}({c_args}).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")
            else:
                self_sig = "&mut self" if m.self_mut else "&self"
                p_list = [self_sig] + [
                    f"{_rust_ident(p.name)}: {self._py_rust_type(p.ty)}" for p in m.params
                ]
                c_args = ", ".join(self._py_to_core(p.ty, _rust_ident(p.name)) for p in m.params)
                lines.append(f"        fn {mname}({', '.join(p_list)}) -> PyResult<{ret_rust}> {{")
                call = f"self.inner.{mname}({c_args}).map_err(map_err)"
                if self._contains_class(m.return_ty):
                    wrapped = self._core_to_py(m.return_ty, "__res")
                    lines.append(f"            let __res = {call}?;")
                    lines.append(f"            Ok({wrapped})")
                else:
                    lines.append(f"            {call}")
                lines.append("        }")

        lines.append("    }")
        return "\n".join(lines)

    def _emit_core_function(self, fn: FunctionIR) -> str:
        self._cur_param_modes = {p.name: p.mode for p in fn.params}
        param_parts: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            if isinstance(p.ty, ArrayType):
                if p.mode == ParamMode.BORROW:
                    param_parts.append(f"{ident}: {p.ty.rust_view_type(mutable=False)}")
                elif p.mode == ParamMode.BORROW_MUT:
                    param_parts.append(f"mut {ident}: {p.ty.rust_view_type(mutable=True)}")
                else:
                    mut_kw = "mut " if p.is_mut else ""
                    param_parts.append(f"{mut_kw}{ident}: {p.ty.rust_type()}")
            else:
                rty = p.ty.rust_type()
                if p.mode == ParamMode.BORROW:
                    param_parts.append(f"{ident}: &{rty}")
                elif p.mode == ParamMode.BORROW_MUT:
                    param_parts.append(f"{ident}: &mut {rty}")
                else:
                    mut_kw = "mut " if p.is_mut else ""
                    param_parts.append(f"{mut_kw}{ident}: {rty}")
        params_sig = ", ".join(param_parts)
        ret_rust = fn.return_ty.rust_type()
        fname = _rust_ident(fn.name)
        body_lines: list[str] = []
        for idx, stmt in enumerate(fn.body):
            is_tail = idx == len(fn.body) - 1 and isinstance(stmt, ReturnStmt)
            if is_tail:
                assert isinstance(stmt, ReturnStmt)
                body_lines.extend(
                    self._emit_tail_return(stmt, indent=8, checked=fn.checked_overflow)
                )
            else:
                body_lines.extend(self._emit_stmt(stmt, indent=8, checked=fn.checked_overflow))

        if fn.return_ty == Type.VOID and (not fn.body or not isinstance(fn.body[-1], ReturnStmt)):
            body_lines.append("        Ok(())")

        header = f"    pub fn {fname}({params_sig}) -> Result<{ret_rust}, CoreError> {{"
        if not body_lines:
            return f"{header}\n        Ok(())\n    }}"
        return f"{header}\n" + "\n".join(body_lines) + "\n    }"

    def _emit_tail_return(self, stmt: ReturnStmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent
        if stmt.value is None:
            return [f"{pad}Ok(())"]
        val_code = self._emit_expr(stmt.value, checked=checked)
        if not isinstance(stmt.value, TupleLitExpr):
            val_code = _strip_outer_parens(val_code)
        return [f"{pad}Ok({val_code})"]

    def _emit_ref_expr(self, expr: Expr, *, checked: bool) -> str:
        """Emit a borrowed reference (`&expr`) without unnecessary cloning for VarExpr."""
        if isinstance(expr, VarExpr):
            mode = self._cur_param_modes.get(expr.name)
            ident = _rust_ident(expr.name)
            if mode in (ParamMode.BORROW, ParamMode.BORROW_MUT):
                return ident
            return f"&{ident}"
        return f"&({self._emit_expr(expr, checked=checked)})"

    def _emit_mut_ref_var(self, name: str) -> str:
        ident = _rust_ident(name)
        if self._cur_param_modes.get(name) == ParamMode.BORROW_MUT:
            return ident
        return f"&mut {ident}"

    def _emit_stmt(self, stmt: Stmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent

        if isinstance(stmt, DeclLocalStmt):
            mut_kw = "mut " if stmt.is_mut else ""
            return [f"{pad}let {mut_kw}{_rust_ident(stmt.name)}: {stmt.ty.rust_type()};"]

        if isinstance(stmt, AssignStmt):
            val_code = self._emit_expr(stmt.value, checked=checked)
            if not isinstance(stmt.value, TupleLitExpr):
                val_code = _strip_outer_parens(val_code)
            ident = _rust_ident(stmt.target)
            if stmt.is_declaration:
                mut_kw = "mut " if stmt.is_mut else ""
                return [f"{pad}let {mut_kw}{ident}: {stmt.target_ty.rust_type()} = {val_code};"]
            return [f"{pad}{ident} = {val_code};"]

        if isinstance(stmt, FieldAssignStmt):
            ident = _rust_ident(stmt.target)
            fname = _rust_ident(stmt.field_name)
            if (
                not stmt.is_boxed
                and isinstance(stmt.value, BinOpExpr)
                and stmt.value.op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT)
                and isinstance(stmt.value.left, FieldAccessExpr)
                and isinstance(stmt.value.left.receiver, VarExpr)
                and stmt.value.left.receiver.name == stmt.target
                and stmt.value.left.field_name == stmt.field_name
                and (not checked or stmt.field_ty == Type.FLOAT)
            ):
                rhs = _strip_outer_parens(self._emit_expr(stmt.value.right, checked=checked))
                return [f"{pad}{ident}.{fname} {stmt.value.op.value}= {rhs};"]
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            if stmt.is_boxed:
                return [f"{pad}{ident}.{fname} = ({val_code}).map(Box::new);"]
            return [f"{pad}{ident}.{fname} = {val_code};"]

        if isinstance(stmt, IndexFieldAssignStmt):
            mut_ref = self._emit_mut_ref_var(stmt.target)
            idx_code = _strip_outer_parens(self._emit_expr(stmt.index, checked=checked))
            fname = _rust_ident(stmt.field_name)
            helper = self._use_helper("py_list_get_mut")
            if (
                not stmt.is_boxed
                and isinstance(stmt.value, BinOpExpr)
                and stmt.value.op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT)
                and isinstance(stmt.value.left, FieldAccessExpr)
                and isinstance(stmt.value.left.receiver, IndexExpr)
                and isinstance(stmt.value.left.receiver.value, VarExpr)
                and stmt.value.left.receiver.value.name == stmt.target
                and stmt.value.left.field_name == stmt.field_name
                and (not checked or stmt.field_ty == Type.FLOAT)
            ):
                rhs = _strip_outer_parens(self._emit_expr(stmt.value.right, checked=checked))
                tmp_v = self._next_tmp("rhs")
                elem_ref = self._prop(f"{helper}({mut_ref}, {idx_code})")
                return [
                    f"{pad}let {tmp_v} = {rhs};",
                    f"{pad}({elem_ref}).{fname} {stmt.value.op.value}= {tmp_v};",
                ]
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            tmp_val = self._next_tmp("val")
            elem_ref = self._prop(f"{helper}({mut_ref}, {idx_code})")
            if stmt.is_boxed:
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    f"{pad}({elem_ref}).{fname} = ({tmp_val}).map(Box::new);",
                ]
            return [
                f"{pad}let {tmp_val} = {val_code};",
                f"{pad}({elem_ref}).{fname} = {tmp_val};",
            ]

        if isinstance(stmt, IndexAssignStmt):
            ident = _rust_ident(stmt.target)
            idx_code = _strip_outer_parens(self._emit_expr(stmt.index, checked=checked))
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            tmp_val = self._next_tmp("val")
            if isinstance(stmt.container_ty, ListType):
                helper = self._use_helper("py_list_set")
                mut_ref = self._emit_mut_ref_var(stmt.target)
                call = self._prop(f"{helper}({mut_ref}, {idx_code}, {tmp_val})")
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    f"{pad}{call};",
                ]
            if isinstance(stmt.container_ty, DictType):
                # Fast-path counter/accumulator pattern: `d[k] = d.get(k, init) + delta`
                # Avoids double lookup and avoids cloning `k` on every hit.
                if (
                    isinstance(stmt.value, BinOpExpr)
                    and stmt.value.op in (BinOpKind.ADD, BinOpKind.SUB)
                    and stmt.container_ty.value in (Type.INT, Type.FLOAT)
                    and isinstance(stmt.value.left, MethodCallExpr)
                    and stmt.value.left.method == "get"
                    and isinstance(stmt.value.left.receiver, VarExpr)
                    and stmt.value.left.receiver.name == stmt.target
                    and stmt.value.left.args[0] == stmt.index
                ):
                    k_ref = self._emit_ref_expr(stmt.index, checked=checked)
                    k_owned = _strip_outer_parens(self._emit_expr(stmt.index, checked=checked))
                    init_c = _strip_outer_parens(
                        self._emit_expr(stmt.value.left.args[1], checked=checked)
                    )
                    delta_c = _strip_outer_parens(
                        self._emit_expr(stmt.value.right, checked=checked)
                    )
                    slot = self._next_tmp("entry")
                    if checked and stmt.container_ty.value == Type.INT:
                        h = self._use_helper(
                            "py_checked_add" if stmt.value.op == BinOpKind.ADD else "py_checked_sub"
                        )
                        upd = f"*{slot} = {self._prop(f'{h}(*{slot}, {delta_c})')};"
                        ins_val = self._prop(f"{h}({init_c}, {delta_c})")
                    else:
                        op_s = stmt.value.op.value
                        upd = f"*{slot} {op_s}= {delta_c};"
                        ins_val = f"{init_c} {op_s} {delta_c}"
                    return [
                        f"{pad}if let Some({slot}) = {ident}.get_mut({k_ref}) {{",
                        f"{pad}    {upd}",
                        f"{pad}}} else {{",
                        f"{pad}    {ident}.insert({k_owned}, {ins_val});",
                        f"{pad}}}",
                    ]
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    f"{pad}{ident}.insert({idx_code}, {tmp_val});",
                ]
            if isinstance(stmt.container_ty, ArrayType):
                cast_val = tmp_val
                if stmt.container_ty.dtype == "f32":
                    cast_val = f"({tmp_val} as f32)"
                elif stmt.container_ty.dtype == "i32":
                    cast_val = f"({tmp_val} as i32)"
                if stmt.container_ty.ndim == 1:
                    helper = self._use_helper("py_arr1_set")
                    call = self._prop(f"{helper}({ident}.view_mut(), {idx_code}, {cast_val})")
                    return [f"{pad}let {tmp_val} = {val_code};", f"{pad}{call};"]
                assert isinstance(stmt.index, TupleLitExpr) and len(stmt.index.elements) == 2
                i0 = _strip_outer_parens(self._emit_expr(stmt.index.elements[0], checked=checked))
                i1 = _strip_outer_parens(self._emit_expr(stmt.index.elements[1], checked=checked))
                helper = self._use_helper("py_arr2_set")
                call = self._prop(f"{helper}({ident}.view_mut(), {i0}, {i1}, {cast_val})")
                return [f"{pad}let {tmp_val} = {val_code};", f"{pad}{call};"]
            raise AssertionError(f"Unsupported index assignment container: {stmt.container_ty!r}")

        if isinstance(stmt, TupleUnpackStmt):
            tmp = self._next_tmp("unpack")
            val_code = self._emit_expr(stmt.value, checked=checked)
            lines = [f"{pad}let {tmp} = {val_code};"]
            for idx, (target, ty, is_decl, is_mut) in enumerate(
                zip(
                    stmt.targets,
                    stmt.target_tys,
                    stmt.is_declarations,
                    stmt.is_muts,
                    strict=True,
                )
            ):
                ident = _rust_ident(target)
                field_access = f"{tmp}.{idx}"
                if is_decl:
                    mut_kw = "mut " if is_mut else ""
                    lines.append(f"{pad}let {mut_kw}{ident}: {ty.rust_type()} = {field_access};")
                else:
                    lines.append(f"{pad}{ident} = {field_access};")
            return lines

        if isinstance(stmt, AugAssignStmt):
            ident = _rust_ident(stmt.target)
            rhs = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            if stmt.target_ty == Type.STR and stmt.op == BinOpKind.ADD:
                return [f"{pad}{ident}.push_str(&({rhs}));"]
            if (
                not checked
                and stmt.target_ty == Type.INT
                and stmt.op
                in (
                    BinOpKind.ADD,
                    BinOpKind.SUB,
                    BinOpKind.MULT,
                    BinOpKind.BIT_AND,
                    BinOpKind.BIT_OR,
                    BinOpKind.BIT_XOR,
                )
            ):
                return [f"{pad}{ident} {stmt.op.value}= {rhs};"]
            if stmt.target_ty == Type.FLOAT and stmt.op in (
                BinOpKind.ADD,
                BinOpKind.SUB,
                BinOpKind.MULT,
            ):
                rhs_f = f"({rhs} as f64)" if stmt.value.ty == Type.INT else rhs
                return [f"{pad}{ident} {stmt.op.value}= {rhs_f};"]
            synthetic = BinOpExpr(
                op=stmt.op,
                left=VarExpr(stmt.target, stmt.target_ty),
                right=stmt.value,
                ty=stmt.target_ty,
            )
            val_code = self._emit_expr(synthetic, checked=checked)
            return [f"{pad}{ident} = {val_code};"]

        if isinstance(stmt, IfStmt):
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            lines = [f"{pad}if {cond} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            if stmt.orelse:
                if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], IfStmt):
                    elif_lines = self._emit_stmt(stmt.orelse[0], indent=indent, checked=checked)
                    elif_lines[0] = f"{pad}}} else {elif_lines[0].lstrip()}"
                    lines.extend(elif_lines)
                    return lines
                lines.append(f"{pad}}} else {{")
                for s in stmt.orelse:
                    lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, WhileStmt):
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            return self._emit_loop_with_orelse(
                f"{pad}while {cond} {{", stmt.body, stmt.orelse, indent=indent, checked=checked
            )

        if isinstance(stmt, ForRangeStmt):
            target = _rust_ident(stmt.target)
            mut_kw = "mut " if stmt.is_mut else ""
            start_code = self._emit_expr(stmt.start, checked=checked)
            stop_code = self._emit_expr(stmt.stop, checked=checked)
            if stmt.step is None:
                iter_code = f"{start_code}..{stop_code}"
            elif (
                isinstance(stmt.step, ConstExpr)
                and isinstance(stmt.step.value, int)
                and stmt.step.value > 0
            ):
                iter_code = f"({start_code}..{stop_code}).step_by({stmt.step.value}usize)"
            else:
                self._use_helper("PyRange")
                step_code = self._emit_expr(stmt.step, checked=checked)
                iter_code = self._prop(f"PyRange::new({start_code}, {stop_code}, {step_code})")

            return self._emit_loop_with_orelse(
                f"{pad}for {mut_kw}{target} in {iter_code} {{",
                stmt.body,
                stmt.orelse,
                indent=indent,
                checked=checked,
            )

        if isinstance(stmt, ForEachStmt):
            target = _rust_ident(stmt.target)
            mut_kw = "mut " if stmt.is_mut else ""
            iter_ref = self._emit_ref_expr(stmt.iterable, checked=checked)
            borrow_var = (
                not stmt.is_mut
                and not stmt.target_ty.is_copy
                and not stmt.target_ty.is_move_type
                and isinstance(stmt.iterable.ty, (ListType, SetType, DictType))
            )
            if isinstance(stmt.iterable.ty, ListType):
                rev = ".rev()" if stmt.reversed_iter else ""
                if borrow_var:
                    iter_code = f"({iter_ref}).iter(){rev}"
                elif stmt.target_ty.is_copy:
                    iter_code = f"({iter_ref}).iter(){rev}.copied()"
                else:
                    iter_code = f"({iter_ref}).iter(){rev}.cloned()"
            elif isinstance(stmt.iterable.ty, ArrayType):
                cast_map = ""
                if stmt.iterable.ty.dtype == "f32":
                    cast_map = ".map(|__x| __x as f64)"
                elif stmt.iterable.ty.dtype == "i32":
                    cast_map = ".map(|__x| __x as i64)"
                iter_code = f"({iter_ref}).iter().copied(){cast_map}"
            elif isinstance(stmt.iterable.ty, SetType):
                iter_code = (
                    f"({iter_ref}).iter()" if borrow_var else f"({iter_ref}).iter().cloned()"
                )
            elif isinstance(stmt.iterable.ty, DictType):
                iter_code = (
                    f"({iter_ref}).keys()" if borrow_var else f"({iter_ref}).keys().cloned()"
                )
            else:
                raise AssertionError(f"Unsupported ForEachStmt iterable: {stmt.iterable.ty!r}")
            prev_mode = self._cur_param_modes.get(stmt.target)
            if borrow_var:
                self._cur_param_modes[stmt.target] = ParamMode.BORROW
            try:
                return self._emit_loop_with_orelse(
                    f"{pad}for {mut_kw}{target} in {iter_code} {{",
                    stmt.body,
                    stmt.orelse,
                    indent=indent,
                    checked=checked,
                )
            finally:
                if borrow_var:
                    if prev_mode is None:
                        self._cur_param_modes.pop(stmt.target, None)
                    else:
                        self._cur_param_modes[stmt.target] = prev_mode

        if isinstance(stmt, ForEnumerateStmt):
            i_ident = _rust_ident(stmt.idx_target)
            v_ident = _rust_ident(stmt.val_target)
            i_mut = "mut " if stmt.idx_is_mut else ""
            v_mut = "mut " if stmt.val_is_mut else ""
            iter_ref = self._emit_ref_expr(stmt.iterable, checked=checked)
            raw_i = self._next_tmp("enum_i")
            start_off = (
                f" + ({self._emit_expr(stmt.start, checked=checked)})"
                if stmt.start is not None
                else ""
            )
            hdr = (
                f"{pad}for ({raw_i}, {v_mut}{v_ident}) in "
                f"({iter_ref}).iter().cloned().enumerate() {{"
            )
            prefix = [
                f"{' ' * (indent + 4)}let {i_mut}{i_ident}: i64 = ({raw_i} as i64){start_off};"
            ]
            return self._emit_loop_with_orelse(
                hdr, stmt.body, stmt.orelse, indent=indent, checked=checked, body_prefix=prefix
            )

        if isinstance(stmt, ForZipStmt):
            iter_refs = [self._emit_ref_expr(it, checked=checked) for it in stmt.iterables]
            chain = f"({iter_refs[0]}).iter().cloned()"
            for ir in iter_refs[1:]:
                chain = f"{chain}.zip(({ir}).iter().cloned())"
            # Rust's .zip() nests left-associatively: ((a, b), c)
            pat = f"{'mut ' if stmt.is_muts[0] else ''}{_rust_ident(stmt.targets[0])}"
            for t, m in zip(stmt.targets[1:], stmt.is_muts[1:], strict=True):
                pat = f"({pat}, {'mut ' if m else ''}{_rust_ident(t)})"
            return self._emit_loop_with_orelse(
                f"{pad}for {pat} in {chain} {{",
                stmt.body,
                stmt.orelse,
                indent=indent,
                checked=checked,
            )

        if isinstance(stmt, ForDictItemsStmt):
            k_ident = _rust_ident(stmt.key_target)
            v_ident = _rust_ident(stmt.val_target)
            k_mut = "mut " if stmt.key_is_mut else ""
            v_mut = "mut " if stmt.val_is_mut else ""
            dict_ref = self._emit_ref_expr(stmt.dict_expr, checked=checked)
            k_borrow = (
                not stmt.key_is_mut and not stmt.key_ty.is_copy and not stmt.key_ty.is_move_type
            )
            v_borrow = (
                not stmt.val_is_mut and not stmt.val_ty.is_copy and not stmt.val_ty.is_move_type
            )
            if k_borrow and stmt.val_ty.is_copy and not stmt.val_is_mut:
                iter_code = f"({dict_ref}).iter()"
                pat = f"({k_ident}, &{v_ident})"
            elif k_borrow and v_borrow:
                iter_code = f"({dict_ref}).iter()"
                pat = f"({k_ident}, {v_ident})"
            else:
                k_borrow = False
                v_borrow = False
                iter_code = f"({dict_ref}).iter().map(|(k, v)| (k.clone(), v.clone()))"
                pat = f"({k_mut}{k_ident}, {v_mut}{v_ident})"
            prev_k = self._cur_param_modes.get(stmt.key_target)
            prev_v = self._cur_param_modes.get(stmt.val_target)
            if k_borrow:
                self._cur_param_modes[stmt.key_target] = ParamMode.BORROW
            if v_borrow:
                self._cur_param_modes[stmt.val_target] = ParamMode.BORROW
            try:
                return self._emit_loop_with_orelse(
                    f"{pad}for {pat} in {iter_code} {{",
                    stmt.body,
                    stmt.orelse,
                    indent=indent,
                    checked=checked,
                )
            finally:
                if k_borrow:
                    if prev_k is None:
                        self._cur_param_modes.pop(stmt.key_target, None)
                    else:
                        self._cur_param_modes[stmt.key_target] = prev_k
                if v_borrow:
                    if prev_v is None:
                        self._cur_param_modes.pop(stmt.val_target, None)
                    else:
                        self._cur_param_modes[stmt.val_target] = prev_v

        if isinstance(stmt, AssertStmt):
            self._uses_assertion_error = True
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            msg_code = (
                self._emit_expr(stmt.msg, checked=checked)
                if stmt.msg is not None
                else "String::new()"
            )
            if self._source_locations and stmt.lineno is not None and self.module.source_filename:
                loc = f"{self.module.source_filename}:{stmt.lineno}"
                msg_code = (
                    f'format!("{{}} [{loc}]", {msg_code})' if stmt.msg else f'"{loc}".to_string()'
                )
            err_lines = self._raise_err_expr(
                f"CoreError::Assertion({msg_code})",
                pad=pad + "    ",
                indent=indent + 4,
                checked=checked,
            )
            return [
                f"{pad}if !({cond}) {{",
                *err_lines,
                f"{pad}}}",
            ]

        if isinstance(stmt, RaiseStmt):
            if stmt.exc_name is None:
                assert self._active_exc_var is not None
                return self._raise_err_expr(
                    f"{self._active_exc_var}.clone()", pad=pad, indent=indent, checked=checked
                )
            msg_code = (
                self._emit_expr(stmt.message, checked=checked)
                if stmt.message is not None
                else "String::new()"
            )
            if self._source_locations and stmt.lineno is not None and self.module.source_filename:
                loc = f"{self.module.source_filename}:{stmt.lineno}"
                msg_code = (
                    f'format!("{{}} [{loc}]", {msg_code})'
                    if stmt.message is not None
                    else f'"{loc}".to_string()'
                )
            if stmt.exc_name in self._exc_map:
                ce = self._exc_map[stmt.exc_name]
                err_code = f"CoreError::Custom({ce.exc_id}_u32, {msg_code})"
            else:
                self._mark_exc_used(stmt.exc_name)
                variant = EXC_TO_VARIANT[stmt.exc_name]
                err_code = f"CoreError::{variant}({msg_code})"
            return self._raise_err_expr(err_code, pad=pad, indent=indent, checked=checked)

        if isinstance(stmt, TryStmt):
            return self._emit_try(stmt, indent=indent, checked=checked)

        if isinstance(stmt, ReturnStmt):
            if self._finally_stack:
                lines: list[str] = []
                if stmt.value is None:
                    saved_f = self._finally_stack
                    self._finally_stack = []
                    try:
                        for fb in reversed(saved_f):
                            for s in fb:
                                lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
                    finally:
                        self._finally_stack = saved_f
                    lines.append(f"{pad}return Ok(());")
                    return lines
                ret_tmp = self._next_tmp("ret")
                val_code = self._emit_expr(stmt.value, checked=checked)
                if not isinstance(stmt.value, TupleLitExpr):
                    val_code = _strip_outer_parens(val_code)
                lines.append(f"{pad}let {ret_tmp} = {val_code};")
                saved_f = self._finally_stack
                self._finally_stack = []
                try:
                    for fb in reversed(saved_f):
                        for s in fb:
                            lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
                finally:
                    self._finally_stack = saved_f
                lines.append(f"{pad}return Ok({ret_tmp});")
                return lines
            if stmt.value is None:
                return [f"{pad}return Ok(());"]
            val_code = self._emit_expr(stmt.value, checked=checked)
            if not isinstance(stmt.value, TupleLitExpr):
                val_code = _strip_outer_parens(val_code)
            return [f"{pad}return Ok({val_code});"]

        if isinstance(stmt, BreakStmt):
            if self._loop_break_flag is not None:
                return [f"{pad}{self._loop_break_flag} = true;", f"{pad}break;"]
            return [f"{pad}break;"]

        if isinstance(stmt, ContinueStmt):
            return [f"{pad}continue;"]

        if isinstance(stmt, PassStmt):
            return []

        if isinstance(stmt, ExprStmt):
            if isinstance(stmt.value, MethodCallExpr) and stmt.value.ty == Type.VOID:
                return [f"{pad}{self._emit_method_call(stmt.value, checked=checked)};"]
            expr_code = self._emit_expr(stmt.value, checked=checked)
            return [f"{pad}let _ = {expr_code};"]

        raise AssertionError(f"Unhandled statement node: {stmt!r}")

    def _stmts_always_exit(self, stmts: tuple[Stmt, ...]) -> bool:
        for s in stmts:
            if isinstance(s, (ReturnStmt, BreakStmt, ContinueStmt, RaiseStmt)):
                return True
            if isinstance(s, IfStmt):
                if (
                    s.orelse
                    and self._stmts_always_exit(s.body)
                    and self._stmts_always_exit(s.orelse)
                ):
                    return True
            if isinstance(s, TryStmt):
                if (
                    self._stmts_always_exit(s.body)
                    and s.handlers
                    and all(self._stmts_always_exit(h.body) for h in s.handlers)
                ):
                    return True
        return False

    def _emit_try(self, stmt: TryStmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent
        label = self._next_tmp("try")
        res_var = self._next_tmp("try_res")
        body_exits = self._stmts_always_exit(stmt.body)
        orelse_exits = bool(stmt.orelse) and self._stmts_always_exit(stmt.orelse)
        normal_exits = body_exits or orelse_exits
        lines: list[str] = [f"{pad}let {res_var}: Result<(), CoreError> = '{label}: {{"]

        prev_label = self._try_label
        self._try_label = label
        if stmt.finalbody:
            self._finally_stack.append(stmt.finalbody)
        try:
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
        finally:
            self._try_label = prev_label
        # Emit `else:` inside the block using the OUTER error sink so `try` locals are in scope
        # and errors in `else:` bypass this try's `except` handlers.
        if stmt.orelse and not body_exits:
            for s in stmt.orelse:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
        if not normal_exits:
            lines.append(f"{pad}    Ok(())")
        lines.append(f"{pad}}};")

        lines.append(f"{pad}match {res_var} {{")
        lines.append(f"{pad}    Ok(()) => {{}}")

        has_catch_all = False
        for h in stmt.handlers:
            pat = self._matching_patterns(h.exc_names)
            if pat == "_":
                has_catch_all = True
            err_bind = self._next_tmp("exc")
            if pat == "_":
                arm_pat = f"Err({err_bind})"
            elif " | " in pat:
                arm_pat = f"Err({err_bind} @ ({pat}))"
            else:
                arm_pat = f"Err({err_bind} @ {pat})"
            lines.append(f"{pad}    {arm_pat} => {{")
            if h.bind_name is not None:
                self._uses_error_message = True
                lines.append(
                    f"{pad}        let {_rust_ident(h.bind_name)}: String = {err_bind}.message();"
                )
            else:
                lines.append(f"{pad}        let _ = &{err_bind};")
            prev_exc = self._active_exc_var
            self._active_exc_var = err_bind
            try:
                for s in h.body:
                    lines.extend(self._emit_stmt(s, indent=indent + 8, checked=checked))
            finally:
                self._active_exc_var = prev_exc
            lines.append(f"{pad}    }}")

        if not has_catch_all:
            uncaught = self._next_tmp("uncaught")
            lines.append(f"{pad}    Err({uncaught}) => {{")
            if stmt.finalbody:
                # Pop our own finally before running it on re-raise path so we don't duplicate
                self._finally_stack.pop()
                for s in stmt.finalbody:
                    lines.extend(self._emit_stmt(s, indent=indent + 8, checked=checked))
                re_lines = self._raise_err_expr(
                    uncaught, pad=pad + "        ", indent=indent + 8, checked=checked
                )
                lines.extend(re_lines)
                self._finally_stack.append(stmt.finalbody)
            else:
                re_lines = self._raise_err_expr(
                    uncaught, pad=pad + "        ", indent=indent + 8, checked=checked
                )
                lines.extend(re_lines)
            lines.append(f"{pad}    }}")

        lines.append(f"{pad}}};")

        if stmt.finalbody:
            self._finally_stack.pop()
            for s in stmt.finalbody:
                lines.extend(self._emit_stmt(s, indent=indent, checked=checked))

        normal_exits = body_exits or (bool(stmt.orelse) and self._stmts_always_exit(stmt.orelse))
        if normal_exits and (
            not stmt.handlers or all(self._stmts_always_exit(h.body) for h in stmt.handlers)
        ):
            lines.append(f"{pad}unreachable!();")

        return lines

    def _emit_loop_with_orelse(
        self,
        header: str,
        body: tuple[Stmt, ...],
        orelse: tuple[Stmt, ...],
        *,
        indent: int,
        checked: bool,
        body_prefix: list[str] | None = None,
    ) -> list[str]:
        pad = " " * indent
        lines: list[str] = []
        flag: str | None = None
        if orelse:
            flag = self._next_tmp("broke")
            lines.append(f"{pad}let mut {flag}: bool = false;")
        lines.append(header)
        if body_prefix:
            lines.extend(body_prefix)
        prev_flag = self._loop_break_flag
        self._loop_break_flag = flag
        try:
            for s in body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
        finally:
            self._loop_break_flag = prev_flag
        lines.append(f"{pad}}}")
        if orelse and flag is not None:
            lines.append(f"{pad}if !{flag} {{")
            for s in orelse:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
        return lines

    def _as_float(self, expr: Expr, *, checked: bool) -> str:
        code = self._emit_expr(expr, checked=checked)
        if expr.ty == Type.INT:
            return f"({code} as f64)"
        return code

    def _emit_expr(self, expr: Expr, *, checked: bool) -> str:
        if isinstance(expr, ConstExpr):
            if expr.ty == Type.INT:
                assert isinstance(expr.value, int)
                if expr.value == -(2**63):
                    return "i64::MIN"
                return f"{expr.value}_i64"
            if expr.ty == Type.FLOAT:
                assert isinstance(expr.value, (int, float))
                return _rust_float_literal(float(expr.value))
            if expr.ty == Type.BOOL:
                return "true" if expr.value else "false"
            if expr.ty == Type.STR:
                assert isinstance(expr.value, str)
                return _rust_string_literal(expr.value)
            return "()"

        if isinstance(expr, ConstRefExpr):
            cname = _rust_ident(expr.name)
            if expr.ty == Type.STR:
                return f"{cname}.to_string()"
            return cname

        if isinstance(expr, SomeExpr):
            return f"Some({self._emit_expr(expr.value, checked=checked)})"

        if isinstance(expr, NoneExpr):
            return "None"

        if isinstance(expr, UnionWrapExpr):
            self._register_type(expr.ty)
            val_code = self._emit_expr(expr.value, checked=checked)
            return f"{expr.ty.enum_name}::{expr.variant_name}({val_code})"

        if isinstance(expr, UnionUnwrapExpr):
            assert isinstance(expr.value.ty, UnionType)
            self._register_type(expr.value.ty)
            ref_v = self._emit_ref_expr(expr.value, checked=checked)
            ret = "*__v" if expr.ty.is_copy else "__v.clone()"
            return (
                f"match &*({ref_v}) {{ "
                f"{expr.value.ty.enum_name}::{expr.variant_name}(__v) => {ret}, "
                "_ => unreachable!() }"
            )

        if isinstance(expr, IsInstanceExpr):
            if isinstance(expr.value.ty, UnionType):
                self._register_type(expr.value.ty)
                ref_v = self._emit_ref_expr(expr.value, checked=checked)
                pats = [
                    f"{expr.value.ty.enum_name}::{expr.value.ty.variant_name(t)}(_)"
                    for t in expr.target_tys
                    if t in expr.value.ty.variants
                ]
                if not pats:
                    return "false"
                return f"matches!({ref_v}, {' | '.join(pats)})"
            return "true" if expr.value.ty in expr.target_tys else "false"

        if isinstance(expr, UnwrapOptExpr):
            ref_v = self._emit_ref_expr(expr.value, checked=checked)
            if expr.ty.is_copy:
                return f"(*({ref_v}).as_ref().unwrap())"
            return f"({ref_v}).as_ref().unwrap().clone()"

        if isinstance(expr, SetLitExpr):
            if not expr.elements:
                return "std::collections::HashSet::new()"
            tmp = self._next_tmp("set")
            inserts = "; ".join(
                f"{tmp}.insert({self._emit_expr(e, checked=checked)})" for e in expr.elements
            )
            return f"{{ let mut {tmp} = std::collections::HashSet::new(); {inserts}; {tmp} }}"

        if isinstance(expr, FStringExpr):
            fmt_pieces: list[str] = []
            arg_pieces: list[str] = []
            for part in expr.parts:
                if isinstance(part, str):
                    esc = (
                        part.replace("\\", "\\\\")
                        .replace('"', '\\"')
                        .replace("\n", "\\n")
                        .replace("\r", "\\r")
                        .replace("\t", "\\t")
                        .replace("{", "{{")
                        .replace("}", "}}")
                    )
                    fmt_pieces.append(esc)
                elif isinstance(part, FStringPart):
                    fmt_pieces.append(f"{{{part.rust_fmt}}}")
                    val_code = self._emit_expr(part.expr, checked=checked)
                    if part.is_repr and part.expr.ty == Type.STR:
                        helper = self._use_helper("py_str_repr")
                        arg_pieces.append(f"{helper}(&({val_code}))")
                    elif part.expr.ty == Type.BOOL and not part.rust_fmt:
                        arg_pieces.append(f'(if {val_code} {{ "True" }} else {{ "False" }})')
                    elif part.expr.ty == Type.FLOAT and not part.rust_fmt:
                        helper = self._use_helper("py_float_str")
                        arg_pieces.append(f"{helper}({val_code})")
                    else:
                        arg_pieces.append(val_code)
            fmt_str = "".join(fmt_pieces)
            if not arg_pieces:
                return f'"{fmt_str}".to_string()'
            return f'format!("{fmt_str}", {", ".join(arg_pieces)})'

        if isinstance(expr, ListCompExpr):
            return self._emit_seq_comp(expr, checked=checked)

        if isinstance(expr, SetCompExpr):
            return self._emit_seq_comp(expr, checked=checked)

        if isinstance(expr, DictCompExpr):
            return self._emit_dict_comp(expr, checked=checked)

        if isinstance(expr, SortedCallExpr):
            return self._emit_sorted_call(expr, checked=checked)

        if isinstance(expr, GenReduceExpr):
            return self._emit_gen_reduce(expr, checked=checked)

        if isinstance(expr, ConstructExpr):
            cls_ir = self._class_map[expr.class_name]
            cname = _rust_ident(expr.class_name)
            parts: list[str] = []
            for fld, arg_e in zip(cls_ir.fields, expr.args, strict=True):
                acode = _strip_outer_parens(self._emit_expr(arg_e, checked=checked))
                if fld.is_boxed:
                    parts.append(f"{_rust_ident(fld.name)}: ({acode}).map(Box::new)")
                else:
                    parts.append(f"{_rust_ident(fld.name)}: {acode}")
            return f"{cname} {{ {', '.join(parts)} }}"

        if isinstance(expr, FieldAccessExpr):
            fname = _rust_ident(expr.field_name)
            if isinstance(expr.receiver, VarExpr):
                recv = _rust_ident(expr.receiver.name)
            else:
                recv = f"({self._emit_expr(expr.receiver, checked=checked)})"
            if expr.is_property:
                return self._prop(f"{recv}.{fname}()")
            if expr.is_boxed:
                return f"{recv}.{fname}.as_deref().cloned()"
            suffix = "" if expr.ty.is_copy else ".clone()"
            return f"{recv}.{fname}{suffix}"

        if isinstance(expr, ArrayAllocExpr):
            dt = expr.ty.dtype
            if expr.kind == "from_list":
                list_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                if dt in ("f32", "i32") or (
                    dt == "f64"
                    and isinstance(expr.args[0].ty, ListType)
                    and expr.args[0].ty.elem == Type.INT
                ):
                    return (
                        f"ndarray::Array1::<{dt}>::from_iter("
                        f"({list_ref}).iter().map(|&__x| __x as {dt}))"
                    )
                return f"ndarray::Array1::<{dt}>::from_vec((*({list_ref})).clone())"
            if expr.ty.ndim == 1:
                n = self._emit_expr(expr.args[0], checked=checked)
                shape_code = f"(({n}) as usize,)"
            else:
                r = self._emit_expr(expr.args[0], checked=checked)
                c = self._emit_expr(expr.args[1], checked=checked)
                shape_code = f"(({r}) as usize, ({c}) as usize)"
            if dt == "bool":
                fill = "true" if expr.kind == "ones" else "false"
                return f"ndarray::Array{expr.ty.ndim}::<bool>::from_elem({shape_code}, {fill})"
            ctor = "ones" if expr.kind == "ones" else "zeros"
            return f"ndarray::Array{expr.ty.ndim}::<{dt}>::{ctor}({shape_code})"

        if isinstance(expr, ArrayAttrExpr):
            arr_ref = self._emit_ref_expr(expr.array, checked=checked)
            assert isinstance(expr.array.ty, ArrayType)
            if expr.attr == "size":
                return f"(({arr_ref}).len() as i64)"
            if expr.array.ty.ndim == 1:
                return f"((({arr_ref}).shape()[0] as i64),)"
            return f"((({arr_ref}).shape()[0] as i64), (({arr_ref}).shape()[1] as i64))"

        if isinstance(expr, StaticMethodCallExpr):
            cname = _rust_ident(expr.class_name)
            mname = _rust_ident(expr.method)
            args_c = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            return self._prop(f"{cname}::{mname}({args_c})")

        if isinstance(expr, VarExpr):
            ident = _rust_ident(expr.name)
            if expr.ty.is_copy or expr.ty.is_move_type:
                return ident
            if self._cur_param_modes.get(expr.name) == ParamMode.BORROW:
                return f"(*{ident}).clone()"
            return f"{ident}.clone()"

        if isinstance(expr, ListLitExpr):
            if not expr.elements:
                return "Vec::new()"
            elems = ", ".join(self._emit_expr(e, checked=checked) for e in expr.elements)
            return f"vec![{elems}]"

        if isinstance(expr, TupleLitExpr):
            elems = [
                (
                    self._emit_expr(e, checked=checked)
                    if isinstance(e, TupleLitExpr)
                    else _strip_outer_parens(self._emit_expr(e, checked=checked))
                )
                for e in expr.elements
            ]
            if len(elems) == 1:
                return f"({elems[0]},)"
            return "(" + ", ".join(elems) + ")"

        if isinstance(expr, DictLitExpr):
            if not expr.keys:
                return "std::collections::HashMap::new()"
            tmp = self._next_tmp("dict")
            insert_parts = [
                f"{tmp}.insert({self._emit_expr(k, checked=checked)}, "
                f"{self._emit_expr(v, checked=checked)})"
                for k, v in zip(expr.keys, expr.values, strict=True)
            ]
            inserts = "; ".join(insert_parts)
            return f"{{ let mut {tmp} = std::collections::HashMap::new(); {inserts}; {tmp} }}"

        if isinstance(expr, IndexExpr):
            if isinstance(expr.value.ty, ListType):
                helper = self._use_helper("py_list_get")
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                idx = self._emit_expr(expr.index, checked=checked)
                return self._prop(f"{helper}({ref_val}, {idx})")
            if isinstance(expr.value.ty, DictType):
                self._uses_key_error = True
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                k = self._emit_ref_expr(expr.index, checked=checked)
                return self._prop(
                    f"({ref_val}).get({k}).cloned()"
                    '.ok_or_else(|| CoreError::Key("key not found".to_string()))'
                )
            if isinstance(expr.value.ty, TupleType):
                assert isinstance(expr.index, ConstExpr) and isinstance(expr.index.value, int)
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                suffix = "" if expr.ty.is_copy else ".clone()"
                return f"({ref_val}).{expr.index.value}{suffix}"
            if expr.value.ty == Type.STR:
                helper = self._use_helper("py_str_get")
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                idx = self._emit_expr(expr.index, checked=checked)
                return self._prop(f"{helper}({ref_val}, {idx})")
            if isinstance(expr.value.ty, ArrayType):
                ref_val = self._emit_ref_expr(expr.value, checked=checked)
                if expr.value.ty.ndim == 1:
                    helper = self._use_helper("py_arr1_get")
                    idx = self._emit_expr(expr.index, checked=checked)
                    raw = self._prop(f"{helper}(({ref_val}).view(), {idx})")
                else:
                    assert isinstance(expr.index, TupleLitExpr) and len(expr.index.elements) == 2
                    helper = self._use_helper("py_arr2_get")
                    i0 = self._emit_expr(expr.index.elements[0], checked=checked)
                    i1 = self._emit_expr(expr.index.elements[1], checked=checked)
                    raw = self._prop(f"{helper}(({ref_val}).view(), {i0}, {i1})")
                if expr.value.ty.dtype == "f32":
                    return f"(({raw}) as f64)"
                if expr.value.ty.dtype == "i32":
                    return f"(({raw}) as i64)"
                return raw

        if isinstance(expr, SliceExpr):
            start_code = (
                f"Some({self._emit_expr(expr.start, checked=checked)})"
                if expr.start is not None
                else "None"
            )
            stop_code = (
                f"Some({self._emit_expr(expr.stop, checked=checked)})"
                if expr.stop is not None
                else "None"
            )
            ref_val = self._emit_ref_expr(expr.value, checked=checked)
            if isinstance(expr.value.ty, ListType):
                helper = self._use_helper("py_list_slice")
                return f"{helper}({ref_val}, {start_code}, {stop_code})"
            if expr.value.ty == Type.STR:
                helper = self._use_helper("py_str_slice")
                return f"{helper}({ref_val}, {start_code}, {stop_code})"

        if isinstance(expr, MethodCallExpr):
            return self._emit_method_call(expr, checked=checked)

        if isinstance(expr, MathConstExpr):
            return {
                "pi": "std::f64::consts::PI",
                "e": "std::f64::consts::E",
                "inf": "f64::INFINITY",
            }[expr.name]

        if isinstance(expr, MathCallExpr):
            return self._emit_math_call(expr, checked=checked)

        if isinstance(expr, UnaryOpExpr):
            inner = self._emit_expr(expr.operand, checked=checked)
            if expr.op == UnaryOpKind.NEG:
                if checked and expr.ty == Type.INT:
                    return self._prop(f"{self._use_helper('py_checked_neg')}({inner})")
                return f"(-{inner})"
            if expr.op == UnaryOpKind.POS:
                return inner
            if expr.op == UnaryOpKind.NOT:
                return f"(!({inner}))"
            if expr.op == UnaryOpKind.INVERT:
                return f"(!({inner}))"

        if isinstance(expr, BinOpExpr):
            return self._emit_binop(expr, checked=checked)

        if isinstance(expr, BoolOpExpr):
            joiner = " && " if expr.op == BoolOpKind.AND else " || "
            parts = [f"({self._emit_expr(v, checked=checked)})" for v in expr.values]
            return f"({joiner.join(parts)})"

        if isinstance(expr, CompareExpr):
            return self._emit_compare(expr, checked=checked)

        if isinstance(expr, IfExpExpr):
            test = self._emit_expr(expr.test, checked=checked)
            body = (
                self._as_float(expr.body, checked=checked)
                if expr.ty == Type.FLOAT
                else self._emit_expr(expr.body, checked=checked)
            )
            orelse = (
                self._as_float(expr.orelse, checked=checked)
                if expr.ty == Type.FLOAT
                else self._emit_expr(expr.orelse, checked=checked)
            )
            return f"(if {test} {{ {body} }} else {{ {orelse} }})"

        if isinstance(expr, CallExpr):
            return self._emit_call(expr, checked=checked)

        raise AssertionError(f"Unhandled expression node: {expr!r}")

    def _emit_math_call(self, expr: MathCallExpr, *, checked: bool) -> str:
        name = expr.name
        if name == "pow":
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._as_float(expr.args[1], checked=checked)
            return f"({a0}).powf({a1})"
        a0 = _strip_outer_parens(self._as_float(expr.args[0], checked=checked))
        if name == "sqrt":
            return self._prop(f"{self._use_helper('py_math_sqrt')}({a0})")
        if name == "log":
            return self._prop(f"{self._use_helper('py_math_log')}({a0})")
        if name == "log10":
            return self._prop(f"{self._use_helper('py_math_log10')}({a0})")
        if name == "floor":
            return self._prop(f"{self._use_helper('py_math_floor')}({a0})")
        if name == "ceil":
            return self._prop(f"{self._use_helper('py_math_ceil')}({a0})")
        if name == "fabs":
            return f"({a0}).abs()"
        if name == "isnan":
            return f"({a0}).is_nan()"
        if name == "isinf":
            return f"({a0}).is_infinite()"
        # sin, cos, tan, exp
        return f"({a0}).{name}()"

    def _emit_method_call(self, expr: MethodCallExpr, *, checked: bool) -> str:
        method = expr.method
        if isinstance(expr.receiver.ty, ListType):
            if method == "copy":
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_xs})).clone()"
            if method == "index":
                helper = self._use_helper("py_list_index")
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_xs}, {val_ref})")
            if method == "count":
                ref_xs = self._emit_ref_expr(expr.receiver, checked=checked)
                val_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"(({ref_xs}).iter().filter(|x| *x == {val_ref}).count() as i64)"
            if isinstance(expr.receiver, IndexExpr) and isinstance(expr.receiver.value, VarExpr):
                helper_mut = self._use_helper("py_list_get_mut")
                mut_ref = self._emit_mut_ref_var(expr.receiver.value.name)
                idx_c = _strip_outer_parens(self._emit_expr(expr.receiver.index, checked=checked))
                elem_mut = self._prop(f"{helper_mut}({mut_ref}, {idx_c})")
                if method == "append":
                    arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                    return f"({elem_mut}).push({arg})"
                if method == "pop":
                    if not expr.args:
                        helper = self._use_helper("py_list_pop")
                        return self._prop(f"{helper}({elem_mut})")
                    helper = self._use_helper("py_list_pop_at")
                    idx = self._emit_expr(expr.args[0], checked=checked)
                    return self._prop(f"{helper}({elem_mut}, {idx})")
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "append":
                arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                return f"{ident}.push({arg})"
            if method == "pop":
                mut_ref = self._emit_mut_ref_var(expr.receiver.name)
                if not expr.args:
                    helper = self._use_helper("py_list_pop")
                    return self._prop(f"{helper}({mut_ref})")
                helper = self._use_helper("py_list_pop_at")
                idx = self._emit_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({mut_ref}, {idx})")
            if method == "extend":
                other_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{ident}.extend(({other_ref}).iter().cloned())"
            if method == "insert":
                helper = self._use_helper("py_list_insert")
                mut_ref = self._emit_mut_ref_var(expr.receiver.name)
                idx = self._emit_expr(expr.args[0], checked=checked)
                val = self._emit_expr(expr.args[1], checked=checked)
                return f"{helper}({mut_ref}, {idx}, {val})"
            if method == "sort":
                elem_ty = expr.receiver.ty.elem
                cmp_fn = "|a, b| a.total_cmp(b)" if elem_ty == Type.FLOAT else "|a, b| a.cmp(b)"
                if expr.args:
                    rev = self._emit_expr(expr.args[0], checked=checked)
                    return f"{{ {ident}.sort_by({cmp_fn}); if {rev} {{ {ident}.reverse(); }} }}"
                return f"{ident}.sort_by({cmp_fn})"
            if method == "reverse":
                return f"{ident}.reverse()"
            if method == "clear":
                return f"{ident}.clear()"

        if isinstance(expr.receiver.ty, SetType):
            if method == "copy":
                ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_s})).clone()"
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "add":
                arg = _strip_outer_parens(self._emit_expr(expr.args[0], checked=checked))
                return f"let _ = {ident}.insert({arg})"
            if method == "discard":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"let _ = {ident}.remove({arg_ref})"
            if method == "remove":
                self._uses_key_error = True
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                raise_code = (
                    f'break \'{self._try_label} Err(CoreError::Key("key not in set".to_string()))'
                    if self._try_label is not None
                    else 'return Err(CoreError::Key("key not in set".to_string()))'
                )
                return f"if !{ident}.remove({arg_ref}) {{ {raise_code}; }}"
            if method == "clear":
                return f"{ident}.clear()"

        if expr.receiver.ty == Type.STR:
            ref_s = self._emit_ref_expr(expr.receiver, checked=checked)
            if method == "strip":
                return f"({ref_s}).trim().to_string()"
            if method == "lstrip":
                return f"({ref_s}).trim_start().to_string()"
            if method == "rstrip":
                return f"({ref_s}).trim_end().to_string()"
            if method == "lower":
                return f"({ref_s}).to_lowercase()"
            if method == "upper":
                return f"({ref_s}).to_uppercase()"
            if method == "isdigit":
                return f"(!({ref_s}).is_empty() && ({ref_s}).chars().all(|c| c.is_ascii_digit()))"
            if method == "isalpha":
                return f"(!({ref_s}).is_empty() && ({ref_s}).chars().all(|c| c.is_alphabetic()))"
            if method == "isspace":
                return f"(!({ref_s}).is_empty() && ({ref_s}).chars().all(|c| c.is_whitespace()))"
            if method == "splitlines":
                helper = self._use_helper("py_str_splitlines")
                return f"{helper}({ref_s})"
            if method == "startswith":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).starts_with(({arg_ref}).as_str())"
            if method == "endswith":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_s}).ends_with(({arg_ref}).as_str())"
            if method == "find":
                helper = self._use_helper("py_str_find")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {arg_ref})"
            if method == "count":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"(({ref_s}).matches(({arg_ref}).as_str()).count() as i64)"
            if method == "replace":
                a0_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                a1_ref = self._emit_ref_expr(expr.args[1], checked=checked)
                return f"({ref_s}).replace(({a0_ref}).as_str(), ({a1_ref}).as_str())"
            if method == "zfill":
                helper = self._use_helper("py_str_zfill")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "ljust":
                helper = self._use_helper("py_str_ljust")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "rjust":
                helper = self._use_helper("py_str_rjust")
                w = self._emit_expr(expr.args[0], checked=checked)
                return f"{helper}({ref_s}, {w})"
            if method == "partition":
                helper = self._use_helper("py_str_partition")
                sep_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {sep_ref})")
            if method == "split_whitespace":
                return (
                    f"({ref_s}).split_whitespace().map(|s| s.to_string()).collect::<Vec<String>>()"
                )
            if method == "split":
                helper = self._use_helper("py_str_split")
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return self._prop(f"{helper}({ref_s}, {arg_ref})")
            if method == "join":
                arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({arg_ref}).join(({ref_s}).as_str())"

        if isinstance(expr.receiver.ty, DictType):
            if method == "copy":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_d})).clone()"
            if method == "get_opt":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"({ref_d}).get({k_ref}).cloned()"
            if method == "get":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                default_code = self._emit_expr(expr.args[1], checked=checked)
                return f"({ref_d}).get({k_ref}).cloned().unwrap_or_else(|| {default_code})"
            if method == "keys":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).keys().cloned().collect::<Vec<_>>()"
            if method == "values":
                ref_d = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"({ref_d}).values().cloned().collect::<Vec<_>>()"
            assert isinstance(expr.receiver, VarExpr)
            ident = _rust_ident(expr.receiver.name)
            if method == "setdefault":
                k_code = self._emit_expr(expr.args[0], checked=checked)
                d_code = self._emit_expr(expr.args[1], checked=checked)
                return f"{ident}.entry({k_code}).or_insert_with(|| {d_code}).clone()"
            if method == "pop":
                k_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                if len(expr.args) == 2:
                    d_code = self._emit_expr(expr.args[1], checked=checked)
                    return f"{ident}.remove({k_ref}).unwrap_or_else(|| {d_code})"
                self._uses_key_error = True
                return self._prop(
                    f"{ident}.remove({k_ref})"
                    '.ok_or_else(|| CoreError::Key("key not found".to_string()))'
                )
            if method == "update":
                other_ref = self._emit_ref_expr(expr.args[0], checked=checked)
                return f"{ident}.extend(({other_ref}).iter().map(|(k, v)| (k.clone(), v.clone())))"
            if method == "clear":
                return f"{ident}.clear()"

        if isinstance(expr.receiver.ty, ClassType):
            if method == "copy":
                ref_c = self._emit_ref_expr(expr.receiver, checked=checked)
                return f"(*({ref_c})).clone()"
            mname = _rust_ident(method)
            args_c = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            if isinstance(expr.receiver, VarExpr):
                recv_code = _rust_ident(expr.receiver.name)
            else:
                recv_code = f"({self._emit_expr(expr.receiver, checked=checked)})"
            return self._prop(f"{recv_code}.{mname}({args_c})")

        raise AssertionError(f"Unhandled method call: {expr!r}")

    def _emit_binop(self, expr: BinOpExpr, *, checked: bool) -> str:
        op = expr.op
        if isinstance(expr.ty, SetType):
            l_ref = self._emit_ref_expr(expr.left, checked=checked)
            r_ref = self._emit_ref_expr(expr.right, checked=checked)
            if op == BinOpKind.BIT_OR:
                return (
                    f"({l_ref}).union({r_ref}).cloned().collect::<std::collections::HashSet<_>>()"
                )
            if op == BinOpKind.BIT_AND:
                return (
                    f"({l_ref}).intersection({r_ref}).cloned()"
                    ".collect::<std::collections::HashSet<_>>()"
                )
            if op == BinOpKind.SUB:
                return (
                    f"({l_ref}).difference({r_ref}).cloned()"
                    ".collect::<std::collections::HashSet<_>>()"
                )
        if expr.ty == Type.STR and op == BinOpKind.ADD:
            l_code = self._emit_expr(expr.left, checked=checked)
            r_code = self._emit_expr(expr.right, checked=checked)
            return f'format!("{{}}{{}}", {l_code}, {r_code})'

        if expr.ty == Type.FLOAT:
            l_code = self._as_float(expr.left, checked=checked)
            r_code = self._as_float(expr.right, checked=checked)
            if op == BinOpKind.DIV:
                return self._prop(
                    f"{self._use_helper('py_div_f64')}"
                    f"({_strip_outer_parens(l_code)}, {_strip_outer_parens(r_code)})"
                )
            if op == BinOpKind.FLOOR_DIV:
                return self._prop(f"{self._use_helper('py_floor_div_f64')}({l_code}, {r_code})")
            if op == BinOpKind.MOD:
                return self._prop(f"{self._use_helper('py_mod_f64')}({l_code}, {r_code})")
            if op == BinOpKind.POW:
                return f"({l_code}).powf({r_code})"
            return f"({l_code} {op.value} {r_code})"

        l_code = self._emit_expr(expr.left, checked=checked)
        r_code = self._emit_expr(expr.right, checked=checked)
        if op == BinOpKind.FLOOR_DIV:
            return self._prop(f"{self._use_helper('py_floor_div_i64')}({l_code}, {r_code})")
        if op == BinOpKind.MOD:
            return self._prop(f"{self._use_helper('py_mod_i64')}({l_code}, {r_code})")
        if op == BinOpKind.POW:
            return self._prop(f"{self._use_helper('py_pow_i64')}({l_code}, {r_code})")
        if op == BinOpKind.LSHIFT:
            return self._prop(f"{self._use_helper('py_lshift_i64')}({l_code}, {r_code})")
        if op == BinOpKind.RSHIFT:
            return self._prop(f"{self._use_helper('py_rshift_i64')}({l_code}, {r_code})")

        if checked:
            if op == BinOpKind.ADD:
                return self._prop(f"{self._use_helper('py_checked_add')}({l_code}, {r_code})")
            if op == BinOpKind.SUB:
                return self._prop(f"{self._use_helper('py_checked_sub')}({l_code}, {r_code})")
            if op == BinOpKind.MULT:
                return self._prop(f"{self._use_helper('py_checked_mul')}({l_code}, {r_code})")

        return f"({l_code} {op.value} {r_code})"

    def _emit_compare_pair(
        self,
        op: CmpOpKind,
        left_code: str,
        left_ty: PyrsType,
        right_code: str,
        right_ty: PyrsType,
    ) -> str:
        if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
            if isinstance(left_ty, OptionalType):
                method = "is_none()" if op == CmpOpKind.IS else "is_some()"
                return f"({left_code}).{method}"
            if isinstance(right_ty, OptionalType):
                method = "is_none()" if op == CmpOpKind.IS else "is_some()"
                return f"({right_code}).{method}"
            return "true" if op == CmpOpKind.IS else "false"
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
            neg = "!" if op == CmpOpKind.NOT_IN else ""
            if right_ty == Type.STR:
                return f"({neg}({right_code}).contains(({left_code}).as_str()))"
            if isinstance(right_ty, (ListType, SetType)):
                if (
                    isinstance(right_ty, ListType)
                    and left_ty == Type.INT
                    and right_ty.elem == Type.FLOAT
                ):
                    left_code = f"&({left_code} as f64)"
                return f"({neg}({right_code}).contains({left_code}))"
            if isinstance(right_ty, DictType):
                return f"({neg}({right_code}).contains_key({left_code}))"

        if left_ty == Type.INT and right_ty == Type.FLOAT:
            left_code = f"({left_code} as f64)"
        elif left_ty == Type.FLOAT and right_ty == Type.INT:
            right_code = f"({right_code} as f64)"
        return f"({left_code} {op.value} {right_code})"

    def _emit_compare(self, expr: CompareExpr, *, checked: bool) -> str:
        if len(expr.ops) == 1:
            op = expr.ops[0]
            if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
                comp = expr.comparators[0]
                if (
                    isinstance(comp.ty, ListType)
                    and expr.left.ty == Type.INT
                    and comp.ty.elem == Type.FLOAT
                ):
                    l_code = self._emit_expr(expr.left, checked=checked)
                else:
                    l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(comp, checked=checked)
                return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, comp.ty)
            if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
                l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(expr.comparators[0], checked=checked)
                return self._emit_compare_pair(
                    op, l_code, expr.left.ty, r_code, expr.comparators[0].ty
                )
            if not expr.left.ty.is_copy or not expr.comparators[0].ty.is_copy:
                l_code = self._emit_ref_expr(expr.left, checked=checked)
                r_code = self._emit_ref_expr(expr.comparators[0], checked=checked)
            else:
                l_code = self._emit_expr(expr.left, checked=checked)
                r_code = self._emit_expr(expr.comparators[0], checked=checked)
            return self._emit_compare_pair(op, l_code, expr.left.ty, r_code, expr.comparators[0].ty)

        # Chained comparison: bind each operand once in short-circuiting nested blocks.
        operands: list[Expr] = [expr.left, *expr.comparators]
        first_tmp = self._next_tmp("cmp")
        first_val = self._emit_expr(operands[0], checked=checked)

        def build_chain(idx: int, prev_tmp: str, prev_ty: PyrsType) -> str:
            cur_tmp = self._next_tmp("cmp")
            cur_val = self._emit_expr(operands[idx + 1], checked=checked)
            cur_ty = operands[idx + 1].ty
            cmp_expr = self._emit_compare_pair(expr.ops[idx], prev_tmp, prev_ty, cur_tmp, cur_ty)
            if idx == len(expr.ops) - 1:
                return f"{{ let {cur_tmp} = {cur_val}; {_strip_outer_parens(cmp_expr)} }}"
            rest = build_chain(idx + 1, cur_tmp, cur_ty)
            return f"{{ let {cur_tmp} = {cur_val}; {cmp_expr} && {rest} }}"

        inner = build_chain(0, first_tmp, operands[0].ty)
        return f"{{ let {first_tmp} = {first_val}; {inner} }}"

    def _emit_comp_iter_source(self, iterable: Expr, *, checked: bool) -> str:
        if (
            isinstance(iterable, CallExpr)
            and iterable.is_builtin
            and iterable.func_name == "__range"
        ):
            r_args = iterable.args
            if len(r_args) == 1:
                stop = self._emit_expr(r_args[0], checked=checked)
                return f"(0_i64..{stop})"
            if len(r_args) == 2:
                start = self._emit_expr(r_args[0], checked=checked)
                stop = self._emit_expr(r_args[1], checked=checked)
                return f"({start}..{stop})"
            self._use_helper("PyRange")
            s0 = self._emit_expr(r_args[0], checked=checked)
            s1 = self._emit_expr(r_args[1], checked=checked)
            s2 = self._emit_expr(r_args[2], checked=checked)
            return self._prop(f"PyRange::new({s0}, {s1}, {s2})")
        it_ref = self._emit_ref_expr(iterable, checked=checked)
        if isinstance(iterable.ty, (ListType, SetType)):
            return f"({it_ref}).iter().cloned()"
        if isinstance(iterable.ty, DictType):
            return f"({it_ref}).keys().cloned()"
        raise AssertionError(f"Unsupported comprehension iterable: {iterable.ty!r}")

    def _emit_seq_comp(self, expr: ListCompExpr | SetCompExpr, *, checked: bool) -> str:
        out_tmp = self._next_tmp("comp")
        target = _rust_ident(expr.target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        elt_code = self._emit_expr(expr.elt, checked=checked)
        if isinstance(expr, ListCompExpr):
            init = f"let mut {out_tmp}: {expr.ty.rust_type()} = Vec::new();"
            push = f"{out_tmp}.push({elt_code});"
        else:
            init = f"let mut {out_tmp}: {expr.ty.rust_type()} = std::collections::HashSet::new();"
            push = f"{out_tmp}.insert({elt_code});"
        if expr.cond is not None:
            cond_code = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
            body = f"if {cond_code} {{ {push} }}"
        else:
            body = push
        return f"{{ {init} for {target} in {src} {{ {body} }} {out_tmp} }}"

    def _emit_dict_comp(self, expr: DictCompExpr, *, checked: bool) -> str:
        out_tmp = self._next_tmp("dcomp")
        init = f"let mut {out_tmp}: {expr.ty.rust_type()} = std::collections::HashMap::new();"
        k_code = self._emit_expr(expr.key_expr, checked=checked)
        v_code = self._emit_expr(expr.val_expr, checked=checked)
        ins = f"{out_tmp}.insert({k_code}, {v_code});"
        if expr.cond is not None:
            cond_code = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
            body = f"if {cond_code} {{ {ins} }}"
        else:
            body = ins
        if expr.val_target is not None:
            kt = _rust_ident(expr.key_target)
            vt = _rust_ident(expr.val_target)
            d_ref = self._emit_ref_expr(expr.iterable, checked=checked)
            src = f"({d_ref}).iter().map(|(k, v)| (k.clone(), v.clone()))"
            return f"{{ {init} for ({kt}, {vt}) in {src} {{ {body} }} {out_tmp} }}"
        kt = _rust_ident(expr.key_target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        return f"{{ {init} for {kt} in {src} {{ {body} }} {out_tmp} }}"

    def _emit_sorted_call(self, expr: SortedCallExpr, *, checked: bool) -> str:
        tmp = self._next_tmp("sorted")
        it_ref = self._emit_ref_expr(expr.iterable, checked=checked)
        if expr.key_body is not None and expr.key_param is not None:
            kp = _rust_ident(expr.key_param)
            kty = expr.key_body.ty
            kcode = self._emit_expr(expr.key_body, checked=checked)
            # Pair each element with its computed key, sort by key, unwrap elements.
            ktmp = self._next_tmp("keyed")
            cmp = "a.0.total_cmp(&b.0)" if kty == Type.FLOAT else "a.0.cmp(&b.0)"
            rev_stmt = ""
            if expr.reverse is not None:
                rc = self._emit_expr(expr.reverse, checked=checked)
                rev_stmt = f" if {rc} {{ {ktmp}.reverse(); }}"
            return (
                f"{{ let mut {ktmp}: Vec<({kty.rust_type()}, {expr.ty.elem.rust_type()})> = "
                f"Vec::new(); "
                f"for {kp} in ({it_ref}).iter().cloned() {{ "
                f"let __k = {kcode}; {ktmp}.push((__k, {kp})); }} "
                f"{ktmp}.sort_by(|a, b| {cmp});{rev_stmt} "
                f"{ktmp}.into_iter().map(|(_, v)| v).collect::<{expr.ty.rust_type()}>() }}"
            )
        elem_ty = expr.ty.elem
        cmp = "|a, b| a.total_cmp(b)" if elem_ty == Type.FLOAT else "|a, b| a.cmp(b)"
        rev_stmt = ""
        if expr.reverse is not None:
            rc = self._emit_expr(expr.reverse, checked=checked)
            rev_stmt = f" if {rc} {{ {tmp}.reverse(); }}"
        return f"{{ let mut {tmp} = (*({it_ref})).clone(); {tmp}.sort_by({cmp});{rev_stmt} {tmp} }}"

    def _emit_gen_reduce(self, expr: GenReduceExpr, *, checked: bool) -> str:
        target = _rust_ident(expr.target)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked)
        elt_code = self._emit_expr(expr.elt, checked=checked)
        acc = self._next_tmp("red")
        if expr.func == "any":
            step = f"if {elt_code} {{ {acc} = true; break; }}"
            if expr.cond is not None:
                cc = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                step = f"if {cc} {{ {step} }}"
            return f"{{ let mut {acc}: bool = false; for {target} in {src} {{ {step} }} {acc} }}"
        if expr.func == "all":
            step = f"if !({elt_code}) {{ {acc} = false; break; }}"
            if expr.cond is not None:
                cc = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                step = f"if {cc} {{ {step} }}"
            return f"{{ let mut {acc}: bool = true; for {target} in {src} {{ {step} }} {acc} }}"
        # sum
        zero = "0.0_f64" if expr.ty == Type.FLOAT else "0_i64"
        step = f"{acc} += {elt_code};"
        if expr.cond is not None:
            cc = _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
            step = f"if {cc} {{ {step} }}"
        return (
            f"{{ let mut {acc}: {expr.ty.rust_type()} = {zero}; "
            f"for {target} in {src} {{ {step} }} {acc} }}"
        )

    def _emit_call(self, expr: CallExpr, *, checked: bool) -> str:
        if not expr.is_builtin:
            callee = self._func_map.get(expr.func_name)
            arg_strs: list[str] = []
            for idx, a in enumerate(expr.args):
                mode = callee.params[idx].mode if callee is not None else ParamMode.OWNED
                if isinstance(a.ty, ArrayType):
                    if mode == ParamMode.BORROW:
                        arg_strs.append(f"({self._emit_ref_expr(a, checked=checked)}).view()")
                    elif mode == ParamMode.BORROW_MUT and isinstance(a, VarExpr):
                        arg_strs.append(f"{_rust_ident(a.name)}.view_mut()")
                    else:
                        arg_strs.append(self._emit_expr(a, checked=checked))
                elif mode == ParamMode.BORROW:
                    arg_strs.append(self._emit_ref_expr(a, checked=checked))
                elif mode == ParamMode.BORROW_MUT and isinstance(a, VarExpr):
                    arg_strs.append(self._emit_mut_ref_var(a.name))
                else:
                    arg_strs.append(self._emit_expr(a, checked=checked))
            args_code = ", ".join(arg_strs)
            return self._prop(f"{_rust_ident(expr.func_name)}({args_code})")

        name = expr.func_name
        if name == "len":
            arg = expr.args[0]
            if isinstance(arg.ty, TupleType):
                return f"{len(arg.ty.elems)}_i64"
            if isinstance(arg, VarExpr):
                recv = _rust_ident(arg.name)
            else:
                recv = f"({self._emit_ref_expr(arg, checked=checked)})"
            if isinstance(arg.ty, ArrayType):
                return f"({recv}.shape()[0] as i64)"
            if arg.ty == Type.STR:
                return f"({recv}.chars().count() as i64)"
            return f"({recv}.len() as i64)"
        if name == "set":
            arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({arg_ref}).iter().cloned().collect::<std::collections::HashSet<_>>()"
        if name == "int":
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_parse_int")
                s_ref = self._emit_ref_expr(arg, checked=checked)
                base = (
                    self._emit_expr(expr.args[1], checked=checked)
                    if len(expr.args) == 2
                    else "10_i64"
                )
                return self._prop(f"{helper}({s_ref}, {base})")
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return code
            if arg.ty == Type.FLOAT:
                helper = self._use_helper("py_float_to_i64")
                return self._prop(f"{helper}({code})")
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1_i64 }} else {{ 0_i64 }})"
        if name == "float":
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_parse_float")
                s_ref = self._emit_ref_expr(arg, checked=checked)
                return self._prop(f"{helper}({s_ref})")
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.FLOAT:
                return code
            if arg.ty == Type.INT:
                return f"({code} as f64)"
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1.0_f64 }} else {{ 0.0_f64 }})"
        if name == "str":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.STR:
                return code
            if arg.ty == Type.INT:
                return f"({code}).to_string()"
            if arg.ty == Type.FLOAT:
                helper = self._use_helper("py_float_str")
                return f"{helper}({code})"
            if arg.ty == Type.BOOL:
                return f'(if {code} {{ "True".to_string() }} else {{ "False".to_string() }})'
        if name == "bool":
            arg = expr.args[0]
            if arg.ty == Type.STR or isinstance(arg.ty, (ListType, DictType, SetType)):
                ref_a = self._emit_ref_expr(arg, checked=checked)
                return f"(!({ref_a}).is_empty())"
            if isinstance(arg.ty, OptionalType):
                ref_a = self._emit_ref_expr(arg, checked=checked)
                return f"({ref_a}).is_some()"
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.BOOL:
                return code
            if arg.ty == Type.INT:
                return f"({code} != 0_i64)"
            if arg.ty == Type.FLOAT:
                return f"({code} != 0.0_f64)"
        if name == "abs":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return self._prop(f"{self._use_helper('py_abs_i64')}({code})")
            return f"({code}).abs()"
        if name == "round":
            if len(expr.args) == 1:
                if expr.args[0].ty == Type.INT:
                    return self._emit_expr(expr.args[0], checked=checked)
                helper = self._use_helper("py_round_i64")
                a0 = _strip_outer_parens(self._as_float(expr.args[0], checked=checked))
                return self._prop(f"{helper}({a0})")
            helper = self._use_helper("py_round_ndigits")
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._emit_expr(expr.args[1], checked=checked)
            return f"{helper}({a0}, {a1})"
        if name == "divmod":
            helper = self._use_helper("py_divmod_i64")
            a0 = self._emit_expr(expr.args[0], checked=checked)
            a1 = self._emit_expr(expr.args[1], checked=checked)
            return self._prop(f"{helper}({a0}, {a1})")
        if name == "pow":
            if len(expr.args) == 3:
                helper = self._use_helper("py_pow_mod_i64")
                a0 = self._emit_expr(expr.args[0], checked=checked)
                a1 = self._emit_expr(expr.args[1], checked=checked)
                a2 = self._emit_expr(expr.args[2], checked=checked)
                return self._prop(f"{helper}({a0}, {a1}, {a2})")
            if expr.ty == Type.INT:
                helper = self._use_helper("py_pow_i64")
                a0 = self._emit_expr(expr.args[0], checked=checked)
                a1 = self._emit_expr(expr.args[1], checked=checked)
                return self._prop(f"{helper}({a0}, {a1})")
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._as_float(expr.args[1], checked=checked)
            return f"({a0}).powf({a1})"
        if name == "sum":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            acc = self._next_tmp("sum")
            if len(expr.args) == 2:
                init = (
                    self._as_float(expr.args[1], checked=checked)
                    if expr.ty == Type.FLOAT
                    else self._emit_expr(expr.args[1], checked=checked)
                )
            else:
                init = "0.0_f64" if expr.ty == Type.FLOAT else "0_i64"
            elem_ty = expr.args[0].ty.elem  # type: ignore[union-attr]
            cast = " as f64" if (expr.ty == Type.FLOAT and elem_ty == Type.INT) else ""
            return (
                f"{{ let mut {acc}: {expr.ty.rust_type()} = {init}; "
                f"for __x in ({ref_it}).iter() {{ {acc} += *__x{cast}; }} {acc} }}"
            )
        if name == "any":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().any(|&b| b)"
        if name == "all":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().all(|&b| b)"
        if name in ("min_iter", "max_iter"):
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            is_min = name == "min_iter"
            op_name = "min" if is_min else "max"
            fn_m = "min_by" if is_min else "max_by"
            cmp = "|a, b| a.total_cmp(b)" if expr.ty == Type.FLOAT else "|a, b| a.cmp(b)"
            return self._prop(
                f"({ref_it}).iter().{fn_m}({cmp}).cloned()"
                f'.ok_or_else(|| CoreError::Value("{op_name}() iterable argument is empty"'
                ".to_string()))"
            )
        if name in ("min", "max"):
            if expr.ty == Type.INT:
                acc = self._emit_expr(expr.args[0], checked=checked)
                for a in expr.args[1:]:
                    c = self._emit_expr(a, checked=checked)
                    acc = f"({acc}).{name}({c})"
                return acc
            acc = self._as_float(expr.args[0], checked=checked)
            for a in expr.args[1:]:
                c = self._as_float(a, checked=checked)
                acc = f"({acc}).{name}({c})"
            return acc

        raise AssertionError(f"Unhandled builtin call: {expr!r}")


def emit_module(
    module: ModuleIR,
    *,
    use_runtime_crate: bool = False,
    source_locations: bool = False,
) -> str:
    """Emit complete safe Rust + PyO3 source code for a typed ModuleIR."""
    return _RustEmitter(
        module,
        use_runtime_crate=use_runtime_crate,
        source_locations=source_locations,
    ).emit()

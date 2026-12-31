//! JSON serialization matching CPython's `json.dumps` for statically typed values.
use super::{PyDictMap, py_float_str};

pub struct JsonOpts<'a> {
    pub ensure_ascii: bool,
    pub sort_keys: bool,
    pub item_sep: &'a str,
    pub key_sep: &'a str,
}

pub trait PyJson {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>);
}

fn write_json_str(s: &str, out: &mut String, ensure_ascii: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !c.is_ascii() => {
                use std::fmt::Write;
                let cp = c as u32;
                if cp <= 0xFFFF {
                    let _ = write!(out, "\\u{cp:04x}");
                } else {
                    let adj = cp - 0x10000;
                    let hi = 0xD800 + (adj >> 10);
                    let lo = 0xDC00 + (adj & 0x3FF);
                    let _ = write!(out, "\\u{hi:04x}\\u{lo:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl PyJson for i64 {
    fn write_json(&self, out: &mut String, _opts: &JsonOpts<'_>) {
        use std::fmt::Write;
        let _ = write!(out, "{self}");
    }
}

impl PyJson for f64 {
    fn write_json(&self, out: &mut String, _opts: &JsonOpts<'_>) {
        if self.is_nan() {
            out.push_str("NaN");
        } else if self.is_infinite() {
            out.push_str(if self.is_sign_negative() { "-Infinity" } else { "Infinity" });
        } else {
            out.push_str(&py_float_str(*self));
        }
    }
}

impl PyJson for bool {
    fn write_json(&self, out: &mut String, _opts: &JsonOpts<'_>) {
        out.push_str(if *self { "true" } else { "false" });
    }
}

impl PyJson for str {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
        write_json_str(self, out, opts.ensure_ascii);
    }
}

impl PyJson for String {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
        write_json_str(self, out, opts.ensure_ascii);
    }
}

impl PyJson for () {
    fn write_json(&self, out: &mut String, _opts: &JsonOpts<'_>) {
        out.push_str("null");
    }
}

impl<T: PyJson> PyJson for Option<T> {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
        match self {
            Some(v) => v.write_json(out, opts),
            None => out.push_str("null"),
        }
    }
}

impl<T: PyJson> PyJson for Vec<T> {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
        out.push('[');
        for (i, item) in self.iter().enumerate() {
            if i > 0 {
                out.push_str(opts.item_sep);
            }
            item.write_json(out, opts);
        }
        out.push(']');
    }
}

impl<T: PyJson> PyJson for [T] {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
        out.push('[');
        for (i, item) in self.iter().enumerate() {
            if i > 0 {
                out.push_str(opts.item_sep);
            }
            item.write_json(out, opts);
        }
        out.push(']');
    }
}

impl<V: PyJson> PyJson for PyDictMap<String, V> {
    fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
        out.push('{');
        if opts.sort_keys {
            let mut entries: Vec<(&String, &V)> = self.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                write_json_str(k, out, opts.ensure_ascii);
                out.push_str(opts.key_sep);
                v.write_json(out, opts);
            }
        } else {
            for (i, (k, v)) in self.iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                write_json_str(k, out, opts.ensure_ascii);
                out.push_str(opts.key_sep);
                v.write_json(out, opts);
            }
        }
        out.push('}');
    }
}

macro_rules! impl_py_json_tuple {
    ($(($($idx:tt : $T:ident),+)),+ $(,)?) => {
        $(
            impl<$($T: PyJson),+> PyJson for ($($T,)+) {
                fn write_json(&self, out: &mut String, opts: &JsonOpts<'_>) {
                    out.push('[');
                    let mut first = true;
                    $(
                        if !first {
                            out.push_str(opts.item_sep);
                        }
                        first = false;
                        self.$idx.write_json(out, opts);
                    )+
                    let _ = first;
                    out.push(']');
                }
            }
        )+
    };
}

impl_py_json_tuple!(
    (0: T0),
    (0: T0, 1: T1),
    (0: T0, 1: T1, 2: T2),
    (0: T0, 1: T1, 2: T2, 3: T3),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7),
);

pub fn dumps<T: PyJson + ?Sized>(
    value: &T,
    ensure_ascii: bool,
    sort_keys: bool,
    item_sep: &str,
    key_sep: &str,
) -> String {
    let mut out = String::new();
    let opts = JsonOpts {
        ensure_ascii,
        sort_keys,
        item_sep,
        key_sep,
    };
    value.write_json(&mut out, &opts);
    out
}

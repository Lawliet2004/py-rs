//! Compact safe-Rust PikeVM regex engine for literal Python `re` patterns.
use super::CoreError;

pub const IGNORECASE: i64 = 2;
pub const MULTILINE: i64 = 8;
pub const DOTALL: i64 = 16;
pub const ASCII: i64 = 256;

#[derive(Clone, Debug)]
pub struct Match {
    pub text: String,
    pub slots: Vec<Option<usize>>, // char indices: [start0, end0, start1, end1, ...]
}

impl Match {
    pub fn start(&self, group: i64) -> Result<i64, CoreError> {
        let idx = self.group_index(group)?;
        Ok(self.slots[idx * 2].map_or(-1, |v| v as i64))
    }

    pub fn end(&self, group: i64) -> Result<i64, CoreError> {
        let idx = self.group_index(group)?;
        Ok(self.slots[idx * 2 + 1].map_or(-1, |v| v as i64))
    }

    pub fn span(&self, group: i64) -> Result<(i64, i64), CoreError> {
        Ok((self.start(group)?, self.end(group)?))
    }

    pub fn group(&self, group: i64) -> Result<String, CoreError> {
        let idx = self.group_index(group)?;
        match (self.slots[idx * 2], self.slots[idx * 2 + 1]) {
            (Some(s), Some(e)) => Ok(self.text.chars().skip(s).take(e - s).collect()),
            _ => Ok(String::new()),
        }
    }

    pub fn group_opt(&self, group: i64) -> Result<Option<String>, CoreError> {
        let idx = self.group_index(group)?;
        match (self.slots[idx * 2], self.slots[idx * 2 + 1]) {
            (Some(s), Some(e)) => Ok(Some(self.text.chars().skip(s).take(e - s).collect())),
            _ => Ok(None),
        }
    }

    fn group_index(&self, group: i64) -> Result<usize, CoreError> {
        let n = self.slots.len() / 2;
        if group < 0 || (group as usize) >= n {
            return Err(CoreError::Index("no such group".to_string()));
        }
        Ok(group as usize)
    }
}

#[derive(Clone, Debug)]
enum ClassItem {
    Single(char),
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Clone, Debug)]
struct CharClass {
    negated: bool,
    items: Vec<ClassItem>,
}

impl CharClass {
    fn matches(&self, ch: char, ignore_case: bool, ascii: bool) -> bool {
        let hit = self.items.iter().any(|item| match *item {
            ClassItem::Single(c) => char_eq(ch, c, ignore_case),
            ClassItem::Range(lo, hi) => {
                if ignore_case {
                    let lc = to_lower(ch);
                    lc >= to_lower(lo) && lc <= to_lower(hi)
                } else {
                    ch >= lo && ch <= hi
                }
            }
            ClassItem::Digit(pos) => is_digit(ch, ascii) == pos,
            ClassItem::Word(pos) => is_word(ch, ascii) == pos,
            ClassItem::Space(pos) => is_space(ch, ascii) == pos,
        });
        if self.negated { !hit } else { hit }
    }
}

#[inline]
fn to_lower(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

#[inline]
fn char_eq(a: char, b: char, ignore_case: bool) -> bool {
    a == b || (ignore_case && to_lower(a) == to_lower(b))
}

#[inline]
fn is_digit(c: char, ascii: bool) -> bool {
    if ascii { c.is_ascii_digit() } else { c.is_numeric() }
}

#[inline]
fn is_word(c: char, ascii: bool) -> bool {
    if ascii { c.is_ascii_alphanumeric() || c == '_' } else { c.is_alphanumeric() || c == '_' }
}

#[inline]
fn is_space(c: char, ascii: bool) -> bool {
    if ascii {
        matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
    } else {
        c.is_whitespace()
    }
}

#[derive(Clone, Debug)]
enum Inst {
    Char(char),
    Any,
    Class(CharClass),
    StartText,
    EndText,
    StartLine,
    EndLine,
    WordBoundary(bool),
    Save(usize),
    Jump(usize),
    Split(usize, usize),
    Match,
}

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    Char(char),
    Any,
    Class(CharClass),
    Anchor(Anchor),
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Group(Option<usize>, Box<Ast>),
    Repeat { inner: Box<Ast>, min: usize, max: Option<usize>, greedy: bool },
}

#[derive(Clone, Copy, Debug)]
enum Anchor {
    StartText,
    EndText,
    StartLine,
    EndLine,
    WordBoundary(bool),
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    groups: usize,
    flags: i64,
}

impl Parser {
    fn parse(pattern: &str, flags: i64) -> (Ast, usize) {
        let mut p = Self {
            chars: pattern.chars().collect(),
            pos: 0,
            groups: 0,
            flags,
        };
        let ast = p.parse_alt();
        (ast, p.groups)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> Ast {
        let mut branches = vec![self.parse_concat()];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_concat());
        }
        if branches.len() == 1 {
            branches.pop().unwrap_or(Ast::Empty)
        } else {
            Ast::Alt(branches)
        }
    }

    fn parse_concat(&mut self) -> Ast {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == ')' || c == '|' {
                break;
            }
            items.push(self.parse_quantified());
        }
        match items.len() {
            0 => Ast::Empty,
            1 => items.pop().unwrap_or(Ast::Empty),
            _ => Ast::Concat(items),
        }
    }

    fn parse_quantified(&mut self) -> Ast {
        let atom = self.parse_atom();
        let (min, max) = match self.peek() {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some('{') => {
                if let Some(bounds) = self.try_parse_brace() {
                    bounds
                } else {
                    return atom;
                }
            }
            _ => return atom,
        };
        let greedy = if self.peek() == Some('?') {
            self.pos += 1;
            false
        } else {
            true
        };
        Ast::Repeat { inner: Box::new(atom), min, max, greedy }
    }

    fn try_parse_brace(&mut self) -> Option<(usize, Option<usize>)> {
        let save = self.pos;
        self.pos += 1; // '{'
        let min = self.read_uint()?;
        match self.peek() {
            Some('}') => {
                self.pos += 1;
                Some((min, Some(min)))
            }
            Some(',') => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    Some((min, None))
                } else if let Some(max) = self.read_uint() {
                    if self.peek() == Some('}') {
                        self.pos += 1;
                        Some((min, Some(max)))
                    } else {
                        self.pos = save;
                        None
                    }
                } else {
                    self.pos = save;
                    None
                }
            }
            _ => {
                self.pos = save;
                None
            }
        }
    }

    fn read_uint(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val: usize = 0;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                val = val.saturating_mul(10).saturating_add(d as usize);
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos > start { Some(val) } else { None }
    }

    fn parse_atom(&mut self) -> Ast {
        match self.next().unwrap_or('\0') {
            '.' => Ast::Any,
            '^' => {
                if (self.flags & MULTILINE) != 0 {
                    Ast::Anchor(Anchor::StartLine)
                } else {
                    Ast::Anchor(Anchor::StartText)
                }
            }
            '$' => {
                if (self.flags & MULTILINE) != 0 {
                    Ast::Anchor(Anchor::EndLine)
                } else {
                    Ast::Anchor(Anchor::EndText)
                }
            }
            '(' => {
                let idx = if self.peek() == Some('?') && self.chars.get(self.pos + 1) == Some(&':')
                {
                    self.pos += 2;
                    None
                } else {
                    self.groups += 1;
                    Some(self.groups)
                };
                let inner = self.parse_alt();
                if self.peek() == Some(')') {
                    self.pos += 1;
                }
                Ast::Group(idx, Box::new(inner))
            }
            '[' => Ast::Class(self.parse_class()),
            '\\' => self.parse_escape(),
            c => Ast::Char(c),
        }
    }

    fn parse_escape(&mut self) -> Ast {
        match self.next().unwrap_or('\\') {
            'd' => Ast::Class(CharClass { negated: false, items: vec![ClassItem::Digit(true)] }),
            'D' => Ast::Class(CharClass { negated: false, items: vec![ClassItem::Digit(false)] }),
            'w' => Ast::Class(CharClass { negated: false, items: vec![ClassItem::Word(true)] }),
            'W' => Ast::Class(CharClass { negated: false, items: vec![ClassItem::Word(false)] }),
            's' => Ast::Class(CharClass { negated: false, items: vec![ClassItem::Space(true)] }),
            'S' => Ast::Class(CharClass { negated: false, items: vec![ClassItem::Space(false)] }),
            'A' => Ast::Anchor(Anchor::StartText),
            'Z' => Ast::Anchor(Anchor::EndText),
            'b' => Ast::Anchor(Anchor::WordBoundary(true)),
            'B' => Ast::Anchor(Anchor::WordBoundary(false)),
            'n' => Ast::Char('\n'),
            'r' => Ast::Char('\r'),
            't' => Ast::Char('\t'),
            'f' => Ast::Char('\x0c'),
            'v' => Ast::Char('\x0b'),
            'x' => Ast::Char(self.read_hex(2)),
            c => Ast::Char(c),
        }
    }

    fn read_hex(&mut self, n: usize) -> char {
        let mut val: u32 = 0;
        for _ in 0..n {
            if let Some(c) = self.peek().and_then(|c| c.to_digit(16)) {
                val = val * 16 + c;
                self.pos += 1;
            }
        }
        char::from_u32(val).unwrap_or('\0')
    }

    fn parse_class(&mut self) -> CharClass {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        while let Some(c) = self.peek() {
            if c == ']' && !first {
                self.pos += 1;
                break;
            }
            first = false;
            let item = self.parse_class_item();
            if let ClassItem::Single(lo) = item {
                if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                    self.pos += 1;
                    if let ClassItem::Single(hi) = self.parse_class_item() {
                        items.push(ClassItem::Range(lo, hi));
                        continue;
                    }
                }
            }
            items.push(item);
        }
        CharClass { negated, items }
    }

    fn parse_class_item(&mut self) -> ClassItem {
        match self.next().unwrap_or('\0') {
            '\\' => match self.next().unwrap_or('\\') {
                'd' => ClassItem::Digit(true),
                'D' => ClassItem::Digit(false),
                'w' => ClassItem::Word(true),
                'W' => ClassItem::Word(false),
                's' => ClassItem::Space(true),
                'S' => ClassItem::Space(false),
                'n' => ClassItem::Single('\n'),
                'r' => ClassItem::Single('\r'),
                't' => ClassItem::Single('\t'),
                'f' => ClassItem::Single('\x0c'),
                'v' => ClassItem::Single('\x0b'),
                'x' => ClassItem::Single(self.read_hex(2)),
                c => ClassItem::Single(c),
            },
            c => ClassItem::Single(c),
        }
    }
}

fn compile_ast(ast: &Ast, prog: &mut Vec<Inst>) {
    match ast {
        Ast::Empty => {}
        Ast::Char(c) => prog.push(Inst::Char(*c)),
        Ast::Any => prog.push(Inst::Any),
        Ast::Class(cc) => prog.push(Inst::Class(cc.clone())),
        Ast::Anchor(a) => prog.push(match a {
            Anchor::StartText => Inst::StartText,
            Anchor::EndText => Inst::EndText,
            Anchor::StartLine => Inst::StartLine,
            Anchor::EndLine => Inst::EndLine,
            Anchor::WordBoundary(pos) => Inst::WordBoundary(*pos),
        }),
        Ast::Concat(items) => {
            for item in items {
                compile_ast(item, prog);
            }
        }
        Ast::Alt(branches) => {
            let mut jumps = Vec::new();
            for (i, branch) in branches.iter().enumerate() {
                if i + 1 < branches.len() {
                    let split = prog.len();
                    prog.push(Inst::Split(split + 1, 0));
                    compile_ast(branch, prog);
                    jumps.push(prog.len());
                    prog.push(Inst::Jump(0));
                    let next = prog.len();
                    prog[split] = Inst::Split(split + 1, next);
                } else {
                    compile_ast(branch, prog);
                }
            }
            let end = prog.len();
            for j in jumps {
                prog[j] = Inst::Jump(end);
            }
        }
        Ast::Group(Some(idx), inner) => {
            prog.push(Inst::Save(idx * 2));
            compile_ast(inner, prog);
            prog.push(Inst::Save(idx * 2 + 1));
        }
        Ast::Group(None, inner) => compile_ast(inner, prog),
        Ast::Repeat { inner, min, max, greedy } => {
            for _ in 0..*min {
                compile_ast(inner, prog);
            }
            match max {
                None => {
                    let start = prog.len();
                    prog.push(Inst::Split(0, 0));
                    let body = prog.len();
                    compile_ast(inner, prog);
                    prog.push(Inst::Jump(start));
                    let end = prog.len();
                    prog[start] = if *greedy { Inst::Split(body, end) } else { Inst::Split(end, body) };
                }
                Some(hi) => {
                    for _ in *min..*hi {
                        let split = prog.len();
                        prog.push(Inst::Split(0, 0));
                        let body = prog.len();
                        compile_ast(inner, prog);
                        let end = prog.len();
                        prog[split] =
                            if *greedy { Inst::Split(body, end) } else { Inst::Split(end, body) };
                    }
                }
            }
        }
    }
}

pub struct Regex {
    prog: Vec<Inst>,
    num_groups: usize,
    ignore_case: bool,
    dotall: bool,
    ascii: bool,
}

impl Regex {
    pub fn new(pattern: &str, flags: i64) -> Self {
        let (ast, groups) = Parser::parse(pattern, flags);
        let mut prog = vec![Inst::Save(0)];
        compile_ast(&ast, &mut prog);
        prog.push(Inst::Save(1));
        prog.push(Inst::Match);
        Self {
            prog,
            num_groups: groups + 1,
            ignore_case: (flags & IGNORECASE) != 0,
            dotall: (flags & DOTALL) != 0,
            ascii: (flags & ASCII) != 0,
        }
    }

    fn exec_at(&self, chars: &[char], start: usize, anchored_end: bool) -> Option<Vec<Option<usize>>> {
        let n_slots = self.num_groups * 2;
        let mut cur: Vec<(usize, Vec<Option<usize>>)> = Vec::new();
        let mut seen = vec![0u32; self.prog.len()];
        let mut epoch = 1u32;
        self.add_thread(&mut cur, 0, vec![None; n_slots], chars, start, &mut seen, epoch);

        let mut best: Option<Vec<Option<usize>>> = None;
        let mut pos = start;
        loop {
            let mut next_threads: Vec<(usize, Vec<Option<usize>>)> = Vec::new();
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                seen.fill(0);
                epoch = 1;
            }
            for (pc, slots) in cur {
                match &self.prog[pc] {
                    Inst::Match => {
                        if !anchored_end || pos == chars.len() {
                            best = Some(slots);
                            break;
                        }
                    }
                    Inst::Char(c) => {
                        if pos < chars.len() && char_eq(chars[pos], *c, self.ignore_case) {
                            self.add_thread(
                                &mut next_threads,
                                pc + 1,
                                slots,
                                chars,
                                pos + 1,
                                &mut seen,
                                epoch,
                            );
                        }
                    }
                    Inst::Any => {
                        if pos < chars.len() && (self.dotall || chars[pos] != '\n') {
                            self.add_thread(
                                &mut next_threads,
                                pc + 1,
                                slots,
                                chars,
                                pos + 1,
                                &mut seen,
                                epoch,
                            );
                        }
                    }
                    Inst::Class(cc) => {
                        if pos < chars.len() && cc.matches(chars[pos], self.ignore_case, self.ascii)
                        {
                            self.add_thread(
                                &mut next_threads,
                                pc + 1,
                                slots,
                                chars,
                                pos + 1,
                                &mut seen,
                                epoch,
                            );
                        }
                    }
                    _ => {}
                }
            }
            if next_threads.is_empty() || pos >= chars.len() {
                break;
            }
            cur = next_threads;
            pos += 1;
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread(
        &self,
        list: &mut Vec<(usize, Vec<Option<usize>>)>,
        pc: usize,
        mut slots: Vec<Option<usize>>,
        chars: &[char],
        pos: usize,
        seen: &mut [u32],
        epoch: u32,
    ) {
        if seen[pc] == epoch {
            return;
        }
        seen[pc] = epoch;
        match &self.prog[pc] {
            Inst::Jump(target) => {
                self.add_thread(list, *target, slots, chars, pos, seen, epoch);
            }
            Inst::Split(a, b) => {
                self.add_thread(list, *a, slots.clone(), chars, pos, seen, epoch);
                self.add_thread(list, *b, slots, chars, pos, seen, epoch);
            }
            Inst::Save(s) => {
                slots[*s] = Some(pos);
                self.add_thread(list, pc + 1, slots, chars, pos, seen, epoch);
            }
            Inst::StartText => {
                if pos == 0 {
                    self.add_thread(list, pc + 1, slots, chars, pos, seen, epoch);
                }
            }
            Inst::EndText => {
                if pos == chars.len() {
                    self.add_thread(list, pc + 1, slots, chars, pos, seen, epoch);
                }
            }
            Inst::StartLine => {
                if pos == 0 || chars[pos - 1] == '\n' {
                    self.add_thread(list, pc + 1, slots, chars, pos, seen, epoch);
                }
            }
            Inst::EndLine => {
                if pos == chars.len() || chars[pos] == '\n' {
                    self.add_thread(list, pc + 1, slots, chars, pos, seen, epoch);
                }
            }
            Inst::WordBoundary(positive) => {
                let left = pos > 0 && is_word(chars[pos - 1], self.ascii);
                let right = pos < chars.len() && is_word(chars[pos], self.ascii);
                if (left != right) == *positive {
                    self.add_thread(list, pc + 1, slots, chars, pos, seen, epoch);
                }
            }
            _ => list.push((pc, slots)),
        }
    }

    pub fn search(&self, text: &str) -> Option<Match> {
        let chars: Vec<char> = text.chars().collect();
        for start in 0..=chars.len() {
            if let Some(slots) = self.exec_at(&chars, start, false) {
                return Some(Match { text: text.to_string(), slots });
            }
        }
        None
    }

    pub fn match_start(&self, text: &str) -> Option<Match> {
        let chars: Vec<char> = text.chars().collect();
        self.exec_at(&chars, 0, false).map(|slots| Match { text: text.to_string(), slots })
    }

    pub fn fullmatch(&self, text: &str) -> Option<Match> {
        let chars: Vec<char> = text.chars().collect();
        self.exec_at(&chars, 0, true).map(|slots| Match { text: text.to_string(), slots })
    }

    fn find_iter(&self, chars: &[char]) -> Vec<Vec<Option<usize>>> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos <= chars.len() {
            let mut found = None;
            for start in pos..=chars.len() {
                if let Some(slots) = self.exec_at(chars, start, false) {
                    found = Some(slots);
                    break;
                }
            }
            let Some(slots) = found else { break };
            let start = slots[0].unwrap_or(0);
            let end = slots[1].unwrap_or(start);
            out.push(slots);
            pos = if end > start { end } else { end + 1 };
        }
        out
    }

    pub fn findall_str(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let group = if self.num_groups > 1 { 1 } else { 0 };
        self.find_iter(&chars)
            .into_iter()
            .map(|slots| match (slots[group * 2], slots[group * 2 + 1]) {
                (Some(s), Some(e)) => chars[s..e].iter().collect(),
                _ => String::new(),
            })
            .collect()
    }

    pub fn findall_groups(&self, text: &str) -> Vec<Vec<String>> {
        let chars: Vec<char> = text.chars().collect();
        self.find_iter(&chars)
            .into_iter()
            .map(|slots| {
                (1..self.num_groups)
                    .map(|g| match (slots[g * 2], slots[g * 2 + 1]) {
                        (Some(s), Some(e)) => chars[s..e].iter().collect(),
                        _ => String::new(),
                    })
                    .collect()
            })
            .collect()
    }

    pub fn sub(&self, repl: &str, text: &str, count: i64) -> String {
        let chars: Vec<char> = text.chars().collect();
        let limit = if count <= 0 { usize::MAX } else { count as usize };
        let mut out = String::new();
        let mut last = 0;
        for slots in self.find_iter(&chars).into_iter().take(limit) {
            let start = slots[0].unwrap_or(0);
            let end = slots[1].unwrap_or(start);
            for &c in &chars[last..start] {
                out.push(c);
            }
            expand_repl(repl, &chars, &slots, &mut out);
            last = end;
        }
        for &c in &chars[last..] {
            out.push(c);
        }
        out
    }

    pub fn split(&self, text: &str, maxsplit: i64) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let limit = if maxsplit <= 0 { usize::MAX } else { maxsplit as usize };
        let mut out = Vec::new();
        let mut last = 0;
        for slots in self.find_iter(&chars).into_iter().take(limit) {
            let start = slots[0].unwrap_or(0);
            let end = slots[1].unwrap_or(start);
            out.push(chars[last..start].iter().collect());
            last = end;
        }
        out.push(chars[last..].iter().collect());
        out
    }
}

fn expand_repl(repl: &str, chars: &[char], slots: &[Option<usize>], out: &mut String) {
    let mut it = repl.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(d) if d.is_ascii_digit() => {
                let g = (d as u8 - b'0') as usize;
                if g * 2 + 1 < slots.len() {
                    if let (Some(s), Some(e)) = (slots[g * 2], slots[g * 2 + 1]) {
                        for &ch in &chars[s..e] {
                            out.push(ch);
                        }
                    }
                }
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
}

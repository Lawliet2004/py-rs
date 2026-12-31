// Ordinary hand-written Rust for the kernels in kernels.py.
use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

fn collatz(n: i64) -> i64 {
    let mut best = 0;
    for start in 1..n {
        let (mut x, mut steps) = (start, 0);
        while x != 1 {
            x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 };
            steps += 1;
        }
        best = best.max(steps);
    }
    best
}
fn fib(n: i64) -> i64 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}
fn sieve(n: usize) -> i64 {
    let mut flags = vec![true; n];
    let mut count = 0;
    for i in 2..n {
        if flags[i] {
            count += 1;
            let mut j = i * i;
            while j < n {
                flags[j] = false;
                j += i;
            }
        }
    }
    count
}
fn mandelbrot(n: i64) -> i64 {
    let mut total = 0;
    for py in 0..n {
        for px in 0..n {
            let cx = 3.0 * px as f64 / n as f64 - 2.0;
            let cy = 2.0 * py as f64 / n as f64 - 1.0;
            let (mut x, mut y, mut k) = (0.0f64, 0.0f64, 0);
            while k < 100 && x * x + y * y <= 4.0 {
                let t = x * x - y * y + cx;
                y = 2.0 * x * y + cy;
                x = t;
                k += 1;
            }
            total += k;
        }
    }
    total
}
fn matmul(n: usize) -> f64 {
    let a: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| (i + j) as f64).collect()).collect();
    let b: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| i as f64 - j as f64).collect()).collect();
    let mut c = vec![vec![0.0; n]; n];
    for i in 0..n {
        for k in 0..n {
            let v = a[i][k];
            for j in 0..n {
                c[i][j] += v * b[k][j];
            }
        }
    }
    c[n / 2][n / 3]
}
fn int_dict(n: i64) -> i64 {
    let mut d: HashMap<i64, i64> = HashMap::new();
    let mut x: i64 = 1;
    for _ in 0..n {
        x = (x * 1103515245 + 12345) % 2147483648;
        *d.entry(x % 50000).or_insert(0) += 1;
    }
    *d.values().max().unwrap()
}
fn word_dict(n: i64) -> i64 {
    let words: Vec<String> = (0..n).map(|i| format!("word{}", i % 5000)).collect();
    let mut d: HashMap<&str, i64> = HashMap::new();
    for w in &words {
        *d.entry(w).or_insert(0) += 1;
    }
    d.len() as i64 + d["word7"]
}
fn text_scan(n: usize) -> i64 {
    let s = "banana split 42 ".repeat(n);
    s.bytes().filter(|&c| c == b'a' || c.is_ascii_digit()).count() as i64
}
fn join_upper(n: i64) -> i64 {
    let out: Vec<String> = (0..n).map(|i| format!("item{i}").to_uppercase()).collect();
    out.join(" ").len() as i64
}
fn sort_ints(n: usize) -> i64 {
    let mut xs = Vec::new();
    let mut x: i64 = 1;
    for _ in 0..n {
        x = (x * 1103515245 + 12345) % 2147483648;
        xs.push(x);
    }
    xs.sort();
    xs[n / 2]
}
fn prefix_sum(n: usize) -> i64 {
    let mut xs: Vec<i64> = (0..n as i64).map(|i| i % 1000).collect();
    for i in 1..n {
        xs[i] += xs[i - 1];
    }
    xs[n - 1]
}

fn time<T: std::fmt::Debug>(name: &str, f: impl Fn(i64) -> T) {
    let n: i64 = std::env::args().find_map(|a| Some(a.strip_prefix(&format!("{name}="))?.parse().unwrap())).unwrap();
    let mut best = f64::MAX;
    let mut out = None;
    for _ in 0..7 {
        let t = Instant::now();
        out = Some(black_box(f(black_box(n))));
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("{name} {best} {:?}", out.unwrap());
}
fn main() {
    time("collatz", collatz);
    time("fib", fib);
    time("sieve", |n| sieve(n as usize));
    time("mandelbrot", mandelbrot);
    time("matmul", |n| matmul(n as usize));
    time("int_dict", int_dict);
    time("word_dict", word_dict);
    time("text_scan", |n| text_scan(n as usize));
    time("join_upper", join_upper);
    time("sort_ints", |n| sort_ints(n as usize));
    time("prefix_sum", |n| prefix_sum(n as usize));
}

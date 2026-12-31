// Ordinary hand-written C++ for the kernels in kernels.py.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
using i64 = int64_t;
using std::string;
using std::vector;

static i64 collatz(i64 n) {
    i64 best = 0;
    for (i64 start = 1; start < n; start++) {
        i64 x = start, steps = 0;
        while (x != 1) {
            x = x % 2 == 0 ? x / 2 : 3 * x + 1;
            steps++;
        }
        best = std::max(best, steps);
    }
    return best;
}
static i64 fib(i64 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
static i64 sieve(i64 n) {
    vector<char> flags(n, 1);
    i64 count = 0;
    for (i64 i = 2; i < n; i++)
        if (flags[i]) {
            count++;
            for (i64 j = i * i; j < n; j += i) flags[j] = 0;
        }
    return count;
}
static i64 mandelbrot(i64 n) {
    i64 total = 0;
    for (i64 py = 0; py < n; py++)
        for (i64 px = 0; px < n; px++) {
            double cx = 3.0 * px / n - 2.0, cy = 2.0 * py / n - 1.0, x = 0, y = 0;
            i64 k = 0;
            while (k < 100 && x * x + y * y <= 4.0) {
                double t = x * x - y * y + cx;
                y = 2.0 * x * y + cy;
                x = t;
                k++;
            }
            total += k;
        }
    return total;
}
static double matmul(i64 n) {
    vector<vector<double>> a(n, vector<double>(n)), b = a, c = a;
    for (i64 i = 0; i < n; i++)
        for (i64 j = 0; j < n; j++) a[i][j] = i + j, b[i][j] = i - j;
    for (i64 i = 0; i < n; i++)
        for (i64 k = 0; k < n; k++) {
            double v = a[i][k];
            for (i64 j = 0; j < n; j++) c[i][j] += v * b[k][j];
        }
    return c[n / 2][n / 3];
}
static i64 int_dict(i64 n) {
    std::unordered_map<i64, i64> d;
    i64 x = 1, best = 0;
    for (i64 i = 0; i < n; i++) {
        x = (x * 1103515245 + 12345) % 2147483648;
        d[x % 50000]++;
    }
    for (auto &e : d) best = std::max(best, e.second);
    return best;
}
static i64 word_dict(i64 n) {
    vector<string> words;
    for (i64 i = 0; i < n; i++) words.push_back("word" + std::to_string(i % 5000));
    std::unordered_map<string, i64> d;
    for (auto &w : words) d[w]++;
    return (i64)d.size() + d["word7"];
}
static i64 text_scan(i64 n) {
    string s;
    for (i64 i = 0; i < n; i++) s += "banana split 42 ";
    i64 count = 0;
    for (char c : s) count += c == 'a' || (c >= '0' && c <= '9');
    return count;
}
static i64 join_upper(i64 n) {
    vector<string> out;
    for (i64 i = 0; i < n; i++) {
        string s = "item" + std::to_string(i);
        for (char &c : s) c = (char)toupper(c);
        out.push_back(std::move(s));
    }
    string all;
    for (size_t i = 0; i < out.size(); i++) {
        if (i) all += ' ';
        all += out[i];
    }
    return (i64)all.size();
}
static i64 sort_ints(i64 n) {
    vector<i64> xs;
    i64 x = 1;
    for (i64 i = 0; i < n; i++) {
        x = (x * 1103515245 + 12345) % 2147483648;
        xs.push_back(x);
    }
    std::sort(xs.begin(), xs.end());
    return xs[n / 2];
}
static i64 prefix_sum(i64 n) {
    vector<i64> xs(n);
    for (i64 i = 0; i < n; i++) xs[i] = i % 1000;
    for (i64 i = 1; i < n; i++) xs[i] += xs[i - 1];
    return xs[n - 1];
}

template <class F> static void time_it(int argc, char **argv, const char *name, F f) {
    volatile i64 n = 0;
    size_t len = strlen(name);
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], name, len) && argv[i][len] == '=') n = atoll(argv[i] + len + 1);
    double best = 1e300, out = 0;
    for (int r = 0; r < 7; r++) {
        auto t = std::chrono::steady_clock::now();
        out = (double)f(n);
        std::chrono::duration<double, std::milli> d = std::chrono::steady_clock::now() - t;
        best = std::min(best, d.count());
    }
    printf("%s %f %.17g\n", name, best, out);
}
#define T(f) time_it(argc, argv, #f, f)
int main(int argc, char **argv) {
    T(collatz); T(fib); T(sieve); T(mandelbrot); T(matmul); T(int_dict);
    T(word_dict); T(text_scan); T(join_upper); T(sort_ints); T(prefix_sum);
}

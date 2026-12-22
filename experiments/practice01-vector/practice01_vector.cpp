// 练习 1：向量加法与点积（串行 vs OpenMP 并行）
// 编译：g++ -O3 -march=native -fopenmp practice01_vector.cpp -o practice01_vector.exe
// 运行：.\practice01_vector.exe

#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

#ifndef _OPENMP
#error "OpenMP not enabled: compile with -fopenmp"
#endif

static const long long N = 50000000LL; // 5000 万个元素
static const int REPS = 5;             // 重复次数，取最小值

// 计时辅助：先预热一次，再测 reps 次，返回最小耗时（秒）
template <typename F>
double measure(F fn, int reps) {
    fn(); // 预热，不计入
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        double t0 = omp_get_wtime();
        fn();
        double t1 = omp_get_wtime();
        best = std::min(best, t1 - t0);
    }
    return best;
}

int main() {
    printf("OpenMP max threads = %d\n", omp_get_max_threads());

    std::vector<double> a(N), b(N), c_serial(N), c_parallel(N);

    // 初始化：用简单公式，避免 rand() 太慢
    for (long long i = 0; i < N; ++i) {
        a[i] = 1.0 + (i % 100) * 0.001;
        b[i] = 2.0 + (i % 50) * 0.002;
    }

    // ---------- 1. 向量加法 c = a + b ----------
    double t_add_serial = measure([&] {
        for (long long i = 0; i < N; ++i) {
            c_serial[i] = a[i] + b[i];
        }
    }, REPS);

    double t_add_parallel = measure([&] {
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < N; ++i) {
            c_parallel[i] = a[i] + b[i];
        }
    }, REPS);

    // 正确性检查：并行比较两个结果的最大误差
    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err)
    for (long long i = 0; i < N; ++i) {
        double e = std::fabs(c_serial[i] - c_parallel[i]);
        if (e > max_err) max_err = e;
    }

    double add_bytes = 3.0 * N * sizeof(double); // 读 a、读 b、写 c
    printf("\n=== Vector Add: c = a + b (N = %lld) ===\n", N);
    printf("Max abs error : %.3e  (%s)\n", max_err, max_err < 1e-12 ? "OK" : "WRONG");
    printf("Serial time   : %.4f s\n", t_add_serial);
    printf("Parallel time : %.4f s\n", t_add_parallel);
    printf("Speedup       : %.2fx\n", t_add_serial / t_add_parallel);
    printf("Serial BW     : %.1f GB/s\n", add_bytes / t_add_serial / 1e9);
    printf("Parallel BW   : %.1f GB/s\n", add_bytes / t_add_parallel / 1e9);

    // ---------- 2. 点积 sum = a · b ----------
    double dot_serial = 0.0;
    double t_dot_serial = measure([&] {
        double s = 0.0;
        for (long long i = 0; i < N; ++i) {
            s += a[i] * b[i];
        }
        dot_serial = s;
    }, REPS);

    double dot_parallel = 0.0;
    double t_dot_parallel = measure([&] {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (long long i = 0; i < N; ++i) {
            s += a[i] * b[i];
        }
        dot_parallel = s;
    }, REPS);

    double rel_err = std::fabs(dot_serial - dot_parallel) / std::fabs(dot_serial);
    double dot_bytes = 2.0 * N * sizeof(double); // 只读 a、b
    printf("\n=== Dot Product: sum = a . b (N = %lld) ===\n", N);
    printf("Serial result : %.10e\n", dot_serial);
    printf("Parallel result: %.10e\n", dot_parallel);
    printf("Rel error     : %.3e  (%s)\n", rel_err, rel_err < 1e-9 ? "OK" : "WRONG");
    printf("Serial time   : %.4f s\n", t_dot_serial);
    printf("Parallel time : %.4f s\n", t_dot_parallel);
    printf("Speedup       : %.2fx\n", t_dot_serial / t_dot_parallel);
    printf("Serial BW     : %.1f GB/s\n", dot_bytes / t_dot_serial / 1e9);
    printf("Parallel BW   : %.1f GB/s\n", dot_bytes / t_dot_parallel / 1e9);

    return 0;
}

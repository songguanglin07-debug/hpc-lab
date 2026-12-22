// 练习 2：矩阵乘法 C = A * B（朴素 / 并行 / 循环重排 / 分块）
// 编译：g++ -O3 -march=native -fopenmp practice02_matmul.cpp -o practice02_matmul.exe
// 运行：.\practice02_matmul.exe

#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

#ifndef _OPENMP
#error "OpenMP not enabled: compile with -fopenmp"
#endif

static const int N = 1024;     // 矩阵大小 N x N
#ifndef BLOCK
#define BLOCK 32               // 分块大小，可用 -DBLOCK=64 在编译时覆盖
#endif
static const int REPS = 3;     // 每种方法重复次数，取最小

using Matrix = std::vector<double>;

// 行优先存储：元素 (i, j) 的下标
static inline int idx(int i, int j) { return i * N + j; }

// 计时：先预热一次，再测 reps 次，返回最小耗时（秒）
template <typename F>
double measure(F fn, int reps) {
    fn();
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        double t0 = omp_get_wtime();
        fn();
        double t1 = omp_get_wtime();
        best = std::min(best, t1 - t0);
    }
    return best;
}

// 两个矩阵的最大绝对误差
double max_error(const Matrix& X, const Matrix& Y) {
    double e = 0.0;
    #pragma omp parallel for reduction(max:e)
    for (int p = 0; p < N * N; ++p) {
        double d = std::fabs(X[p] - Y[p]);
        if (d > e) e = d;
    }
    return e;
}

// 1. 朴素串行：i-j-k，内层访问 B 是跨行跳着读
void matmul_naive(const Matrix& A, const Matrix& B, Matrix& C) {
    std::fill(C.begin(), C.end(), 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                C[idx(i, j)] += A[idx(i, k)] * B[idx(k, j)];
}

// 2. 朴素并行：并行最外层 i
void matmul_naive_parallel(const Matrix& A, const Matrix& B, Matrix& C) {
    std::fill(C.begin(), C.end(), 0.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                C[idx(i, j)] += A[idx(i, k)] * B[idx(k, j)];
}

// 3. 循环重排串行：i-k-j，内层 j 连续访存，可自动向量化
void matmul_reordered(const Matrix& A, const Matrix& B, Matrix& C) {
    std::fill(C.begin(), C.end(), 0.0);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            double a = A[idx(i, k)];
            for (int j = 0; j < N; ++j)
                C[idx(i, j)] += a * B[idx(k, j)];
        }
}

// 4. 分块串行：i-k-j + 三层分块
void matmul_blocked(const Matrix& A, const Matrix& B, Matrix& C) {
    std::fill(C.begin(), C.end(), 0.0);
    for (int ii = 0; ii < N; ii += BLOCK)
        for (int kk = 0; kk < N; kk += BLOCK)
            for (int jj = 0; jj < N; jj += BLOCK) {
                int i_end = std::min(ii + BLOCK, N);
                int k_end = std::min(kk + BLOCK, N);
                int j_end = std::min(jj + BLOCK, N);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        double a = A[idx(i, k)];
                        for (int j = jj; j < j_end; ++j)
                            C[idx(i, j)] += a * B[idx(k, j)];
                    }
            }
}

// 5. 分块并行：并行最外层 ii
void matmul_blocked_parallel(const Matrix& A, const Matrix& B, Matrix& C) {
    std::fill(C.begin(), C.end(), 0.0);
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < N; ii += BLOCK)
        for (int kk = 0; kk < N; kk += BLOCK)
            for (int jj = 0; jj < N; jj += BLOCK) {
                int i_end = std::min(ii + BLOCK, N);
                int k_end = std::min(kk + BLOCK, N);
                int j_end = std::min(jj + BLOCK, N);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        double a = A[idx(i, k)];
                        for (int j = jj; j < j_end; ++j)
                            C[idx(i, j)] += a * B[idx(k, j)];
                    }
            }
}

int main() {
    printf("OpenMP max threads = %d\n", omp_get_max_threads());

    Matrix A(N * N), B(N * N), C(N * N), C_ref(N * N);
    for (int p = 0; p < N * N; ++p) {
        A[p] = (double)((p * 37) % 101) / 100.0 - 0.5;
        B[p] = (double)((p * 53) % 97) / 100.0 - 0.5;
    }

    // 基准结果：朴素串行
    matmul_naive(A, B, C_ref);

    // 先测朴素串行，后面都用它当加速比的分母
    double t_naive = measure([&] { matmul_naive(A, B, C); }, REPS);

    double gflop = 2.0 * (double)N * N * N / 1e9; // 乘加算 2 次浮点运算

    printf("\n=== Matrix Multiply: C = A * B (N = %d, BLOCK = %d) ===\n", N, BLOCK);
    printf("%-28s %9s %9s %9s %11s\n", "Method", "Time", "Speedup", "GFLOPS", "MaxErr");

    auto report = [&](const char* name, double t, const Matrix& R) {
        double err = max_error(C_ref, R);
        printf("%-28s %8.4f s %8.2fx %9.2f %11.3e\n", name, t, t_naive / t, gflop / t, err);
    };

    report("Naive serial (i-j-k)", t_naive, C);

    double t_naive_par = measure([&] { matmul_naive_parallel(A, B, C); }, REPS);
    report("Naive parallel (i-j-k)", t_naive_par, C);

    double t_reorder = measure([&] { matmul_reordered(A, B, C); }, REPS);
    report("Reordered serial (i-k-j)", t_reorder, C);

    double t_blocked = measure([&] { matmul_blocked(A, B, C); }, REPS);
    report("Blocked serial", t_blocked, C);

    double t_blocked_par = measure([&] { matmul_blocked_parallel(A, B, C); }, REPS);
    report("Blocked parallel", t_blocked_par, C);

    return 0;
}

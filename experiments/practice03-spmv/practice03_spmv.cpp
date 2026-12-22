// 练习 3：稀疏矩阵向量乘 y = A * x（CSR 格式 + OpenMP 调度策略）
// 编译：g++ -O3 -march=native -fopenmp practice03_spmv.cpp -o practice03_spmv.exe
// 运行：.\practice03_spmv.exe

#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

#ifndef _OPENMP
#error "OpenMP not enabled: compile with -fopenmp"
#endif

static const int N = 1000000;   // 矩阵行数和列数
static const int REPS = 5;      // 重复次数，取最小值
#ifndef CHUNK
#define CHUNK 256               // dynamic 调度的块大小，可用 -DCHUNK=64 覆盖
#endif

// CSR 稀疏矩阵格式：
// 第 i 行的非零元在 values/col_idx 的 [row_ptr[i], row_ptr[i+1]) 区间里
struct CSR {
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> values;
};

// 构造一个带“热点行”的稀疏矩阵：
// 前 2% 的行每行 500 个非零元，其余行每行 5 个非零元
CSR build_matrix() {
    CSR A;
    A.row_ptr.resize(N + 1);

    long long total = 0;
    for (int i = 0; i < N; ++i) {
        int len = (i < N / 50) ? 500 : 5;
        A.row_ptr[i] = (int)total;
        total += len;
    }
    A.row_ptr[N] = (int)total;

    A.col_idx.resize(total);
    A.values.resize(total);
    for (int i = 0; i < N; ++i) {
        int len = A.row_ptr[i + 1] - A.row_ptr[i];
        for (int t = 0; t < len; ++t) {
            int p = A.row_ptr[i] + t;
            // 7919 与 1000000 互质，t 变化时列号不重复
            A.col_idx[p] = (int)((i + 1LL + (long long)t * 7919) % N);
            A.values[p] = 1.0 / (1.0 + (t % 7));
        }
    }
    return A;
}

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

double max_error(const std::vector<double>& X, const std::vector<double>& Y) {
    double e = 0.0;
    #pragma omp parallel for reduction(max:e)
    for (int i = 0; i < N; ++i) {
        double d = std::fabs(X[i] - Y[i]);
        if (d > e) e = d;
    }
    return e;
}

// 1. 串行 SpMV
void spmv_serial(const CSR& A, const std::vector<double>& x, std::vector<double>& y) {
    for (int i = 0; i < N; ++i) {
        double sum = 0.0;
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
            sum += A.values[p] * x[A.col_idx[p]];
        }
        y[i] = sum;
    }
}

// 2. 并行 SpMV：static 调度
void spmv_parallel_static(const CSR& A, const std::vector<double>& x, std::vector<double>& y) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double sum = 0.0;
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
            sum += A.values[p] * x[A.col_idx[p]];
        }
        y[i] = sum;
    }
}

// 3. 并行 SpMV：dynamic 调度
void spmv_parallel_dynamic(const CSR& A, const std::vector<double>& x, std::vector<double>& y) {
    #pragma omp parallel for schedule(dynamic, CHUNK)
    for (int i = 0; i < N; ++i) {
        double sum = 0.0;
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p) {
            sum += A.values[p] * x[A.col_idx[p]];
        }
        y[i] = sum;
    }
}

int main() {
    printf("OpenMP max threads = %d\n", omp_get_max_threads());

    CSR A = build_matrix();
    long long nnz = (long long)A.values.size();
    printf("Matrix: N = %d, nnz = %lld, avg nnz/row = %.2f\n",
           N, nnz, (double)nnz / N);

    std::vector<double> x(N), y(N);
    for (int i = 0; i < N; ++i) {
        x[i] = 1.0 + (i % 13) * 0.1;
    }

    // 串行结果作为正确性基准
    spmv_serial(A, x, y);
    std::vector<double> y_ref = y;

    double t_serial = measure([&] { spmv_serial(A, x, y); }, REPS);
    double t_static = measure([&] { spmv_parallel_static(A, x, y); }, REPS);
    double err_static = max_error(y_ref, y);
    double t_dynamic = measure([&] { spmv_parallel_dynamic(A, x, y); }, REPS);
    double err_dynamic = max_error(y_ref, y);

    // 最小理论内存流量：A 的 values+col_idx、row_ptr、x 读一次、y 写一次
    double bytes = (double)nnz * (sizeof(double) + sizeof(int))
                 + (double)(N + 1) * sizeof(int)
                 + 2.0 * N * sizeof(double);
    double gflop = 2.0 * (double)nnz / 1e9; // 每个非零元 1 次乘 + 1 次加

    printf("\n=== Sparse Matrix-Vector: y = A * x (CSR) ===\n");
    printf("%-28s %9s %9s %9s %12s %11s\n",
           "Method", "Time", "Speedup", "GFLOPS", "EffBW(GB/s)", "MaxErr");

    auto report = [&](const char* name, double t, double err) {
        printf("%-28s %8.4f s %8.2fx %9.2f %12.1f %11.3e\n",
               name, t, t_serial / t, gflop / t, bytes / t / 1e9, err);
    };

    report("Serial", t_serial, 0.0);
    report("Parallel static", t_static, err_static);
    char dyn_name[64];
    snprintf(dyn_name, sizeof(dyn_name), "Parallel dynamic (%d)", CHUNK);
    report(dyn_name, t_dynamic, err_dynamic);

    return 0;
}

// 矩阵乘法优化阶梯：C = A * B，A/B/C 均为 N x N 的 double 矩阵（行主序）
//
// 五个版本，逐步优化：
//   1. naive_ijk    朴素三重循环 ijk：内层访问 B 的一列，步长为 N，缓存极不友好
//   2. ikj          循环重排 ikj：内层顺序访问 B 和 C 的一行，缓存友好
//   3. tiling       缓存分块：在 ikj 基础上分块，让子块留在 L1/L2 缓存里复用
//   4. openmp_ikj   OpenMP 并行 ikj：按行分给多个线程
//   5. openmp_tiling OpenMP + 分块：并行与缓存优化叠加
//
// 每个版本都与朴素版结果做正确性校验（最大相对误差），
// 计时取多次运行的最小值，输出耗时、GFLOPS 和相对朴素版的加速比。
//
// 用法：./matmul [N] [重复次数]，默认 N=1024，重复 3 次取最小。

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define BLOCK 64  // 分块边长：64x64 个 double = 32KB，正好放进典型 L1 数据缓存量级

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// 版本 1：朴素 ijk。内层 k 循环里 B[k*N+j] 每次跳一整行，
// 几乎每次访问都要从内存/远层缓存取数 —— 典型的内存带宽瓶颈。
static void matmul_naive_ijk(const double *A, const double *B, double *C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

// 版本 2：循环重排 ikj。把 A[i][k] 提到内层外，
// 内层 j 顺序扫 B 的第 k 行和 C 的第 i 行，连续访问、预取友好，
// 编译器也更容易自动向量化。
static void matmul_ikj(const double *A, const double *B, double *C, int N) {
    memset(C, 0, (size_t)N * N * sizeof(double));
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            double aik = A[i * N + k];
            const double *Brow = B + (size_t)k * N;
            double *Crow = C + (size_t)i * N;
            for (int j = 0; j < N; j++)
                Crow[j] += aik * Brow[j];
        }
}

// 版本 3：缓存分块（tiling）。把矩阵切成 BLOCK x BLOCK 的子块，
// 子块乘完再换下一块，A/B 子块在缓存里被反复复用，
// 大幅减少去主存取数的次数 —— 提高运算强度（Roofline 里的横轴）。
static void matmul_tiling(const double *A, const double *B, double *C, int N) {
    memset(C, 0, (size_t)N * N * sizeof(double));
    for (int ii = 0; ii < N; ii += BLOCK)
        for (int kk = 0; kk < N; kk += BLOCK)
            for (int jj = 0; jj < N; jj += BLOCK) {
                int imax = ii + BLOCK < N ? ii + BLOCK : N;
                int kmax = kk + BLOCK < N ? kk + BLOCK : N;
                int jmax = jj + BLOCK < N ? jj + BLOCK : N;
                for (int i = ii; i < imax; i++)
                    for (int k = kk; k < kmax; k++) {
                        double aik = A[i * N + k];
                        const double *Brow = B + (size_t)k * N;
                        double *Crow = C + (size_t)i * N;
                        for (int j = jj; j < jmax; j++)
                            Crow[j] += aik * Brow[j];
                    }
            }
}

// 版本 4：OpenMP 并行 ikj。每个线程负责若干行，行间无依赖、无需同步。
// 加速上限受 Amdahl 定律约束：串行部分（初始化、校验等）不随线程数变快。
static void matmul_openmp_ikj(const double *A, const double *B, double *C, int N) {
    memset(C, 0, (size_t)N * N * sizeof(double));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            double aik = A[i * N + k];
            const double *Brow = B + (size_t)k * N;
            double *Crow = C + (size_t)i * N;
            for (int j = 0; j < N; j++)
                Crow[j] += aik * Brow[j];
        }
}

// 版本 5：OpenMP + 分块。按行块并行，块内做 tiling，
// 每个线程的子块尽量留在自己的 L1/L2 缓存里。
static void matmul_openmp_tiling(const double *A, const double *B, double *C, int N) {
    memset(C, 0, (size_t)N * N * sizeof(double));
#pragma omp parallel for schedule(static)
    for (int ii = 0; ii < N; ii += BLOCK) {
        int imax = ii + BLOCK < N ? ii + BLOCK : N;
        for (int kk = 0; kk < N; kk += BLOCK)
            for (int jj = 0; jj < N; jj += BLOCK) {
                int kmax = kk + BLOCK < N ? kk + BLOCK : N;
                int jmax = jj + BLOCK < N ? jj + BLOCK : N;
                for (int i = ii; i < imax; i++)
                    for (int k = kk; k < kmax; k++) {
                        double aik = A[i * N + k];
                        const double *Brow = B + (size_t)k * N;
                        double *Crow = C + (size_t)i * N;
                        for (int j = jj; j < jmax; j++)
                            Crow[j] += aik * Brow[j];
                    }
            }
    }
}

typedef void (*matmul_fn)(const double *, const double *, double *, int);

struct version {
    const char *name;
    matmul_fn fn;
};

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 1024;
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    if (N <= 0 || reps <= 0) {
        fprintf(stderr, "用法: %s [N] [重复次数]\n", argv[0]);
        return 1;
    }

    size_t bytes = (size_t)N * N * sizeof(double);
    double *A = aligned_alloc(64, bytes);
    double *B = aligned_alloc(64, bytes);
    double *C = aligned_alloc(64, bytes);
    double *Cref = aligned_alloc(64, bytes);
    if (!A || !B || !C || !Cref) {
        fprintf(stderr, "内存分配失败\n");
        return 1;
    }

    // 确定性伪随机初始化，保证每次运行数据一致、结果可复现
    srand(42);
    for (size_t i = 0; i < (size_t)N * N; i++) {
        A[i] = (double)rand() / RAND_MAX - 0.5;
        B[i] = (double)rand() / RAND_MAX - 0.5;
    }

    struct version versions[] = {
        {"naive_ijk", matmul_naive_ijk},
        {"ikj", matmul_ikj},
        {"tiling", matmul_tiling},
        {"openmp_ikj", matmul_openmp_ikj},
        {"openmp_tiling", matmul_openmp_tiling},
    };
    int nver = sizeof(versions) / sizeof(versions[0]);

    printf("N=%d, reps=%d, OpenMP 线程数=%d\n", N, reps, omp_get_max_threads());
    printf("%-16s %10s %10s %10s %14s\n", "version", "time_s", "GFLOPS", "speedup", "max_rel_err");

    double flops = 2.0 * (double)N * N * N;  // 每个输出元素 N 次乘加 = 2N FLOPs
    double t_naive = 0.0;

    for (int v = 0; v < nver; v++) {
        double best = 1e100;
        for (int r = 0; r < reps; r++) {
            double t0 = now_sec();
            versions[v].fn(A, B, C, N);
            double dt = now_sec() - t0;
            if (dt < best) best = dt;
        }
        if (v == 0) {
            t_naive = best;
            memcpy(Cref, C, bytes);  // 朴素版结果作正确性基准
        }
        // 正确性校验：与朴素版逐元素比最大相对误差
        double max_err = 0.0;
        for (size_t i = 0; i < (size_t)N * N; i++) {
            double denom = fabs(Cref[i]) > 1e-12 ? fabs(Cref[i]) : 1e-12;
            double err = fabs(C[i] - Cref[i]) / denom;
            if (err > max_err) max_err = err;
        }
        printf("%-16s %10.4f %10.2f %9.2fx %14.3e\n",
               versions[v].name, best, flops / best / 1e9, t_naive / best, max_err);
        if (max_err > 1e-9) {
            fprintf(stderr, "警告: %s 结果与朴素版不一致!\n", versions[v].name);
            return 1;
        }
    }

    free(A); free(B); free(C); free(Cref);
    return 0;
}

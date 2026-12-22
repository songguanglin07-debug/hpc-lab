# Practice 02：矩阵乘法优化阶梯（朴素 / 重排 / 分块 / 并行）

这是我在自己电脑上完成的高性能计算练习，代码原样收录。
与仓库中实验 01（虚拟机上做的同类实验）对照看，能看到同一优化在不同机器上的量级差异。

## 实验目的

矩阵乘法 C = A × B 是 HPC 最经典的优化案例：运算强度高（N=1024 时约 85 FLOP/字节），
理论上是 compute-bound，但朴素写法会被访存方式拖垮。
本实验一步步验证三件套：**循环重排 → 缓存分块 → OpenMP 并行**。

## 方法

- 规模：N = 1024，`double`，行优先存储；每种方法预热 1 次、重复 3 次取最小耗时，
  结果与朴素串行版比对最大误差。
- 五种方法：
  1. 朴素串行 i-j-k：内层 k 访问 B 的一列，跨行跳读，缓存完全失效；
  2. 朴素并行 i-j-k：只并行最外层，访存问题不变；
  3. 循环重排 i-k-j：内层 j 连续访问 B 的一行和 C 的一行，可自动向量化；
  4. 分块串行：i-k-j + 三层分块（BLOCK 默认 32，可编译时 `-DBLOCK=64` 覆盖）；
  5. 分块并行：并行最外层分块循环。

## 实测结果（我的电脑）

环境：Windows，16 核 32 线程，MSYS2 g++ `-O3 -march=native -fopenmp`。
以下为实测约数。

| 方法 | 耗时 | GFLOPS |
|------|------|--------|
| 朴素串行 i-j-k | 约 3.876 s | 约 0.55 |
| 重排串行 i-k-j | 约 0.09 s 级 | 约 24 级 |
| 分块串行 BLOCK=32 | 约 0.139 s | — |
| 分块并行 BLOCK=32 | 约 0.010 s | 约 214.75 |

还对比了 BLOCK=64 / 128：分块并行反而变慢（块太大装不进 L1/L2 缓存，
且并行任务数变少）。

## 结论

1. **先修访存，再谈并行。** 只把循环顺序从 i-j-k 改成 i-k-j，
   串行就快了几十倍——朴素版内层每读一个 B 元素就跳一整行，
   一条 64 字节 cache line 只用上 8 字节；重排后连续访问，缓存、预取、向量化一起生效。
2. **分块要适配缓存层级。** BLOCK=32 时 A、B、C 三个块约 24 KB，
   能留在 L1/L2 里反复用；块开太大反而溢出、变慢，所以要实测扫参数，不能拍脑袋。
3. **访存修好后才轮到算力。** 分块并行做到约 214 GFLOPS，
   这时瓶颈转到 FMA 吞吐和向量宽度（AVX-512 一条指令算 8 个 double），
   进入 Roofline 的 compute-bound 区域，优化手段也随之换成向量化和指令级并行。

## 如何运行

Linux / WSL：

```bash
make run
make clean && make BLOCK=64 && ./practice02_matmul   # 扫分块大小
OMP_NUM_THREADS=16 ./practice02_matmul                # 改线程数
```

Windows PowerShell（MSYS2 g++ 在 PATH 中）：

```powershell
g++ -O3 -march=native -fopenmp practice02_matmul.cpp -o practice02_matmul.exe
.\practice02_matmul.exe
g++ -O3 -march=native -fopenmp -DBLOCK=64 practice02_matmul.cpp -o practice02_b64.exe
.\practice02_b64.exe
```

> 已在 Linux 上验证可编译运行（结果因机器而异，上表为我的电脑实测）。

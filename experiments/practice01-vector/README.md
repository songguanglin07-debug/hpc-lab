# Practice 01：向量加法与点积（串行 vs OpenMP 并行）

这是我在自己电脑上完成的高性能计算练习，代码原样收录。

## 实验目的

理解最基础的并行算子为什么快不起来：向量加法和点积的运算强度都很低，
性能上限由**内存带宽**决定，而不是 CPU 算力（Roofline 模型中的 memory-bound 区域）。
同时练习 OpenMP 的 `parallel for` 和 `reduction`，以及正确的测速方法
（预热 + 多次重复取最小值 + 正确性校验）。

## 方法

- 数据规模：N = 50,000,000 个 `double`（每个数组 400 MB，远超缓存，测的是内存带宽）。
- 向量加法 `c = a + b`：串行 vs `parallel for schedule(static)`，
  内存流量按读 a、读 b、写 c 计算（3 × N × 8 字节）。
- 点积 `sum = a · b`：串行 vs `parallel for reduction(+:sum)`，
  内存流量按读 a、读 b 计算（2 × N × 8 字节）。
- 每种方法预热 1 次、重复 5 次取最小耗时；并行结果与串行结果比对误差。

## 实测结果（我的电脑）

环境：Windows，16 核 32 线程，MSYS2 g++ `-O3 -march=native -fopenmp`。
以下为实测约数。

| 算子 | 串行 | 并行 | 加速比 | 并行带宽 |
|------|------|------|--------|----------|
| 向量加法 c = a + b | 约 0.045 s | 约 0.033 s | 约 1.3x | 约 36.4 GB/s |
| 点积 sum = a · b | 约 0.046 s | 约 0.015–0.016 s | 约 3.0–3.1x | 约 53.3 GB/s |

另外对比了 16 / 32 / 64 / 128 线程：超过物理核数后基本不再变快，
64、128 线程甚至略慢。

## 结论

1. **瓶颈在内存，不在计算。** 每个元素只做 1 次加法却要搬 24 字节，
   运算强度极低，单核就已经能吃掉大部分内存带宽，加线程收益很小。
   点积只读不写、流量更少，所以加速比（约 3x）明显好于向量加法（约 1.3x）。
2. **线程不是越多越好。** 物理核 16 个、逻辑线程 32 个，
   超过之后是超线程共享执行单元和过订阅（oversubscription）带来的调度开销，
   带宽又早已饱和——这正是 Amdahl 定律和带宽上限共同决定的天花板。
3. 测速要预热、取最小值、校验正确性，否则测到的多半是噪声和错误结果。

## 如何运行

Linux / WSL：

```bash
make run
# 改线程数对比：
OMP_NUM_THREADS=16 ./practice01_vector
OMP_NUM_THREADS=64 ./practice01_vector
```

Windows PowerShell（MSYS2 g++ 在 PATH 中）：

```powershell
g++ -O3 -march=native -fopenmp practice01_vector.cpp -o practice01_vector.exe
.\practice01_vector.exe
$env:OMP_NUM_THREADS=16; .\practice01_vector.exe
Remove-Item Env:OMP_NUM_THREADS
```

> 已在 Linux 上验证可编译运行（结果因机器而异，上表为我的电脑实测）。

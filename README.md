# HPC Lab

我的高性能计算（HPC）学习实验室：把每天学的概念变成**能编译、能运行、能测速**的代码实验，并记录真实数据和结论。

> 原则：不只看文章。每个主题都要有一个可复现的实验——先测出瓶颈在哪，再谈优化。

## 实验目录

| # | 实验 | 主题 | 状态 |
|---|------|------|------|
| 01 | [矩阵乘法优化阶梯](experiments/01-matmul/) | 缓存友好访问、循环重排、分块、OpenMP 并行 | ✅ 已完成 |
| P1 | [Practice 01：向量加法与点积](experiments/practice01-vector/) | 内存带宽瓶颈、Roofline、线程数与过订阅 | ✅ 已完成（我的电脑实测） |
| P2 | [Practice 02：矩阵乘法](experiments/practice02-matmul/) | 循环重排、分块、OpenMP 并行，约 214 GFLOPS | ✅ 已完成（我的电脑实测） |
| P3 | [Practice 03：稀疏矩阵 SpMV](experiments/practice03-spmv/) | CSR 格式、static vs dynamic 调度、负载均衡 | ✅ 已完成（我的电脑实测） |
| 02 | OpenMP 并行模式 | 归约、临界区、负载均衡、假共享 | 📝 计划中 |
| 03 | MPI 点对点与集合通信 | 进程间通信、延迟与带宽 | 📝 计划中 |
| 04 | CUDA 入门 | GPU 线程模型、合并访存、共享内存 | 📝 计划中 |
| 05 | 性能分析工具 | perf、Roofline 实测、火焰图 | 📝 计划中 |

其中 Practice 01–03 是我在自己电脑（16 核 32 线程 Windows）上亲手完成的练习，
代码原样收录，各实验 README 中的数据为我的机器实测；
实验 01 是在云端虚拟机上做的对照实验。

## 实验 01 结论速览

矩阵乘法（N=512，double，4 线程）从朴素版到 OpenMP+分块版，**加速约 99 倍**（0.19 → 19.2 GFLOPS）。
最大的单步收益不是加线程，而是把循环顺序从 `ijk` 改成 `ikj`（约 64 倍）——
朴素版内层按列访问矩阵 B，每次都跳一整行，完全被内存带宽卡住（Roofline 模型里的内存瓶颈区）；
改成按行顺序访问后，缓存和预取开始工作，瓶颈才轮到计算本身。
加 4 个线程只再快约 1.3–1.8 倍，远不到 4 倍——带宽饱和与串行部分共同决定了上限（Amdahl 定律）。

详细数据和分析见 [experiments/01-matmul/README.md](experiments/01-matmul/README.md)。

## 如何运行

需要 gcc（支持 OpenMP）和 make；画图需要 python3 + matplotlib。
在自己的 Windows 电脑上跑，见 [Windows 快速开始](docs/windows-quickstart.md)（WSL2 安装到动手改实验）。

```bash
cd experiments/01-matmul
make test   # 小规模冒烟测试（N=128，先验证正确性）
make run    # 默认规模 N=1024
./matmul 512 5   # 自定义规模与重复次数
```

## 学习路线

与每日学习主题对应，循序渐进：

1. **并行模型与性能模型**：Roofline、Amdahl 定律（已用实验 01 验证）
2. **OpenMP**：共享内存并行、调度策略、假共享
3. **MPI**：分布式内存、集合通信、弱/强扩展性
4. **CUDA/GPU**：线程层次、内存层次、合并访存
5. **性能分析**：perf、VTune 思路、Roofline 实测
6. **体系结构**：缓存层次、NUMA、互连网络
7. **数值方法与 AI×HPC**：稀疏矩阵、混合精度、分布式训练基础

长期目标：为 [Google Summer of Code 2027](https://developers.google.com/open-source/gsoc/timeline) 做准备，
并逐步给真实开源 HPC 项目（如 Kokkos）贡献代码。

## 参考资料

- [LLNL HPC Tutorials](https://hpc-tutorials.llnl.gov/)
- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009
- [UT Austin: Programming for High Performance](https://www.cs.utexas.edu/~rvdg/laff/LAFF-On-PfHP/)

## License

MIT，见 [LICENSE](LICENSE)。

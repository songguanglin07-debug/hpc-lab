# Practice 03：稀疏矩阵向量乘 SpMV（CSR + OpenMP 调度策略）

这是我在自己电脑上完成的高性能计算练习，代码原样收录。

## 实验目的

真实科学计算里矩阵大多是稀疏的。SpMV（y = A × x）是迭代求解器的核心算子，
但它既 memory-bound 又访存不规则。本实验用 CSR 格式存储，
重点对比 OpenMP 两种调度策略在**负载不均衡**时的表现。

## 方法

- 矩阵：N = 1,000,000 行，非零元 nnz 约 14,900,000，平均每行约 14.90 个。
- 故意构造负载不均衡：前 2% 的行是「热点行」，每行 500 个非零元；
  其余行每行只有 5 个。也就是说极少数行占了大部分工作量。
- CSR 格式：`row_ptr` 记录每行非零元在 `values` / `col_idx` 中的区间。
- 三种方法：串行、`schedule(static)`（把行平均切给各线程）、
  `schedule(dynamic, 256)`（线程做完一块再领下一块，CHUNK 可编译时覆盖）。
- 每种方法预热 1 次、重复 5 次取最小耗时，与串行结果比对误差；
  报告加速比、GFLOPS 和按最小理论流量算的有效带宽。

## 实测结果（我的电脑）

环境：Windows，16 核 32 线程，MSYS2 g++ `-O3 -march=native -fopenmp`。
以下为实测约数。

| 方法 | 加速比（约） |
|------|--------------|
| 串行 | 1.00x（基准，约 0.018 s 级） |
| 并行 static | 约 1.09x |
| 并行 dynamic (256) | 约 3.04x |

## 结论

1. **static 调度被热点行拖死。** 它把行号平均切分，
   前 2% 的热点行全落在最前面几个线程手里，其余线程早早闲置，
   总时间由最慢的线程决定——加速比只有约 1.09x，几乎等于没并行。
2. **dynamic 调度靠抢任务均衡负载。** 线程做完一块再领下一块，
   热点行被分散到所有线程，加速比约 3.04x。
   代价是调度开销，所以 CHUNK 不能太小，要实测权衡。
3. **SpMV 本质仍是 memory-bound 且不规则。**
   每个非零元只做 1 次乘加，却要读 value、col_idx 并随机访问 x，
   运算强度低、缓存利用差；调度修好之后，带宽和随机访存就是下一个天花板。
   这也是为什么 SpMV 是 HPC 里出了名的难优化算子。

## 如何运行

Linux / WSL：

```bash
make run
make clean && make CHUNK=64 && ./practice03_spmv   # 扫 dynamic 块大小
OMP_NUM_THREADS=16 ./practice03_spmv
```

Windows PowerShell（MSYS2 g++ 在 PATH 中）：

```powershell
g++ -O3 -march=native -fopenmp practice03_spmv.cpp -o practice03_spmv.exe
.\practice03_spmv.exe
g++ -O3 -march=native -fopenmp -DCHUNK=64 practice03_spmv.cpp -o practice03_c64.exe
.\practice03_c64.exe
```

> 已在 Linux 上验证可编译运行（结果因机器而异，上表为我的电脑实测）。

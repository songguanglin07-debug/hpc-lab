# 在自己的 Windows 电脑上做实验

最省事的办法是用 WSL2（Windows 自带的 Linux 环境），装一次，以后所有实验都能跑。

## 第一步：装 WSL2（只需一次）

1. 在 Windows 开始菜单搜索 **PowerShell**，右键选择「以管理员身份运行」。
2. 输入下面这行，按回车：

   ```powershell
   wsl --install
   ```

3. 装完重启电脑。重启后会自动打开 Ubuntu 窗口，让你设置一个 Linux 用户名和密码（这个密码只用于 WSL 内部，自己记住即可，不要发给任何人）。
4. 在 Ubuntu 窗口里装编译工具：

   ```bash
   sudo apt update
   sudo apt install -y gcc make git python3 python3-matplotlib
   ```

## 第二步：下载实验仓库

```bash
git clone https://github.com/songguanglin07-debug/hpc-lab.git
cd hpc-lab/experiments/01-matmul
```

## 第三步：跑第一个实验

```bash
make test      # 小规模先验证正确性（N=128）
make run       # 默认规模 N=1024
./matmul 512 5 # 自己改规模：矩阵 512x512，重复 5 次取最快
```

输出里每一行是一个版本：耗时、GFLOPS（每秒十亿次浮点运算）、相对朴素版的加速比。
先看每个版本后面的校验是否通过，再看速度。

## 第四步：自己动手改（这才是实验）

每次只改一个变量，改之前先猜结果，跑完看猜得对不对：

1. **改线程数**：看 OpenMP 版随线程数怎么变，什么时候不再变快（Amdahl 定律）。
   ```bash
   OMP_NUM_THREADS=1 ./matmul 1024 3
   OMP_NUM_THREADS=2 ./matmul 1024 3
   OMP_NUM_THREADS=4 ./matmul 1024 3
   OMP_NUM_THREADS=8 ./matmul 1024 3
   ```
2. **改矩阵规模**：`./matmul 256 5`、`./matmul 2048 3`，观察朴素版和 ikj 版的差距随规模怎么变（缓存装不下时会发生什么）。
3. **改分块大小**：打开 `matmul.c`，找到 tiling 相关的块大小常量，改成 16 / 32 / 64 / 128 分别跑，看哪个最快，想想和你的 CPU 缓存大小有什么关系。
4. **去掉优化编译**：`make clean && make CFLAGS="-O0 -fopenmp" && ./matmul 512 3`，感受编译器优化值多少钱。

## 记录结果

把你的机器型号、命令和输出记下来（截图或复制文本），发给 Muse 就能一起分析：
为什么你的电脑上加速比和仓库 README 里的不一样、瓶颈在哪、下一步优化什么。

## 常见问题

- **`gcc: command not found`**：第二步的 apt 安装没成功，重新跑一遍安装命令。
- **跑得很慢/风扇狂转**：正常，矩阵乘法是重活。先用小规模（256/512）练手。
- **不想装 WSL**：也可以装 [MSYS2](https://www.msys2.org/) 后用里面的 gcc，命令基本一样；但后续 MPI/CUDA 实验在 WSL 里更顺，建议直接 WSL。

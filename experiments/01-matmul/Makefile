CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra
LDLIBS  := -lm

matmul: matmul.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

# 默认规模 N=1024，重复 3 次取最小耗时
run: matmul
	./matmul 1024 3

# 小规模快速冒烟测试（先验证正确性再跑大矩阵）
test: matmul
	./matmul 128 1

clean:
	rm -f matmul

.PHONY: run test clean

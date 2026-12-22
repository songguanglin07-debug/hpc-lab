CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -Wall -Wextra
BLOCK    ?= 32

practice02_matmul: practice02_matmul.cpp
	$(CXX) $(CXXFLAGS) -DBLOCK=$(BLOCK) -o $@ $<

run: practice02_matmul
	./practice02_matmul

clean:
	rm -f practice02_matmul practice02_matmul.exe

.PHONY: run clean

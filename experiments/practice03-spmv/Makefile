CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -Wall -Wextra
CHUNK    ?= 256

practice03_spmv: practice03_spmv.cpp
	$(CXX) $(CXXFLAGS) -DCHUNK=$(CHUNK) -o $@ $<

run: practice03_spmv
	./practice03_spmv

clean:
	rm -f practice03_spmv practice03_spmv.exe

.PHONY: run clean

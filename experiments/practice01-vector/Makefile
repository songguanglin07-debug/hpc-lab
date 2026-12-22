CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -Wall -Wextra

practice01_vector: practice01_vector.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

run: practice01_vector
	./practice01_vector

clean:
	rm -f practice01_vector practice01_vector.exe

.PHONY: run clean

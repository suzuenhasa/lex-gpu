NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: lex_gpu

lex_gpu: lex_gpu.cu
	$(NVCC) $(CXXFLAGS) lex_gpu.cu -o lex_gpu

clean:
	rm -f lex_gpu *.bin

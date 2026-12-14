NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: lex-gpu

lex-gpu: lex_gpu.cu
	$(NVCC) $(CXXFLAGS) lex_gpu.cu -o lex-gpu

clean:
	rm -f lex-gpu *.bin

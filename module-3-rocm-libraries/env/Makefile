# Module 3 — rocBLAS linear-algebra lab
# Build the GEMM / GEMV / GER / strided-batched example.
#
#   make        build
#   make run    build and run
#   make clean  remove the binary

HIPCC      ?= hipcc
HIPFLAGS   ?= -O2 -std=c++17
ROCM_PATH  ?= /opt/rocm
TARGET     := gemm_operations

.PHONY: all run clean

all: $(TARGET)

$(TARGET): src/gemm_operations.cpp
	$(HIPCC) $(HIPFLAGS) -I$(ROCM_PATH)/include $< -o $@ -L$(ROCM_PATH)/lib -lrocblas

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET)

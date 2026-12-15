# Module 3 — Labs

HIPCC      ?= hipcc
HIPFLAGS   ?= -O2 -std=c++17
ROCM_PATH  ?= /opt/rocm
TARGET     := lab3_gemm

.PHONY: all run clean

all: $(TARGET)

$(TARGET): lab3_gemm.cpp
	$(HIPCC) $(HIPFLAGS) -I$(ROCM_PATH)/include $< -o $@ -L$(ROCM_PATH)/lib -lrocblas

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET)

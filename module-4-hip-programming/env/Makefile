HIPCC    := hipcc
HIPFLAGS := -O3

TARGETS := vector_add saxpy transpose

.PHONY: all run clean gemm

all: $(TARGETS)

vector_add: src/vector_add.hip
	$(HIPCC) $(HIPFLAGS) $< -o $@

saxpy: src/saxpy.hip
	$(HIPCC) $(HIPFLAGS) $< -o $@

transpose: src/transpose.hip
	$(HIPCC) $(HIPFLAGS) $< -o $@

gemm:
	@if [ -f src/gemm.hip ]; then \
		$(HIPCC) $(HIPFLAGS) src/gemm.hip -o gemm; \
	else \
		echo "src/gemm.hip not found; skipping optional gemm target."; \
	fi

run: all
	./vector_add
	./saxpy
	./transpose

clean:
	rm -f $(TARGETS) gemm

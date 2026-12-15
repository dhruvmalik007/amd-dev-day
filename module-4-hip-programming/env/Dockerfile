FROM rocm/dev-ubuntu-24.04:latest

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        make \
        python3 \
        python3-pip && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

CMD ["bash"]

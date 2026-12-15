#!/usr/bin/env bash
# setup-local-tooling.sh
# Sets up a local Python/Jupyter environment so you can open, read, and edit
# the ROCm Certified Associate notebooks (and run pure-Python cells).
#
# This does NOT install ROCm — it cannot on macOS. GPU work runs in the
# AMD Instinct Developer Cloud (see pre-requirements.md, Path A).
#
# Usage: bash scripts/setup-local-tooling.sh
#        WITH_PYTORCH=0 bash scripts/setup-local-tooling.sh   # skip torch (smaller/faster)

set -euo pipefail

WITH_PYTORCH="${WITH_PYTORCH:-1}"
VENV_DIR="${VENV_DIR:-.venv}"

info() { printf '\033[34m·\033[0m %s\n' "$1"; }
ok()   { printf '\033[32m✓\033[0m %s\n' "$1"; }
warn() { printf '\033[33m!\033[0m %s\n' "$1"; }

# ---- 1. pick a package runner -------------------------------------------------
if command -v uv >/dev/null 2>&1; then
  RUNNER="uv"
  ok "using uv ($(uv --version))"
elif command -v python3 >/dev/null 2>&1; then
  RUNNER="python3"
  warn "uv not found — falling back to python3 -m venv (install uv for speed: brew install uv)"
else
  echo "Neither uv nor python3 found. Install Python 3 first (https://brew.sh: brew install python)." >&2
  exit 1
fi

# ---- 2. create / reuse the venv ----------------------------------------------
if [ -d "$VENV_DIR" ]; then
  ok "reusing existing venv at $VENV_DIR"
elif [ "$RUNNER" = "uv" ]; then
  info "creating venv at $VENV_DIR"
  uv venv "$VENV_DIR"
else
  info "creating venv at $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
ok "activated $VIRTUAL_ENV"

# ---- 3. install packages ------------------------------------------------------
PKGS=(jupyterlab notebook ipykernel numpy matplotlib pandas ipywidgets)
if [ "$WITH_PYTORCH" = "1" ]; then
  PKGS+=(torch)
  warn "installing torch (CPU wheel on macOS) — this is large; set WITH_PYTORCH=0 to skip"
fi

info "installing: ${PKGS[*]}"
if [ "$RUNNER" = "uv" ]; then
  uv pip install "${PKGS[@]}"
else
  python -m pip install --upgrade pip >/dev/null
  python -m pip install "${PKGS[@]}"
fi
ok "packages installed"

# ---- 4. register the kernel ---------------------------------------------------
python -m ipykernel install --user --name amd-rocm --display-name "Python (AMD ROCm prep)" >/dev/null
ok "registered Jupyter kernel 'Python (AMD ROCm prep)'"

# ---- 5. notes + next steps ----------------------------------------------------
mkdir -p notebooks
cat > notebooks/README.md <<'EOF'
# Notebooks

Drop the ROCm Certified Associate notebooks here, then run:

    source ../.venv/bin/activate
    jupyter lab

- Pure-Python cells run locally.
- Cells that call `torch`, HIP, or `rocm-smi` must run on an AMD GPU host:
  use the AMD Instinct Developer Cloud (https://devcloud.amd.com/) or a
  Linux + AMD GPU machine. See ../pre-requirements.md.
EOF
ok "created notebooks/README.md"

cat <<EOF

$(printf '\033[1mDone.\033[0m') Next steps:

  source $VENV_DIR/bin/activate
  jupyter lab

Then open the ROCm Associate notebooks. Remember:
  - Module 1–5 GPU cells need a ROCm host  ->  https://devcloud.amd.com/
  - Create your AMD AI Developer Program account: https://developer.amd.com/ai-developer-program/

EOF

#!/usr/bin/env bash
# check-environment.sh
# Reports whether this machine can follow the ROCm Certified Associate labs
# locally, and which setup path to use.
#
# Usage: bash scripts/check-environment.sh
# Exit code: 0 always (it's a report, not a gate).

set -u

# ---------- pretty output ----------
if [ -t 1 ]; then
  BOLD="$(printf '\033[1m')"; DIM="$(printf '\033[2m')"
  RED="$(printf '\033[31m')"; GREEN="$(printf '\033[32m')"
  YELLOW="$(printf '\033[33m')"; BLUE="$(printf '\033[34m')"
  RESET="$(printf '\033[0m')"
else
  BOLD=""; DIM=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; RESET=""
fi

ok()   { printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$1"; }
no()   { printf '  %s✗%s %s\n' "$RED"   "$RESET" "$1"; }
warn() { printf '  %s!%s %s\n' "$YELLOW" "$RESET" "$1"; }
info() { printf '  %s·%s %s\n' "$BLUE"  "$RESET" "$1"; }
hr()   { printf '%s\n' "------------------------------------------------------------"; }

have() { command -v "$1" >/dev/null 2>&1; }

printf '\n%sAMD ROCm — environment readiness check%s\n' "$BOLD" "$RESET"
hr

# ---------- host ----------
OS="$(uname -s)"
ARCH="$(uname -m)"
printf '%sHost%s\n' "$BOLD" "$RESET"
info "OS:   $OS"
info "Arch: $ARCH"
if [ "$OS" = "Darwin" ]; then
  [ -n "${SW_VERS:-}" ] || true
  if have sw_vers; then info "macOS: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"; fi
  if [ "$ARCH" = "arm64" ]; then info "CPU:  $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"; fi
fi

IS_LINUX=0
IS_MAC=0
[ "$OS" = "Linux" ]  && IS_LINUX=1
[ "$OS" = "Darwin" ] && IS_MAC=1

# ---------- AMD GPU presence ----------
printf '\n%sAMD GPU / device nodes%s\n' "$BOLD" "$RESET"
GPU_FOUND=0
if [ "$IS_LINUX" = 1 ]; then
  if [ -e /dev/kfd ]; then ok "/dev/kfd present"; GPU_FOUND=1; else no "/dev/kfd missing (no ROCm compute device)"; fi
  if [ -d /dev/dri ]; then
    ok "/dev/dri present: $(ls /dev/dri 2>/dev/null | tr '\n' ' ')"
  else
    no "/dev/dri missing"
  fi
elif [ "$IS_MAC" = 1 ]; then
  warn "macOS: ROCm is not supported and there is no GPU passthrough to Docker."
  info "The AMD GPU must be remote (cloud) — see Path A."
else
  warn "Unrecognised OS for ROCm."
fi

# ---------- ROCm toolchain ----------
printf '\n%sROCm toolchain%s\n' "$BOLD" "$RESET"
if have rocm-smi; then
  ok "rocm-smi found"
  rocm-smi --showproductname 2>/dev/null | sed 's/^/      /' | head -n 8
else
  no "rocm-smi not found"
fi
if have rocminfo; then
  ok "rocminfo found ($(rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-z]*' || echo 'no gfx target detected'))"
else
  no "rocminfo not found"
fi
if have hipcc; then ok "hipcc: $(hipcc --version 2>/dev/null | grep -i 'HIP version' | head -1 || hipcc --version 2>/dev/null | head -1)"; else no "hipcc not found"; fi
if have hipify-clang || have hipify-perl; then ok "hipify present"; else warn "hipify not found (needed for Module 4)"; fi
if have rocprof || have rocprofv3 || have omniperf; then ok "a ROCm profiler is present"; else warn "no ROCm profiler found (needed for Module 5)"; fi

# ---------- client tooling ----------
printf '\n%sClient tooling%s\n' "$BOLD" "$RESET"
have git     && ok "git: $(git --version)"                 || no "git not found"
have python3 && ok "python3: $(python3 --version 2>&1)"    || no "python3 not found"
have pip3    && ok "pip3 present"                          || warn "pip3 not found"
have uv      && ok "uv: $(uv --version 2>/dev/null)"       || warn "uv not found (optional)"
if have jupyter || have jupyter-lab; then ok "Jupyter installed"; else warn "Jupyter not installed (run scripts/setup-local-tooling.sh)"; fi

# ---------- PyTorch (ROCm) ----------
printf '\n%sPyTorch (ROCm)%s\n' "$BOLD" "$RESET"
if have python3; then
  python3 - <<'PY' 2>/dev/null || no "PyTorch not importable in python3"
try:
    import torch
    ver = torch.__version__
    avail = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if avail else "-"
    hip = getattr(torch.version, "hip", None)
    print(f"  \033[32m✓\033[0m torch {ver} (hip={hip})  cuda_available={avail}  device={name}")
except Exception as e:
    print(f"  \033[31m✗\033[0m torch not available ({e.__class__.__name__})")
PY
fi

# ---------- Docker ----------
printf '\n%sDocker%s\n' "$BOLD" "$RESET"
if have docker; then
  ok "docker: $(docker --version 2>/dev/null)"
  if docker info >/dev/null 2>&1; then
    ok "docker daemon reachable"
    if [ "$IS_LINUX" = 1 ] && [ "$GPU_FOUND" = 1 ]; then
      ok "GPU passthrough is possible on this host (Path C)"
    elif [ "$IS_MAC" = 1 ]; then
      warn "macOS Docker VM has no AMD GPU passthrough — labs must run remotely"
    fi
  else
    warn "docker daemon not reachable (is Docker Desktop / dockerd running?)"
  fi
else
  no "docker not found"
fi

# ---------- verdict ----------
printf '\n%sRecommendation%s\n' "$BOLD" "$RESET"
hr
if [ "$IS_LINUX" = 1 ] && [ "$GPU_FOUND" = 1 ] && have rocm-smi; then
  printf '  %sPath B/C%s — you can run the ROCm labs locally (native or Docker).\n' "$GREEN" "$RESET"
elif [ "$IS_LINUX" = 1 ] && [ "$GPU_FOUND" = 1 ]; then
  printf '  %sPath B%s — AMD GPU detected, but ROCm is not installed. Install ROCm first.\n' "$YELLOW" "$RESET"
  printf '  See: https://rocm.docs.amd.com/projects/install-on-linux/\n'
elif [ "$IS_MAC" = 1 ]; then
  printf '  %sPath A%s — use the AMD Instinct Developer Cloud (https://devcloud.amd.com/).\n' "$GREEN" "$RESET"
  printf '  macOS cannot run ROCm. Path D (local Jupyter) is fine for reading/editing notebooks only.\n'
else
  printf '  %sPath A%s — use the AMD Instinct Developer Cloud (https://devcloud.amd.com/).\n' "$GREEN" "$RESET"
fi
printf '\n  Reminder: create your AMD AI Developer Program account BEFORE the session:\n'
printf '  https://developer.amd.com/ai-developer-program/\n\n'

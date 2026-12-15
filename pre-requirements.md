# AMD AI DevDay Paris — Pre-requirements & Environment Setup

> For following the **Track B: ROCm Certification** workshop
> **ROCm Certified Associate: Architecture, Programming, and Optimization**

---

## 0. TL;DR — do this before the session

| # | Action | Why | Time |
|---|--------|-----|------|
| 1 | **Create a free AMD AI Developer Program account** → https://developer.amd.com/ai-developer-program/ | Course materials, labs and the certification exam are gated behind it. You need it *before* the session. | 5 min |
| 2 | **Bring a laptop + charger** | Explicitly required in the FAQ. Labs are browser/Jupyter based. | — |
| 3 | **Confirm you can reach the AMD Instinct Developer Cloud** (or the lab URL given on-site) | Your local machine does **not** need an AMD GPU — the labs run on AMD hardware in the cloud/room. | 10 min |
| 4 | **Be comfortable reading/editing basic C++ and Python** and using Jupyter notebooks | The only stated knowledge prerequisite. No prior GPU/ROCm/HIP/CUDA experience needed. | — |
| 5 | **(Optional) Set up local tooling** to open the notebooks offline — run `scripts/setup-local-tooling.sh` | Lets you keep working after the event. | 10 min |

**⚠️ Critical for this machine (Apple M4 Mac, macOS 26.7.1):** ROCm is **Linux (and limited Windows/WSL2) only** and requires an **AMD GPU**. There is **no ROCm for macOS / Apple Silicon**, and Docker on macOS runs in a VM with **no GPU passthrough**. So you cannot run the ROCm labs locally. Use **Path A (cloud)** below — that is the intended path for the in-person labs anyway.

---

## 1. Event & course at a glance

| | |
|---|---|
| **Event** | AMD AI DevDay — World Tour stop, Paris |
| **Venue** | 5 Parvis Alan Turing, 75013 Paris, France |
| **Track B** | ROCm Certified Associate: Architecture, Programming, and Optimization |
| **Track B time** | 12:30 – 17:30 CET (4 h: ~3 h hands-on + 1 h exam) |
| **Level** | Beginner / Foundational |
| **Format** | Instructor-led, guided Jupyter notebooks, **Docker-based AMD GPU labs**, module assessments, then a one-hour certification exam |
| **Outcome** | Pass the exam → **ROCm Certified Associate** + Credly digital badge (+500 AMD AI Developer Program points) |

**Full-day agenda (for context):**

| Time | Track A — Hands-on Workshops | Track B — ROCm Certification |
|------|------------------------------|------------------------------|
| 10:00–10:20 | AMD Kick Off | |
| 10:20–10:40 | From Correctness to Performance: Transformers and HF Kernels on AMD Instinct | |
| 10:40–11:00 | Beyond Faster Kernels: What's Driving the Next Wave of vLLM Inference | |
| 11:00–11:20 | Differentiable Matter: Simulating and Generating Materials with JAX on AMD GPUs | |
| 11:30–12:30 | Lunch | |
| 12:30–13:45 | Build a Multi-Agent Team From Scratch with llama.cpp + OpenClaw | **12:30–17:30 → ROCm Certified Associate** |
| 13:45–14:45 | Vibe Coding With Local Models | |
| 14:45–15:00 | Break | |
| 15:00–16:15 | Reinforcement Learning & Local Models on AMD GPUs with Unsloth | |
| 16:15–17:30 | Fine-Tuning Robot Policies for Physical AI | |
| 17:30–18:30 | Reception | |

---

## 2. Knowledge prerequisites (from the official FAQ)

The workshop is **foundational**. You do **not** need prior GPU, ROCm, HIP, or CUDA experience.

**You should be able to:**
- Read and make small changes to basic **C++** and **Python** code.
- Use **Jupyter notebooks** (run a cell, edit a cell, restart a kernel).

**Helpful but optional:**
- Familiarity with **PyTorch**.
- **Command-line / terminal** usage (bash).
- Basic concepts of **parallel programming** or **computer architecture**.

**By the end you should be able to:**
- Describe the ROCm software stack.
- Follow and run simple **HIP** applications.
- Explain the basics of **CUDA-to-HIP porting**.
- Interpret introductory **profiling** results.
- Apply basic **GPU optimization** concepts.

---

## 3. Accounts & registrations (do these first)

1. **AMD AI Developer Program** (required, free) — https://developer.amd.com/ai-developer-program/
   - Unlocks course materials, labs, and the exam.
   - Also gives **complimentary AMD Instinct Developer Cloud credits** and API access via **Token Lab**.
2. **Event registration** — via the Cvent event page (link in the event welcome page). Bring your registration confirmation/QR.
3. **AMD account** — the Developer Program uses your AMD account for SSO. Create/verify it and enable MFA.
4. **Credly account** (optional, for the badge) — link it to the email you use on the exam so the badge can be issued automatically.
5. **Discord (optional)** — AMD Developer community: https://discord.gg/amd-dev

---

## 4. Hardware & network

- **Laptop + charger.** Any modern laptop works — the compute happens on AMD GPUs remotely/in-room.
- **Modern browser** (Chrome, Edge, or Firefox). JupyterLab / Developer Cloud work best in Chrome.
- **Stable Wi-Fi.** Have a phone hotspot as a backup.
- **SSH client** (built-in on macOS/Linux; Windows: use `ssh` in PowerShell or Windows Terminal).
- Headphones optional.

---

## 5. Environment setup — pick your path

### Path A — AMD Instinct Developer Cloud  ⭐ recommended (and the intended lab path)

No AMD GPU on your machine required. You get a cloud instance with **AMD Instinct MI300X** GPUs and **JupyterLab** in the browser.

1. Join the AMD AI Developer Program (see §3) and claim the free cloud credits.
2. Sign in at **https://devcloud.amd.com/** .
3. Start a **JupyterLab** instance (pick a ROCm/PyTorch image), open a terminal in JupyterLab, and verify:

   ```bash
   rocm-smi                    # lists the Instinct GPU(s)
   rocminfo | grep -m1 gfx      # e.g. gfx942 (MI300X)
   hipcc --version              # HIP compiler
   python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   # NOTE: ROCm PyTorch still reports through the torch.cuda API (HIP masquerades as CUDA).
   ```

4. Alternative browser-based entry points:
   - **One-Click Notebooks:** https://notebooks.amd.com/oneclick
   - **Token Lab** (instant model APIs): https://notebooks.amd.com/tokenlab

### Path B — Linux machine with a supported AMD GPU (native ROCm)

If you have a Linux box with a supported AMD Instinct / Radeon PRO / Radeon GPU, install ROCm natively. Use the official installer for your distro (Ubuntu/RHEL/SLES); the exact `amdgpu-install` package version changes, so follow the live docs:

- Install guide: https://rocm.docs.amd.com/projects/install-on-linux/
- Compatibility matrix (check your GPU + OS): https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html

Typical Ubuntu flow (verify the current `.deb` on the install page first):

```bash
# 1) Install the AMD GPU installer package for your Ubuntu release, then:
sudo apt update
sudo apt install -y ./amdgpu-install_*.deb
sudo amdgpu-install --usecase=rocm

# 2) Give your user GPU access, then REBOOT / re-login
sudo usermod -aG render,video "$USER"

# 3) Verify
rocm-smi
rocminfo | grep -m1 gfx
hipcc --version
```

### Path C — Linux + AMD GPU with Docker (matches the labs exactly)

The certification labs are **Docker-based AMD GPU labs**, so this is the closest local replica. Prerequisites: a working ROCm host (Path B) + Docker.

```bash
# Smoke-test: start a ROCm container with GPU access
docker run -it --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --ipc=host --shm-size 8G \
  --security-opt seccomp=unconfined \
  rocm/pytorch:latest

# inside the container
rocm-smi
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- Use a ROCm image that matches your host ROCm version (see the `rocm/` images on Docker Hub).
- The two device nodes that matter: `/dev/kfd` (compute) and `/dev/dri` (render/DRI).

### Path D — macOS / Windows local tooling only (no GPU)

Use this on this Mac to **open, read, and edit** the notebooks, and to write/iterate on code you'll run later in the cloud. No GPU acceleration.

```bash
# one-shot setup (installs uv if missing, creates a venv with JupyterLab)
bash scripts/setup-local-tooling.sh
source .venv/bin/activate
jupyter lab
```

You can run pure-Python parts of the modules locally; anything touching `torch`/HIP/ROCm must run on Path A/B/C.

### ❌ Not supported

- **macOS / Apple Silicon** — no ROCm.
- **Windows native** — only limited, specific configurations; WSL2 support is limited. Prefer Path A.

---

## 6. Verify your environment

Run the bundled checker — it detects your OS/arch, whether an AMD GPU is present, and which toolchain pieces exist, then tells you which path to use:

```bash
bash scripts/check-environment.sh
```

Expected on this Mac: `rocm-smi`, `hipcc`, and AMD GPU device nodes will be **absent** → it will recommend **Path A (cloud)**.

Manual one-liners:

```bash
# Host / GPU sanity (Linux with AMD GPU)
rocm-smi
rocminfo | grep -m1 'gfx'
ls -l /dev/kfd /dev/dri

# Toolchain
hipcc --version
python3 --version

# Framework
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 7. The five Associate modules & what each needs

| # | Module | What you'll do | Environment need |
|---|--------|----------------|------------------|
| 1 | ROCm Orientation, Setup, and GPU Architecture Fundamentals | ROCm stack, environment & system requirements | Cloud/ROCm host |
| 2 | AMD Instinct Architecture | Compute/memory concepts that drive performance | Cloud/ROCm host |
| 3 | ROCm Libraries and AI Frameworks | Optimized libraries + AI frameworks (PyTorch) for training/inference/HPC | Cloud/ROCm host + PyTorch ROCm |
| 4 | HIP Programming and CUDA Porting | Write HIP, port CUDA code | `hipcc`, `hipify-clang` |
| 5 | Performance Optimization and Profiling | AMD profilers, kernel/memory/end-to-end tuning | `rocprof`, `omniperf`/ROCm Compute Profiler |

---

## 8. CUDA → HIP porting quick reference (Module 4)

```bash
# Automated port of a CUDA source tree to HIP
hipify-clang file.cu -o file.hip.cpp
hipify-perl file.cu > file.hip.cpp     # lightweight alternative

# Compile
hipcc file.hip.cpp -o app && ./app
```

```cpp
// The mental model: hip* mirrors cuda* almost 1:1
cudaMalloc  -> hipMalloc
cudaMemcpy  -> hipMemcpy
cudaFree    -> hipFree
cudaStream_t-> hipStream_t
__global__  -> __global__   // unchanged
```

Useful: `#include <hip/hip_runtime.h>` instead of `<cuda_runtime.h>`; use the `hip_runtime_api.h` shim and `hipify` to catch the rest.

---

## 9. Troubleshooting

| Symptom | Fix |
|---------|-----|
| Can't log in to Developer Cloud | Confirm the AI Developer Program membership is active (not just the AMD account); try a private window / clear cookies. |
| No GPU in JupyterLab (`torch.cuda.is_available()` is `False`) | You're likely on a CPU image. Re-create the instance with a ROCm/PyTorch GPU image. |
| `rocm-smi` "command not found" | ROCm isn't installed / not on `PATH` — you're on the wrong host. Use Path A/B. |
| `Permission denied` on `/dev/kfd` | Add your user to `render` and `video` groups and re-login (`sudo usermod -aG render,video $USER`). |
| Docker container sees no GPU | Add `--device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined`. |
| Exam link missing | It appears in your Developer Program / ROCm Certified dashboard after the workshop. |
| Venue Wi-Fi flaky | Phone hotspot + the local Jupyter setup (Path D) as a fallback. |

---

## 10. Links

- Event (Cvent): https://amd.cventevents.com/event/2f179181-0f2f-4d6e-a2e4-6393d977e976/welcome
- AMD AI Developer Program: https://developer.amd.com/ai-developer-program/
- ROCm Certified overview & curriculum: https://developer.amd.com/rocm-certified/
- AMD Instinct Developer Cloud: https://devcloud.amd.com/
- One-Click Notebooks: https://notebooks.amd.com/oneclick
- Token Lab: https://notebooks.amd.com/tokenlab
- AMD Academy: https://academy.amd.com/
- ROCm install docs: https://rocm.docs.amd.com/projects/install-on-linux/
- ROCm compatibility matrix: https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
- AMD Developer Discord: https://discord.gg/amd-dev

---

*Generated from the AMD AI DevDay Paris event page (agenda, ROCm Certification, and ROCm Certification FAQs tabs) and the official ROCm documentation.*

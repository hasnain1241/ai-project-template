# %% [markdown]
# # GPU smoke test (Kaggle / Colab)
#
# Checks the platform before any real job depends on it:
#
# 1. **gpu**: which GPU we got, and fp16 matmul throughput
# 2. **transformers**: `Qwen/Qwen3.5-0.8B` generates text
# 3. **vllm**: vLLM serves the same model behind the OpenAI-compatible API and returns a **tool call**
# 4. **hub**: the results JSON is uploaded to the Hugging Face Hub
#
# Every stage records `ok` / `error` + timing instead of crashing, so one run tells us what works.
#
# **Secrets.** The HF token is read under the name `my_hf_token` (or `HF_TOKEN`) from, in order:
# the environment (`colab run --env my_hf_token=...`), Kaggle Secrets (Add-ons → Secrets, attach to
# this notebook), or Colab Secrets (key icon, enable notebook access). It is never printed.
#
# Run on Colab CLI:
# `colab run --gpu T4 --timeout 0 --env my_hf_token="$my_hf_token" notebooks/smoke_gpu/smoke_gpu.py`
#
# Run on Kaggle: `kaggle kernels push -p notebooks/smoke_gpu`

# %%
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

MODEL = os.environ.get("SMOKE_MODEL", "Qwen/Qwen3.5-0.8B")
STAGES = os.environ.get("SMOKE_STAGES", "gpu,transformers,vllm,hub").split(",")
HUB_REPO = os.environ.get("SMOKE_HUB_REPO", "Hasnain1241/ai-runs")  # HF dataset for run results
PROJECT = "ai-project-template"


def log(msg: str) -> None:
    # Frequent output also keeps `colab run` from hitting its no-output timeout.
    print(f"[{datetime.now(UTC):%H:%M:%S}] {msg}", flush=True)


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "colab"
    return "other"


TOKEN_NAMES = ("my_hf_token", "HF_TOKEN")  # secret names we accept, first match wins


def hf_token() -> str | None:
    """Find the HF token in env vars, then Kaggle Secrets, then Colab Secrets. Never printed."""
    for name in TOKEN_NAMES:
        if os.environ.get(name):
            return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        client = UserSecretsClient()
        for name in TOKEN_NAMES:
            try:
                return client.get_secret(name)
            except Exception as e:  # secret missing or not attached to this notebook
                log(f"no Kaggle secret {name} ({type(e).__name__})")
    except ImportError:
        pass  # not on Kaggle
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        for name in TOKEN_NAMES:
            try:
                return userdata.get(name)
            except Exception as e:  # secret missing or notebook access not granted
                log(f"no Colab secret {name} ({type(e).__name__})")
    except ImportError:
        pass  # not on Colab
    return None


PLATFORM = detect_platform()
OUT_DIR = Path("/kaggle/working" if PLATFORM == "kaggle" else "/content" if PLATFORM == "colab" else ".")
TOKEN = hf_token()
if TOKEN:
    os.environ["HF_TOKEN"] = TOKEN
results: dict = {
    "name": "smoke_gpu",
    "project": PROJECT,
    "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    "platform": PLATFORM,
    "python": platform.python_version(),
    "config": {"model": MODEL, "stages": STAGES},
    "stages": {},
}
log(f"platform={PLATFORM} model={MODEL} stages={STAGES} hf_token={'set' if TOKEN else 'MISSING'}")


def run_stage(name: str, fn) -> None:
    """Run one stage, record ok/error and seconds, never raise."""
    if name not in STAGES:
        results["stages"][name] = {"status": "skipped"}
        return
    log(f"--- stage {name}")
    t0 = time.time()
    try:
        out = fn() or {}
        results["stages"][name] = {"status": "ok", "seconds": round(time.time() - t0, 1), **out}
    except Exception as e:
        traceback.print_exc()
        results["stages"][name] = {
            "status": "error",
            "seconds": round(time.time() - t0, 1),
            "error": f"{type(e).__name__}: {e}"[:500],
        }
    log(f"stage {name}: {results['stages'][name]['status']}")


# %%
def gpu_stage():
    import torch

    assert torch.cuda.is_available(), "no CUDA device"
    props = torch.cuda.get_device_properties(0)
    n = 4096
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    iters, t0 = 20, time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    dt = time.time() - t0
    results["gpu"] = props.name
    return {
        "gpu": props.name,
        "gpu_count": torch.cuda.device_count(),
        "vram_gb": round(props.total_memory / 1e9, 1),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "fp16_matmul_tflops": round(2 * n**3 * iters / dt / 1e12, 1),
    }


run_stage("gpu", gpu_stage)


# %%
def transformers_stage():
    import torch
    import transformers
    from transformers import pipeline

    pipe = pipeline("image-text-to-text", model=MODEL, dtype=torch.float16, device_map="cuda")
    messages = [{"role": "user", "content": [{"type": "text", "text": "Reply with exactly: smoke ok"}]}]
    t0 = time.time()
    out = pipe(text=messages, max_new_tokens=32, return_full_text=False)
    reply = out[0]["generated_text"]
    log(f"reply: {reply!r}")
    del pipe
    torch.cuda.empty_cache()
    return {
        "transformers": transformers.__version__,
        "gen_seconds": round(time.time() - t0, 2),
        "reply": reply,
    }


run_stage("transformers", transformers_stage)


# %%
def vllm_stage():
    import urllib.request

    log("installing vllm (a few minutes)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "openai"], check=True)
    version = subprocess.run(
        [sys.executable, "-c", "import vllm; print(vllm.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    log(f"vllm {version}; starting server")
    server_log = open(OUT_DIR / "vllm_server.log", "w")  # noqa: SIM115 (kept open for the server's lifetime)
    cmd = [
        "vllm", "serve", MODEL, "--port", "8000", "--dtype", "half", "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.8", "--language-model-only",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
    ]  # fmt: skip
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vllm exited with {server.returncode}; see vllm_server.log")
            try:
                urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                break
            except OSError:
                if time.time() - t0 > 900:
                    raise TimeoutError("vllm not healthy after 15 min") from None
                log(f"waiting for vllm... {int(time.time() - t0)}s")
                time.sleep(15)
        startup = round(time.time() - t0, 1)
        from openai import OpenAI

        client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]  # fmt: skip
        t1 = time.time()
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "What is the weather in Lahore right now?"}],
            tools=tools,
            max_tokens=256,
        )
        calls = resp.choices[0].message.tool_calls or []
        call = calls[0].function if calls else None
        log(f"tool call: {call.name if call else None} {call.arguments if call else ''}")
        return {
            "vllm": version,
            "startup_seconds": startup,
            "request_seconds": round(time.time() - t1, 2),
            "tool_called": bool(calls),
            "tool_name": call.name if call else None,
            "tool_arguments": call.arguments if call else None,
            "usage": resp.usage.model_dump() if resp.usage else None,
        }
    finally:
        server.terminate()
        server.wait(timeout=60)
        server_log.close()


run_stage("vllm", vllm_stage)

# %%
out_path = OUT_DIR / f"smoke_gpu-{PLATFORM}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
log(f"wrote {out_path}")


def hub_stage():
    from huggingface_hub import HfApi

    assert TOKEN, "HF_TOKEN not available (see the secrets note at the top)"
    api = HfApi(token=TOKEN)
    api.create_repo(HUB_REPO, repo_type="dataset", exist_ok=True)
    info = api.upload_file(
        path_or_fileobj=str(out_path),
        path_in_repo=f"{PROJECT}/smoke_gpu/{out_path.name}",
        repo_id=HUB_REPO,
        repo_type="dataset",
        commit_message=f"smoke_gpu on {PLATFORM}",
    )
    return {"url": str(info)}


run_stage("hub", hub_stage)

# %%
# Final summary. The JSON on disk was written before the hub stage, so the hub status is only printed here.
print(json.dumps(results, indent=2, sort_keys=True))
failed = [k for k, v in results["stages"].items() if v["status"] == "error"]
print("FAILED STAGES:", failed or "none")

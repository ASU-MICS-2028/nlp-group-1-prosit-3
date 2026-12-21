"""The demo's six models on Modal, so the page itself can run on a small server without them (#47).

    modal deploy demo/modal_models.py        # from the repo root; prints the endpoint's URL

The page (demo/app.py with MODELS_URL and MODELS_KEY set) sends one clip and one model name per request, and
gets back the transcript. The models are loaded by load_models() from demo/app.py, unchanged, so each one is
decoded exactly as on the VM and in its scored test run.

Needs, once:
    modal volume create ayamra-models && modal volume put ayamra-models <folder with the six model folders> /
    modal secret create ayamra-demo-key DEMO_KEY=<a long random string, also given to the page as MODELS_KEY>

Cost: the container has 4 CPUs and 8 GB and stops after SCALEDOWN seconds without a request, so an idle demo
costs nothing. The first request after that waits while the six models load.
"""
from __future__ import annotations  # the FastAPI types below are only looked up inside the container

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
SCALEDOWN = 300  # seconds without a request before the container stops

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake", "libboost-program-options-dev", "libboost-system-dev",
                 "libboost-thread-dev", "libboost-test-dev", "zlib1g-dev", "libbz2-dev", "liblzma-dev")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers>=5", "peft", "librosa", "soundfile", "jiwer", "huggingface_hub", "numpy<2",
                 "pyarrow==15.0.2", "pyctcdecode==0.5.0", "https://github.com/kpu/kenlm/archive/master.zip",
                 "fastapi[standard]")
    # the zero-shot column's model comes from the Hub: baked in, so a cold start does not download it
    .run_commands("python -c \"from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-small')\"")
    .env({"M3_DIR": "/models/m3-whisper-small-afrispeech-4k",
          "M1_CKPT": "/models/m1-bilstm4-h512-sub-specaug/best.pt",
          "M1_LM": "/models/m1-bilstm4-h512-lm4/lm4.arpa",
          "M2_DIR": "/models/m2-wav2vec2-base-960h-keephead",
          "M4_DIR": "/models/m4-whisper-small-lora-r32",
          "M3_ZEROSHOT": "openai/whisper-small",
          "HF_HUB_OFFLINE": "1"})
    .add_local_dir(ROOT / "common", "/root/common", ignore=["__pycache__"])
    .add_local_dir(ROOT / "models", "/root/models", ignore=["__pycache__", "*.ipynb"])
    .add_local_file(ROOT / "demo" / "app.py", "/root/demo/app.py")
)
app = modal.App("ayamra-models", image=image)

with image.imports():  # only inside the container: the laptop that deploys needs no FastAPI
    from fastapi import HTTPException, Request


@app.cls(cpu=4, memory=8192, timeout=180, scaledown_window=SCALEDOWN, max_containers=1,
         volumes={"/models": modal.Volume.from_name("ayamra-models")},
         secrets=[modal.Secret.from_name("ayamra-demo-key")])
class Models:
    """All six models in one container, loaded once when it starts."""

    @modal.enter()
    def load(self):
        """Load the models as the VM did, and warm each one on a second of silence (the first call is slow)."""
        import numpy as np

        from demo.app import load_models

        self.fns, _ = load_models()
        for fn in self.fns.values():
            fn(np.zeros(16000, dtype=np.float32))

    @modal.fastapi_endpoint(method="POST")
    def transcribe(self, body: dict, request: Request):
        """One clip, one model.

        Args:
            body: {"model": a MODELS key from demo/app.py, "audio": base64 of float32 mono samples at 16 kHz}.
            request: the HTTP request; its Authorization header must be "Bearer <DEMO_KEY>".

        Returns:
            {"text": the transcript, "seconds": how long the model took, without the network}.
        """
        import base64
        import os
        import time

        import numpy as np

        if request.headers.get("authorization", "") != f"Bearer {os.environ['DEMO_KEY']}":
            raise HTTPException(status_code=401)
        if body.get("model") not in self.fns:
            raise HTTPException(status_code=404, detail=f"unknown model {body.get('model')!r}")
        audio = np.frombuffer(base64.b64decode(body["audio"]), dtype=np.float32)
        start = time.perf_counter()
        text = self.fns[body["model"]](audio)
        return {"text": text, "seconds": round(time.perf_counter() - start, 2)}

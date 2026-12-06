"""M4 on Modal (decision 0015): copy AfriSpeech-200 to a Modal Volume once, then train LoRA on an L40S GPU.

How it is run (from the repo root, after committing: each run records the git commit it used):

    modal run models/whisper_lora/modal_app.py::copy_data    # once, CPU only: all three splits (about 63 GB) + test WAVs
    modal run models/whisper_lora/modal_app.py::trial        # 50 steps of M3's script and 60 of M4's, same machine
    modal run --detach models/whisper_lora/modal_app.py::train --name lora-lr1e-3 --flags="--lr 1e-3 --steps 1000 --warmup 125" --no-predict
    modal run --detach models/whisper_lora/modal_app.py::train --name whisper-small-lora-r32 --flags="--lr 1e-3"
    modal run --detach models/whisper_lora/modal_app.py::train --name whisper-small-lora-r8 --flags="--lr 1e-3 --rank 8 --alpha 16"
    modal volume get afrispeech-m4 work/eval/results/m4-<run> eval/results/   # bring the proof files home

Pipeline: models/whisper_lora/finetune.py trains (M3's loop with LoRA), models/whisper_full/zero_shot.py --fallback
predicts the test set, common.score scores it. Those scripts write checkpoints/ and eval/results/m3-<name>/ under the
working folder; here that folder is on the Volume, so a run Modal restarts (preemption) resumes from its last saved
step. Finished runs are renamed m4-<name>. Each run folder also gets machine.log (GPU, CPU, memory), gpu-*.csv (GPU
busy % and memory over time), stdout-*.log and adapter-size.log.
Only common/, models/ and git's version info are uploaded: never .env, data, notes or personal files.
"""

import modal

app = modal.App("m4-whisper-lora")
vol = modal.Volume.from_name("afrispeech-m4", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .run_commands("git config --global --add safe.directory '*'")
    .uv_sync()  # the exact library versions in uv.lock, as on the laptop and on Kaggle
    .env({"HF_HUB_CACHE": "/vol/hf", "GIT_DIR": "/repo/.git", "PYTHONPATH": "/repo"})
    .add_local_dir("common", "/repo/common", ignore=["**/__pycache__"])
    .add_local_dir("models", "/repo/models", ignore=["**/__pycache__"])
    .add_local_dir(".git", "/repo/.git")
)
WORK = "/vol/work"
PY = "python"  # uv_sync puts its environment (/.uv/.venv, with the uv.lock libraries) first on PATH
L40S = {"image": image, "gpu": "L40S", "cpu": 4, "memory": 32768, "volumes": {"/vol": vol}}
GPU_CHECK = f"""{PY} -c 'import torch; assert torch.cuda.is_available(), "torch sees no GPU"; print("torch", torch.__version__, "cuda", torch.version.cuda)'"""
SMALL = "--model openai/whisper-small --batch 16 --accumulate 1"  # 16 clips per update, like M3's 8 x 2


def sh(cmd: str, log: str) -> None:
    """Run cmd in the working folder; show its output and append it to log (a path under the working folder)."""
    import subprocess

    subprocess.run(f"set -o pipefail; mkdir -p $(dirname {log}); ( set -e; {cmd} ) 2>&1 | tee -a {log}",
                   shell=True, check=True, executable="/bin/bash", cwd=WORK)


def gpu_monitor(csv: str, every: int):
    """Record GPU busy % and memory every `every` seconds into csv until .terminate() is called."""
    import subprocess

    return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                             "--format=csv,nounits", "-l", str(every), "-f", f"{WORK}/{csv}"])


# Time limits cap each bill (Modal rates read 2026-12-01): 1 h of 2 CPUs + 8 GiB is about 0.16 USD;
# on the L40S machine (about 2.40 USD an hour) 16 min is about 0.64 USD and 3 h about 7.19 USD.
@app.function(image=image, cpu=2, memory=8192, volumes={"/vol": vol}, timeout=3600)  # cut off? run it again: it resumes
def copy_data():
    """Download all three AfriSpeech splits and the test WAVs onto the Volume (HF_HUB_CACHE points there), so the
    GPU runs never wait on a download. Prints how many files each split has."""
    import os

    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)
    from common.data import fetch_test_audio, split_files

    for split in ("train", "dev", "test"):
        print(split, len(split_files(split)), "parquet files", flush=True)
    print(len(fetch_test_audio()), "test clips written as WAV", flush=True)


@app.function(**L40S, timeout=16 * 60)
def trial():
    """Short probe before paying for real runs: check that torch sees the GPU, then run 50 steps of M3's full
    fine-tune and 60 of M4's LoRA on the same machine, recording GPU use and saved size. Results go to
    eval/results/m4-trial/; the trial weights are deleted."""
    import os
    import shutil

    os.makedirs(WORK, exist_ok=True)
    out = "eval/results/m4-trial"
    sh(f"nvidia-smi; {GPU_CHECK}; nproc; grep -E 'MemTotal|MemAvailable' /proc/meminfo; df -h /vol", f"{out}/machine.log")  # stop here if torch has no GPU
    for name, cmd in (("probe-full", f"{PY} -m models.whisper_full.finetune {SMALL} --steps 50 --eval-clips 0"),
                      ("probe-lora", (f"{PY} -m models.whisper_lora.finetune {SMALL} --lr 1e-3 --steps 60 "
                                     "--eval-every 60 --eval-clips 20"))):
        smi = gpu_monitor(f"{out}/gpu-{name}.csv", every=1)
        sh(f"{cmd} --name {name}", f"{out}/stdout-{name}.log")
        smi.terminate()
        sh(f"du -sh checkpoints/{name}/best", f"{out}/saved-size-{name}.log")
        os.replace(f"{WORK}/eval/results/m3-{name}", f"{WORK}/{out}/{name}")
        shutil.rmtree(f"{WORK}/checkpoints/{name}")  # trial weights are not kept


@app.function(**L40S, timeout=3 * 3600)
def train(name: str, flags: str = "", predict: bool = True):
    """Train one LoRA run on the L40S, then predict the test set and score it.

    Args:
        name: run name (folders checkpoints/<name>/ and eval/results/m4-<name>/).
        flags: extra options for models/whisper_lora/finetune.py, e.g. "--lr 1e-3 --rank 8 --alpha 16"; they are
            added after SMALL (whisper-small, 16 clips per update).
        predict: False (--no-predict) for the learning-rate runs, which are only compared on dev WER.

    Steps: record the machine and stop if torch has no GPU; sample GPU use every 5 s; train; record the adapter's
    size; predict with zero_shot --fallback and score; rename eval/results/m3-<name> to m4-<name>.
    """
    import os
    import time

    os.makedirs(WORK, exist_ok=True)
    out = f"eval/results/m3-{name}"  # where Joseph's scripts write; renamed m4-<name> at the end
    os.makedirs(f"{WORK}/{out}", exist_ok=True)
    sh(f"nvidia-smi; {GPU_CHECK}; nproc; grep -E 'MemTotal|MemAvailable' /proc/meminfo", f"{out}/machine.log")  # stop here if torch has no GPU
    smi = gpu_monitor(f"{out}/gpu-{int(time.time())}.csv", every=5)  # one file per restart
    sh(f"{PY} -m models.whisper_lora.finetune {SMALL} --name {name} {flags}", f"{out}/stdout-train.log")
    sh(f"wc -c checkpoints/{name}/best/adapter_model.safetensors", f"{out}/adapter-size.log")
    if predict:
        sh(f"{PY} -m models.whisper_full.zero_shot checkpoints/{name}/best --fallback", f"{out}/stdout-predict.log")
        sh(f"{PY} -m common.score {out}/predictions.csv", f"{out}/stdout-score.log")
    smi.terminate()
    os.replace(f"{WORK}/{out}", f"{WORK}/eval/results/m4-{name}")

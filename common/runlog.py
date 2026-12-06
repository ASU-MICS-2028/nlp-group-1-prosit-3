"""Proof for every run: each progress line is printed and also saved to a log file, and the
environment (code version, hardware, library versions) is recorded.

Not run on its own; imported by the training and predict scripts:

    log = RunLog(Path("eval/results/<run>/train.log"))
    log("step 10  loss 0.512")             # printed and appended to train.log
    save_json(out / "environment.json", environment())

Writes: the log file and the JSON file named by the caller, usually inside eval/results/<run>/.

Place in the pipeline: the team rule is that every result has a saved log as proof, not just terminal
output. Training runs on Kaggle/Modal can be cut off and resumed, so the log file is appended to,
never overwritten, and one file holds the whole history of a run.
"""

import datetime
import json
import platform
import subprocess
from pathlib import Path


class RunLog:
    """A callable logger: log("text") prints the line and appends it to a file.

    Args:
        path: the log file. Its folder is created if needed.
    """

    def __init__(self, path: Path):
        """Remember the log file's path and create its folder."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, line: str) -> None:
        """Print the line (flushed at once, so remote notebooks show it live) and append it to the file.

        The file is opened in append mode on every call, so a resumed session adds to the same log and
        the lines written before a crash are already on disk.
        """
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def environment() -> dict:
    """Describe what someone needs to reproduce a run.

    Steps:
      1. Ask git for the current commit. If git is not installed (OSError) or this is not a git
         checkout (empty output), record "unknown" instead of failing the run.
      2. Name the device: the CUDA GPU's name and memory if there is one, else "mps" (Apple GPU) or "cpu".
      3. Add host name, Python, torch and transformers versions, and the UTC start time.

    torch and transformers are imported inside the function so that importing this module stays cheap.

    Returns:
        Dict with the keys git_commit, device, host, python, torch, transformers, started.
    """
    import torch
    import transformers

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        commit = ""
    if torch.cuda.is_available():
        device = f"cuda: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return {
        "git_commit": commit or "unknown",
        "device": device,
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }


def save_json(path: Path, data: dict) -> None:
    """Write data as indented JSON (with a final newline) to path, creating the folder if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

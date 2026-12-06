"""Block secrets, audio, model files and big files from being committed. The repo is public.

Run (plain python3, no project dependencies, so it works in a git hook):

    python3 scripts/check_secrets.py --staged   # check what is about to be committed (pre-commit hook)
    python3 scripts/check_secrets.py --all      # check every tracked file (GitHub check)

Reads: the list of staged or tracked files from git, and their contents. Writes nothing.
Exits non-zero with a list of problems if anything is blocked.

Place in the pipeline: .githooks/pre-commit runs it before every commit, and the GitHub workflow runs
it on every push, so a key or a patient's voice recording cannot slip into the public history.
"""

import re
import subprocess
import sys
from pathlib import Path

# API keys (Anthropic, OpenAI, AWS, Hugging Face) and PEM private keys
KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|hf_[A-Za-z0-9]{30,}")
BAD_PATH = re.compile(
    r"(^|/)\.env$|(^|/)data/"
    r"|\.(gguf|safetensors|bin|pt|pth|ckpt|onnx|h5|keras|tflite|msgpack|npy|npz|pkl|parquet|arrow"  # models and data
    r"|wav|mp3|flac|ogg|opus|m4a|aac|webm|mp4"  # audio: a doctor's voice must never reach a public repo
    r"|zip|tar|tgz|tar\.gz)$",
    re.IGNORECASE,
)
MAX_MB = 5


def git(*args):
    """Run a git command and return its output as text.

    errors="replace" stops binary files (such as images) from crashing the decode; check=True makes
    a failing git command stop the script instead of passing silently.
    """
    return subprocess.run(["git", *args], capture_output=True, text=True, errors="replace", check=True).stdout


def main():
    """Check every staged (--staged) or tracked (otherwise) file and exit with an error if any is bad.

    For each file:
      1. Block it outright if its path is forbidden (.env, anything under data/, model weights, datasets,
         audio, archives). Its content is not read.
      2. Read its content: the staged version (git show :path) in --staged mode, because that is what
         will be committed, or the working-tree file otherwise.
      3. Block it if it is over MAX_MB megabytes; big files belong on the shared Drive.
      4. Block every line that matches an API-key or private-key pattern, reporting the line number.
    All problems are collected and reported together, so one run shows everything to fix.
    """
    staged = "--staged" in sys.argv
    files = git("diff", "--cached", "--name-only", "--diff-filter=ACMR") if staged else git("ls-files")
    problems = []
    for path in filter(None, files.splitlines()):
        if BAD_PATH.search(path):
            problems.append(f"{path}: this file must never be committed (secrets, a model or audio file)")
            continue
        blob = git("show", f":{path}") if staged else Path(path).read_text(errors="ignore")
        if len(blob.encode()) > MAX_MB * 1024 * 1024:
            problems.append(f"{path}: larger than {MAX_MB} MB; big files go on the Drive, not in git")
        for n, line in enumerate(blob.splitlines(), 1):
            if KEY.search(line):
                problems.append(f"{path}:{n}: looks like an API key or private key")
    if problems:
        sys.exit("Blocked, the repo is public:\n  " + "\n  ".join(problems) + "\nRemove these from the commit (git restore --staged <file>) and try again.")


if __name__ == "__main__":
    main()

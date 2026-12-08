"""Hugging Face Hub helpers (data exchange between Kaggle notebooks + publishing)."""
from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

from .config import DATA_REPO, TEACHER_FILES


def token():
    return os.environ.get("HF_TOKEN") or None


def push_folder(folder: str, repo_id: str, repo_type: str = "model", private: bool = False, message: str = "upload",
                path_in_repo: str | None = None):
    if not token():
        print(f"[hub] no HF_TOKEN: skip pushing {folder} -> {repo_id}")
        return
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type=repo_type, commit_message=message,
                      path_in_repo=path_in_repo)
    print(f"[hub] pushed {folder} -> https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}")


def get_teacher_files(dest: str) -> dict:
    """Find teacher data: local dir, a Kaggle input, or download from the HF dataset repo."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    found = {}
    for f in TEACHER_FILES:
        if (dest / f).exists():
            found[f] = str(dest / f)
            continue
        hits = glob.glob(f"/kaggle/input/**/{f}", recursive=True)
        if hits:
            shutil.copy(hits[0], dest / f)
            found[f] = str(dest / f)
            continue
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(DATA_REPO, f, repo_type="dataset", token=token(), local_dir=str(dest))
            found[f] = p
        except Exception as e:
            print(f"[hub] {f} not available: {type(e).__name__}: {str(e)[:150]}")
    return found


def push_results(folder: str, name: str):
    """Keep run results (metrics + predictions) in the private data repo, so other notebooks can read them."""
    push_folder(folder, DATA_REPO, repo_type="dataset", private=True, message=f"results {name}",
                path_in_repo=f"results/{name}")


def get_results(name: str, dest: str):
    """Download results/<name> from the data repo. Returns the local folder or None."""
    if not token():
        return None
    try:
        from huggingface_hub import snapshot_download
        p = snapshot_download(DATA_REPO, repo_type="dataset", token=token(), local_dir=dest,
                              allow_patterns=[f"results/{name}/*"])
        f = Path(p) / "results" / name
        return f if (f / "metrics.csv").exists() else None
    except Exception as e:
        print(f"[hub] results/{name} not available: {type(e).__name__}")
        return None

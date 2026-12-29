"""Download official model weights only; never upload images or request a token."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MODELS = {"road": "CIDAS/clipseg-rd64-refined", "objects": "IDEA-Research/grounding-dino-tiny"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path(__file__).parent / "model_cache")
    args = parser.parse_args()
    args.models.mkdir(parents=True, exist_ok=True)
    lockpath = args.models / "model_revisions.json"
    locked = json.loads(lockpath.read_text()) if lockpath.exists() else {}
    for name, repo in MODELS.items():
        revision = locked.get(name, {}).get("revision")
        info = HfApi().model_info(repo, revision=revision)
        revision = info.sha
        names = {f.rfilename for f in info.siblings}
        weight = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
        if weight not in names:
            raise RuntimeError(f"{repo}: expected unsharded official weights not found")
        print("Downloading", repo, revision, flush=True)
        snapshot_download(
            repo,
            revision=revision,
            cache_dir=str(args.models),
            allow_patterns=["*.json", "*.txt", weight, "*.model"],
        )
        locked[name] = {"repo": repo, "revision": revision, "weight_file": weight}
        temp = lockpath.with_suffix(".json.tmp")
        temp.write_text(json.dumps(locked, indent=2))
        temp.replace(lockpath)
    print("Both official models downloaded; revisions locked.")


if __name__ == "__main__":
    main()

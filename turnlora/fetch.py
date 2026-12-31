"""Fetch the exact public inputs for the CPU benchmark into a local directory."""

import argparse
from pathlib import Path
import subprocess
from tqdm import tqdm

MODELS = {
    "smol": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
DATA = "datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_oracle.json"


def fetch(dest, subset):
    files = {}
    if subset == "all":
        files[dest / "oracle.json"] = DATA
    requested = (
        MODELS
        if subset != "large"
        else {
            "large": (
                "Qwen/Qwen2.5-1.5B-Instruct",
                "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            )
        }
    )
    if subset == "seven":
        requested = {
            "seven": (
                "Qwen/Qwen2.5-7B-Instruct",
                "a09a35458c702b33eeacc393d103063234e8bc28",
            )
        }
    for key, (repo, commit) in requested.items():
        if subset not in ("all", key):
            continue
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "generation_config.json",
            *(
                ["model.safetensors.index.json"]
                + [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
                if key == "seven"
                else ["model.safetensors"]
            ),
        ):
            files[dest / key / name] = f"{repo}/resolve/{commit}/{name}"
    for path, remote in tqdm(files.items(), desc="Public inputs"):
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part" + path.suffix)
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "2",
                "-#",
                "https://huggingface.co/" + remote,
                "-o",
                str(part),
            ],
            check=True,
        )
        part.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--only", choices=["all", "large", "seven", *MODELS], default="all")
    a = p.parse_args()
    fetch(a.directory, a.only)

"""Run data preparation, framing, statistical models, and reporting."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tweets", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    tweets = str(args.tweets.resolve())
    profiles = str(args.profiles.resolve())
    python = [sys.executable, "-X", "utf8"]
    frame_command = python + ["analysis/score_frames.py"]
    if args.device is not None:
        frame_command.extend(["--device", args.device])
    stages = [
        ("prepare", python + ["analysis/prepare_data.py", "--raw-tweets", tweets, "--profiles", profiles]),
        ("frames", frame_command),
        ("models", [args.rscript, "--vanilla", "analysis/models.R"]),
        ("outputs", python + ["analysis/outputs.py"]),
    ]
    for directory in ["data", "cache", "results", "logs"]:
        (ROOT / directory).mkdir(exist_ok=True)
    for name, command in stages:
        print(f"Running {name}", flush=True)
        with (ROOT / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Finished. Tables, figures, and the summary are in results/.")


if __name__ == "__main__":
    main()

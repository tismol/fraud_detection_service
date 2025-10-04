import os
import sys
from src.scorer import run_scoring

INPUT_DIR = "/app/input"
OUTPUT_DIR = "/app/output"
INPUT_FILE = "test.csv"


def main():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    inp = os.path.join(INPUT_DIR, INPUT_FILE)
    if not os.path.exists(inp):
        print(f"[ERROR] Input file not found: {inp}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Running scoring for {inp} ...")
    try:
        run_scoring(inp, OUTPUT_DIR)
    except Exception as e:
        print(f"[ERROR] Scoring failed: {e}", file=sys.stderr)
        sys.exit(2)

    print(f"[INFO] Done. Results in {OUTPUT_DIR}:")
    print(" - sample_submission.csv")
    print(" - top5_feature_importances.json")
    print(" - density_plot.png")


if __name__ == "__main__":
    main()

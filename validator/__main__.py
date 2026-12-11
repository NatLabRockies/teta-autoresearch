"""Command-line entry to the validator.

    pixi run python -m validator --dataset <id> --model models/<id>.onnx

Prints one JSON object on stdout: `{"metrics": {...}, "detail": "..."}`, or
`{"error": "..."}` with exit status 1 when the model cannot be scored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from validator import ModelError, score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="validator", description=__doc__)
    parser.add_argument("--dataset", required=True, help="dataset id")
    parser.add_argument("--model", required=True, type=Path, help="ONNX file")
    args = parser.parse_args(argv)

    try:
        result = score(args.dataset, args.model.read_bytes())
    except (ModelError, OSError) as error:
        print(json.dumps({"error": str(error)}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

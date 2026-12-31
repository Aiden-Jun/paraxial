import argparse
import sys
from pathlib import Path

from .clients.ollama import OllamaDown, missing_models
from .clues.metadata import UnreadablePhoto
from .config import load
from .pipeline import build_services, run


def main() -> int:
    parser = argparse.ArgumentParser(prog="paraxial", description="Find where a photo was taken.")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--offline", action="store_true", help="make no network requests")
    parser.add_argument("--json", action="store_true", help="print the full result")
    args = parser.parse_args()
    settings = load()
    try:
        if needed := missing_models(settings):
            print("Download these models first:\n" + "\n".join(needed), file=sys.stderr)
            return 1
        result = run(args.photo, build_services(settings), offline=args.offline or None, on_event=lambda e: (
            e.status in ("done", "failed") and print(f"{e.step}: {e.status}. {e.summary}", file=sys.stderr)))
    except (OllamaDown, UnreadablePhoto) as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(result.model_dump_json(indent=2))
        return 0
    a = result.answer
    print(f"{a.label} ({a.level} level, {a.strength} match{'' if a.calibrated else ', uncalibrated'})")
    if a.calibrated:
        print(a.caution)
    print(f"From the image alone: {result.visual_only.label} ({result.visual_only.level} level)")
    print(f"Metadata location: {result.metadata_trust.replace('_', ' ')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

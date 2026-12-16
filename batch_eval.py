"""Standalone bulk evaluation for test images.

Runs the full inference and synoptic-report pipeline directly (no Supabase, no
FastAPI) and scores each report with the Groq evaluator. analysis_ids already
present in evaluation_results.csv are skipped so reruns are incremental.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services import (
    _get_models,
    compose_pipeline_data,
    run_classify,
    run_morphology,
    run_report,
)
from evaluator import RESULTS_CSV, evaluate_report_background

TEST_IMAGES_DIR = PROJECT_ROOT / "test-images"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def load_evaluated_ids(csv_path: Path) -> set:
    evaluated = set()
    if not csv_path.exists():
        return evaluated
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            analysis_id = (row.get("analysis_id") or "").strip()
            if analysis_id:
                evaluated.add(analysis_id)
                evaluated.add(Path(analysis_id).stem)
    return evaluated


def collect_pending_images(image_dir: Path, evaluated_ids: set) -> list:
    if not image_dir.is_dir():
        raise SystemExit(f"[batch_eval] Image directory not found: {image_dir}")
    pending = []
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name in evaluated_ids or path.stem in evaluated_ids:
            continue
        pending.append(path)
    return pending


def process_image(image_path: Path) -> None:
    image_bytes = image_path.read_bytes()

    segm = run_morphology(image_bytes)
    cls = run_classify(image_bytes, job_id=segm["job_id"])
    pipeline_data = compose_pipeline_data(segm, cls, str(image_path))
    report_md, _ = run_report(pipeline_data)

    evaluate_report_background(image_path.name, pipeline_data, report_md)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate test images through the inference and report pipeline."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of images to process in this run (default: 10).",
    )
    args = parser.parse_args()

    evaluated_ids = load_evaluated_ids(RESULTS_CSV)
    pending = collect_pending_images(TEST_IMAGES_DIR, evaluated_ids)
    batch = pending[: args.batch_size]

    if not batch:
        print(f"[batch_eval] No pending images. {len(evaluated_ids)} id(s) already evaluated.")
        return

    print(f"[batch_eval] {len(pending)} pending image(s); processing batch of {len(batch)}.")

    _get_models()

    total_batch = len(batch)
    for current, image_path in enumerate(batch, start=1):
        try:
            process_image(image_path)
            print(f"[batch_eval] Processed {current}/{total_batch}: {image_path.name}")
        except Exception as exc:
            print(f"[batch_eval] Failed {current}/{total_batch}: {image_path.name}: {exc}")
        time.sleep(3)


if __name__ == "__main__":
    main()

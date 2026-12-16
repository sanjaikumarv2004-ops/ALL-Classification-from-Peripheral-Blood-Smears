"""Background evaluator for AI-generated synoptic reports (Groq backend).

Scores a generated report against ground-truth pipeline metrics using the Groq
API and appends the result to a local CSV. Failures are logged and swallowed so
that the calling pipeline is never interrupted.
"""

import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"
RESULTS_CSV = PROJECT_ROOT / "evaluation_results.csv"
CSV_HEADERS = ["analysis_id", "score", "rationale"]

SYSTEM_MESSAGE = (
    "You are an expert hematopathologist auditing an AI-generated synoptic report for a peripheral blood smear. "
    "You receive (a) the pipeline findings as JSON (the audit reference: ViT predicted class and probabilities, "
    "per-cell morphometrics in pixels, overlap statistics) and (b) the generated report. "
    "Audit the report against those findings only. Do not judge whether the ViT diagnosis itself is correct, "
    "and do not reward or penalise facts that the findings do not contain.\n\n"
    "Check the following:\n"
    "1. Classification consistency: the report's final class and benign/malignant framing must match the ViT prediction. "
    "A reversal (e.g. benign report for a malignant prediction, or the opposite) is a critical error.\n"
    "2. Metric fidelity: counts, percentages, and the mean/range of area (px^2), perimeter (px) and circularity must "
    "match the findings. Units must be pixels only; micrometres or physical sizes are not allowed.\n"
    "3. Unsupported content: penalise any invented counts or percentages (or values above 100%), any N/C ratio "
    "claims (nuclei are not segmented), and any invented citations. Cited references must correspond to the "
    "retrieved sources.\n"
    "4. Completeness and structure: all seven sections must be present in order, with the blast-threshold "
    "statement consistent with the stated blast percentage.\n"
    "5. Narrative quality: the interpretation must agree with the classification, must not contradict or merely "
    "repeat the classification section, and must treat large-area outliers as possible clumps, not giant blasts.\n\n"
    "Scoring (use the full 1.0-5.0 range; half points are allowed):\n"
    "5.0 = all numbers correct, class consistent, complete, no unsupported claims.\n"
    "4.0 = correct and complete with only minor wording or formatting issues.\n"
    "3.0 = one moderate error (a wrong or missing quantitative value, or one unsupported statement).\n"
    "2.0 = several errors, or one major safety problem.\n"
    "1.0 = diagnostic reversal, fabricated findings, or an unusable report.\n"
    "Hard caps: a diagnostic reversal scores at most 1.5; missing area/perimeter/circularity numbers at most 3.0; "
    "each micrometre claim, N/C-ratio claim or invented number lowers the score by at least 1.0.\n\n"
    "Write the rationale in one to three sentences naming the specific deductions, or state that there are none. "
    "You MUST return only a valid JSON object exactly matching this schema: "
    '{"score": float, "rationale": "string"}'
)


def _append_result(analysis_id: str, score: float, rationale: str) -> None:
    file_exists = RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerow(CSV_HEADERS)
        writer.writerow([analysis_id, score, rationale])


def evaluate_report_background(analysis_id: str, metrics_data: dict, generated_report: str) -> None:
    """Evaluate a generated report against ground-truth metrics and log to CSV.

    Designed to run as a fire-and-forget background task: any error is printed
    and suppressed so the caller never crashes.
    """
    try:
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

        user_message = (
            "GROUND-TRUTH METRICS (JSON):\n"
            f"{json.dumps(metrics_data, indent=2, ensure_ascii=False)}\n\n"
            "GENERATED SYNOPTIC REPORT:\n"
            f"{generated_report}"
        )

        max_attempts = 3
        response = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_MESSAGE},
                        {"role": "user", "content": user_message},
                    ],
                    response_format={"type": "json_object"},
                )
                break
            except Exception as exc:
                if attempt < max_attempts:
                    print(
                        f"[evaluator] attempt {attempt}/{max_attempts} failed for "
                        f"{analysis_id}: {exc}. Retrying in 15s..."
                    )
                    time.sleep(15)
                else:
                    print(
                        f"[evaluator] evaluation failed for {analysis_id} after "
                        f"{max_attempts} attempts: {exc}"
                    )
                    return

        result = json.loads(response.choices[0].message.content)
        _append_result(analysis_id, float(result["score"]), str(result["rationale"]))
        print(f"[evaluator] {analysis_id}: score={result['score']}")
    except Exception as exc:
        print(f"[evaluator] evaluation failed for {analysis_id}: {exc}")

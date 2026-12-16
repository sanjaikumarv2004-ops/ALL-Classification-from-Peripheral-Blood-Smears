import mimetypes
import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from supabase import Client, create_client

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

SUPABASE_URL = os.environ.get("SUPABASE_URL", "https://hpxsmmpbghqzhpucuflw.supabase.co")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
if not SUPABASE_KEY:
    raise RuntimeError(
        "SUPABASE_KEY is not set. Add the service_role key to the .env file "
        "(SUPABASE_KEY=...) in the project root."
    )

SMEAR_BUCKET = "smear_images"

_client: Client | None = None


def get_client() -> Client:
    """Return a lazily-created, process-wide Supabase client."""
    global _client
    if _client is None:
        _client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _client


def _guess_content_type(filename: str) -> str:
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def upload_smear_image(local_path: str | Path, content_type: str | None = None) -> str:
    """Upload a raw smear image to the public `smear_images` bucket and return its public URL.

    The object is stored under a unique folder to avoid collisions while keeping
    the original filename for traceability, e.g. ``<uuid>/WBC-Benign-005.jpg``.
    """
    path = Path(local_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    object_path = f"{uuid.uuid4().hex}/{path.name}"
    client = get_client()
    with open(path, "rb") as handle:
        payload = handle.read()

    client.storage.from_(SMEAR_BUCKET).upload(
        path=object_path,
        file=payload,
        file_options={
            "content-type": content_type or _guess_content_type(path.name),
            "upsert": "true",
        },
    )
    return client.storage.from_(SMEAR_BUCKET).get_public_url(object_path)


def insert_patient(record: dict) -> str:
    """Insert a patient row into the `patients` table and return its UUID.

    `record` maps column names to values, e.g. ``{"patient_name": "Jane Doe"}``.
    The table's primary key column must be named ``id``.
    """
    response = get_client().table("patients").insert(record).execute()
    if not response.data:
        raise RuntimeError("Supabase returned no data when inserting a patient row.")
    return response.data[0]["id"]


def insert_smear_analysis(
    patient_id: str,
    image_url: str,
    vit_classification: str,
    vit_confidence: float,
    morphometrics: dict,
    synoptic_report: str,
    segmented_image_url: Optional[str] = None,
) -> dict:
    """Insert a complete diagnostic record into `smear_analyses` and return the inserted row."""
    payload = {
        "patient_id": patient_id,
        "input_image_url": image_url,
        "vit_classification": vit_classification,
        "vit_confidence": vit_confidence,
        "morphometrics": morphometrics,
        "synoptic_report": synoptic_report,
        "segmented_image_url": segmented_image_url,
    }
    response = get_client().table("smear_analyses").insert(payload).execute()
    if not response.data:
        raise RuntimeError("Supabase returned no data when inserting a smear analysis row.")
    return response.data[0]


def list_patients() -> list[dict]:
    """Return all patients (newest first) with their basic identifying fields."""
    response = (
        get_client()
        .table("patients")
        .select("id, patient_name, created_at")
        .order("created_at", desc=True)
        .execute()
    )
    return response.data or []


def get_patient(patient_id: str) -> Optional[dict]:
    """Return a single patient row, or None if it does not exist."""
    response = (
        get_client()
        .table("patients")
        .select("*")
        .eq("id", patient_id)
        .limit(1)
        .execute()
    )
    return response.data[0] if response.data else None


def get_patient_analyses(patient_id: str) -> list[dict]:
    """Return every smear analysis record for a patient (newest first)."""
    response = (
        get_client()
        .table("smear_analyses")
        .select("*")
        .eq("patient_id", patient_id)
        .order("created_at", desc=True)
        .execute()
    )
    return response.data or []

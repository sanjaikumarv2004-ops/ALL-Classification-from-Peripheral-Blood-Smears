import argparse
import difflib
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parent
DB_DIR = PROJECT_ROOT / "rag_db"
COLLECTION_NAME = "hematopathology_corpus"
OUTPUT_DIR = PROJECT_ROOT / "working-outputs"
EMBED_MODEL = "nomic-embed-text"
GENERATION_MODEL = "medgemma:4b"
OLLAMA_BASE_URL = "http://localhost:11434"

BASELINE_QUERIES = [
    "B lymphoblastic leukaemia WHO classification definition and diagnostic criteria",
    "ICC International Consensus Classification B acute lymphoblastic leukaemia criteria",
    "peripheral blood smear synoptic reporting template sections ICH-ISHBT",
]

MALIGNANT_CLASSES = ("early", "pre", "pro")

SECTION_LABELS = {
    1: "Specimen / Clinical Indication",
    2: "Diagnostic Technique & Interpretability",
    3: "Synoptic Cell Differential",
    4: "Quantitative Cytomorphometrics",
    5: "Diagnostic Classification & WHO Alignment",
    6: "Pathological Interpretation",
    7: "Retrieved Corpus References",
}

DOCUMENT_TITLES = [
    ("1-Fifth-Edition-of-WHO-Classification", "WHO Classification of Haematolymphoid Tumours, 5th Ed. (Precursor Lymphoid Neoplasms)"),
    ("2-International-Consensus-Classificaton", "International Consensus Classification of Myeloid Neoplasms and Acute Leukemias"),
    ("3-Synoptic-Reporting-of-Peripheral-Blood-Smears", "Synoptic Reporting of Peripheral Blood Smears (ICH-ISHBT Guidelines)"),
    ("5-Flow-Cytometry-of-BLL-cells", "Flow Cytometry of B-Lymphoblastic Leukemia Cells"),
    ("4-nc_ratios_table", "Leukocyte N/C Ratios and Size Morphology Reference Table"),
]


def parse_source(label):
    m = re.match(r"^(.*?)(?:\s*\(page\s+(\d+)\))?$", label.strip())
    path = m.group(1)
    page = m.group(2)
    return path, (int(page) if page is not None else None)


def clean_title(path):
    name = Path(path).name
    for fragment, title in DOCUMENT_TITLES:
        if fragment in name:
            return title
    return name


def format_pages(pages):
    pages = sorted(set(pages))
    ranges = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(str(start) if start == prev else f"{start}\u2013{prev}")
            start = prev = p
    ranges.append(str(start) if start == prev else f"{start}\u2013{prev}")
    return ", ".join(ranges)


def format_clean_references(sources):
    groups = {}
    order = []
    for label in sources:
        path, page = parse_source(label)
        title = clean_title(path)
        if title not in groups:
            groups[title] = []
            order.append(title)
        if page is not None:
            groups[title].append(page)
    lines = []
    for title in order:
        pages = groups[title]
        if not pages:
            suffix = " (Table 1)" if "N/C Ratios" in title else ""
            lines.append(f"- {title}{suffix}")
        else:
            lines.append(f"- {title} (pp. {format_pages(pages)})")
    return "\n".join(lines)


def normalize_headers(report):
    lines = []
    for line in report.splitlines():
        stripped = line.strip()
        replaced = False
        for n, label in SECTION_LABELS.items():
            pattern = rf"^\*{{0,2}}{n}\.\s*{re.escape(label)}\s*:?(?:\*\*)?(.*)$"
            m = re.match(pattern, stripped, re.IGNORECASE)
            if m:
                rest = m.group(1).strip()
                lines.append(f"**{n}. {label}:**" + (f" {rest}" if rest else ""))
                replaced = True
                break
        if not replaced:
            lines.append(line)
    return "\n".join(lines)


def finalize_units(report):
    lines = []
    for line in report.splitlines():
        if "Perimeter" in line:
            idx = line.find("Perimeter")
            head = line[:idx].replace("px2", "px²")
            tail = re.sub(r"px²|px2", "px", line[idx:])
            line = head + tail
        else:
            line = line.replace("px2", "px²")
        lines.append(line)
    return "\n".join(lines)


def finalize_safety(report):
    report = re.sub(r"(\d+(?:\.\d+)?)\s*µm", r"\1 px (uncalibrated)", report)
    report = report.replace("µm", " (uncalibrated pixel space)")
    report = re.sub(r"\.\.+", ".", report)
    return report


def finalize_directives(report):
    m6 = re.search(r"(?m)^\*{0,2}\s*6\.\s*Pathological Interpretation\s*:?(?:\*\*)?", report)
    m7 = re.search(r"(?m)^\*{0,2}\s*7\.\s*Retrieved Corpus References", report)
    if not (m6 and m7):
        return report
    body = report[m6.end() : m7.start()].strip()
    parts = _split_sentences(body)
    kept = [
        p
        for p in parts
        if not re.search(r"(?i)must state|report must|state this explicitly|must be explicitly", p)
    ]
    if not kept:
        return report
    return report[: m6.start()] + "**6. Pathological Interpretation:** " + " ".join(kept) + "\n\n" + report[m7.start() :]


def format_morphometrics_block(data):
    cells = data["rfdetr"]["cells"]
    if not cells:
        return "No per-cell morphometrics available."
    areas = [c["morphometrics"]["area_px"] for c in cells]
    perimeters = [c["morphometrics"]["perimeter_px"] for c in cells]
    circularities = [c["morphometrics"]["circularity"] for c in cells]

    def stats(values, fmt="{:.1f}"):
        return fmt.format(sum(values) / len(values)), fmt.format(min(values)), fmt.format(max(values))

    a_mean, a_min, a_max = stats(areas)
    p_mean, p_min, p_max = stats(perimeters)
    c_mean, c_min, c_max = stats(circularities, "{:.3f}")
    return (
        f"Cell Area (px²) mean={a_mean} px², range=[{a_min}, {a_max}] px²; "
        f"Cell Perimeter (px) mean={p_mean} px, range=[{p_min}, {p_max}] px; "
        f"Circularity Index (CI) mean={c_mean}, range=[{c_min}, {c_max}]."
    )


def finalize_morphometrics(report, data):
    m4 = re.search(r"(?m)^\*{0,2}\s*4\.\s*Quantitative Cytomorphometrics\s*:?(?:\*\*)?", report)
    m5 = re.search(r"(?m)^\*{0,2}\s*5\.\s*Diagnostic Classification & WHO Alignment", report)
    if not (m4 and m5):
        return report
    block = format_morphometrics_block(data)
    return report[: m4.start()] + "**4. Quantitative Cytomorphometrics:** " + block + "\n\n" + report[m5.start() :]


def format_differential_block(data):
    cells = data["rfdetr"]["cells"]
    total = len(cells)
    benign = sum(1 for c in cells if c["rfdetr_segmentation"]["class"].lower() == "benign")
    blasts = total - benign
    pct_benign = (benign / total * 100) if total else 0.0
    pct_blasts = (blasts / total * 100) if total else 0.0
    threshold = (
        "Blast Threshold: >=20% (consistent with an acute leukaemia picture per WHO/ICC; further work-up advised)"
        if pct_blasts >= 20.0
        else "Blast Threshold: <20% (consistent with a non-neoplastic / benign profile)"
    )
    return "\n".join(
        [
            f"- Total Cells Analyzed: {total}",
            f"- Benign Leukocytes: {benign} ({pct_benign:.1f}%)",
            f"- Precursor Blasts (Early / Pre / Pro): {blasts} ({pct_blasts:.1f}%)",
            f"- {threshold}",
        ]
    )


def finalize_differential(report, data):
    m3 = re.search(r"(?m)^\*{0,2}\s*3\.\s*Synoptic Cell Differential\s*:?(?:\*\*)?", report)
    m4 = re.search(r"(?m)^\*{0,2}\s*4\.\s*Quantitative Cytomorphometrics", report)
    if not (m3 and m4):
        return report
    block = format_differential_block(data)
    return report[: m3.start()] + "**3. Synoptic Cell Differential:**\n" + block + "\n\n" + report[m4.start() :]


def format_classification_block(data):
    vit = data["vit"]
    cells = data["rfdetr"]["cells"]
    total = len(cells)
    benign = sum(1 for c in cells if c["rfdetr_segmentation"]["class"].lower() == "benign")
    blasts = total - benign
    pct_blasts = (blasts / total * 100) if total else 0.0
    if vit["predicted_class"].lower() == "benign":
        framework = (
            "Non-neoplastic / Negative for Leukemia. Aligns with WHO-HEM5 criteria for non-neoplastic peripheral "
            "blood morphology (<20% blast threshold; absence of precursor B-cell lymphoblasts)."
        )
    else:
        framework = (
            "Neoplastic / Malignant. Aligns with WHO-HEM5 / ICC criteria for B-cell Acute Lymphoblastic Leukemia / "
            "Lymphoblastic Lymphoma (B-ALL/LBL); precursor B-cell lymphoblasts are present."
        )
    return "\n".join(
        [
            f"- Final Prediction: {vit['predicted_class'].upper()} (ViT Confidence: {vit['confidence'] * 100:.2f}%)",
            f"- Blast Burden: {blasts}/{total} ({pct_blasts:.1f}%) cells classified as precursor blasts (Early/Pre/Pro)",
            f"- Classification Framework: {framework}",
        ]
    )


def finalize_classification(report, data):
    if not data["rfdetr"]["cells"]:
        return report
    m5 = re.search(r"(?m)^\*{0,2}\s*5\.\s*Diagnostic Classification & WHO Alignment\s*:?(?:\*\*)?", report)
    m6 = re.search(r"(?m)^\*{0,2}\s*6\.\s*Pathological Interpretation", report)
    if not (m5 and m6):
        return report
    block = format_classification_block(data)
    return report[: m5.start()] + "**5. Diagnostic Classification & WHO Alignment:**\n" + block + "\n\n" + report[m6.start() :]


def load_pipeline_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.loads(fh.read())


def build_retriever(persist_dir, collection, top_k):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    vector_store = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    contexts = []
    seen = set()

    for query in BASELINE_QUERIES:
        for doc in vector_store.similarity_search(query, k=top_k):
            key = doc.page_content.strip()
            if key in seen:
                continue
            seen.add(key)
            contexts.append(doc)

    filter_where = {"$and": [{"category": "nc_ratio_table"}, {"chunk_type": "table_row"}]}
    rows = vector_store.get(where=filter_where, include=["documents", "metadatas"])
    for content, metadata in zip(rows["documents"], rows["metadatas"]):
        key = content.strip()
        if key in seen:
            continue
        seen.add(key)
        contexts.append(Document(page_content=content, metadata=metadata))

    return vector_store, contexts


def format_baseline_context(contexts, max_chars_per_doc=800, max_total_chars=6000):
    parts = []
    total = 0
    for doc in contexts:
        content = doc.page_content.strip()
        if not content:
            continue
        if len(content) > max_chars_per_doc:
            content = content[:max_chars_per_doc] + " [...]"
        if total + len(content) > max_total_chars:
            content = content[: max(0, max_total_chars - total)] + " [...]"
        source = doc.metadata.get("source", "?")
        page = doc.metadata.get("page")
        if page is not None:
            parts.append(f"[{source} | page {page}]\n{content}\n")
        else:
            parts.append(f"[{source}]\n{content}\n")
        total += len(content) + 40
        if total >= max_total_chars:
            break
    return "\n".join(parts)


def collect_sources(contexts):
    sources = []
    seen = set()
    for doc in contexts:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source} (page {page})" if page is not None else source
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def format_morphometrics_summary(data):
    rfdetr = data["rfdetr"]
    lines = []
    lines.append(f"Total cells detected (RF-DETR): {rfdetr['total_cells']}")
    lines.append(f"Overlapping/clumped cell pairs: {rfdetr['overlapping_pairs_count']}")
    for cell in rfdetr["cells"]:
        seg = cell["rfdetr_segmentation"]
        morph = cell["morphometrics"]
        lines.append(
            f"Cell {cell['cell_id']} [{seg['class']}] conf {seg['confidence']:.2f} | "
            f"Area {morph['area_px']} px2 | Perimeter {morph['perimeter_px']} px | "
            f"Circularity {morph['circularity']}"
        )
    if rfdetr["overlaps"]:
        lines.append("Overlap details:")
        for ov in rfdetr["overlaps"]:
            lines.append(
                f"  pair {ov['cell_pair']} ({ov['classes'][0]}/{ov['classes'][1]}) "
                f"IoU {ov['pairwise_iou']}"
            )
    return "\n".join(lines)


def summarize_morphometrics_stats(data):
    cells = data["rfdetr"]["cells"]
    if not cells:
        return "No per-cell morphometrics available."
    areas = [c["morphometrics"]["area_px"] for c in cells]
    perimeters = [c["morphometrics"]["perimeter_px"] for c in cells]
    circularities = [c["morphometrics"]["circularity"] for c in cells]
    return (
        f"Detected cell morphometric summaries over n={len(cells)} cells:\n"
        f"  Area (px2)      min {min(areas)}  max {max(areas)}  mean {sum(areas) / len(areas):.1f}\n"
        f"  Perimeter (px)  min {min(perimeters)}  max {max(perimeters)}  mean {sum(perimeters) / len(perimeters):.1f}\n"
        f"  Circularity     min {min(circularities):.3f}  max {max(circularities):.3f}  mean {sum(circularities) / len(circularities):.3f}"
    )


def find_area_outliers(cells, factor=3.0):
    if not cells:
        return []
    mean_area = sum(c["morphometrics"]["area_px"] for c in cells) / len(cells)
    return [c for c in cells if c["morphometrics"]["area_px"] > factor * mean_area]


def format_differential_summary(data):
    cells = data["rfdetr"]["cells"]
    total = len(cells)
    benign = sum(1 for c in cells if c["rfdetr_segmentation"]["class"].lower() == "benign")
    blasts = total - benign
    pct_benign = (benign / total * 100) if total else 0.0
    pct_blasts = (blasts / total * 100) if total else 0.0
    first = (
        f"Total cells evaluated: {total} | Benign: {benign} ({pct_benign:.1f}%) | "
        f"Blasts (Early/Pre/Pro): {blasts} ({pct_blasts:.1f}%)"
    )
    second = (
        "Blasts >=20%, consistent with an acute leukaemia picture (WHO/ICC); further work-up advised."
        if pct_blasts >= 20.0
        else "Blasts <20%, consistent with a non-acute / benign picture."
    )
    return first + "\n" + second


def format_overlap_analysis(data):
    rfdetr = data["rfdetr"]
    cells = rfdetr["cells"]
    overlaps = rfdetr.get("overlaps", [])
    lines = [f"Overlapping/clumped cell pairs reported by RF-DETR: {rfdetr['overlapping_pairs_count']}"]
    for ov in overlaps:
        lines.append(
            f"  pair {ov['cell_pair']} ({ov['classes'][0]}/{ov['classes'][1]}) IoU {ov['pairwise_iou']}"
        )
    outliers = find_area_outliers(cells)
    if outliers:
        mean_area = sum(c["morphometrics"]["area_px"] for c in cells) / len(cells)
        outlier_desc = "; ".join(
            f"Cell {c['cell_id']} (area {c['morphometrics']['area_px']} px2)" for c in outliers
        )
        lines.append(f"Area outliers (>3x mean {mean_area:.1f} px2): {outlier_desc}")
        lines.append(
            "Cross-reference these outlier cells against the overlap pairs: a markedly enlarged "
            "contour most likely represents an unseparated cell aggregate/clump rather than a "
            "single giant blast; the report must state this explicitly in the Interpretation."
        )
    else:
        lines.append("No area outliers (>3x mean) detected.")
    return "\n".join(lines)


def format_vit_summary(data):
    vit = data["vit"]
    probs = ", ".join(f"{k}: {v * 100:.2f}%" for k, v in vit["probabilities"].items())
    return (
        f"ViT classification of the smear (on the original image): {vit['predicted_class'].upper()} "
        f"(confidence {vit['confidence'] * 100:.2f}%)\n"
        f"Full probability distribution: {probs}"
    )


def extract_baseline_record(contexts, cell_type):
    for doc in contexts:
        if doc.metadata.get("chunk_type") == "table_row":
            content = doc.page_content
            if f"Cell type: {cell_type}" in content:
                return content
    return None


def infer_baseline_row(data):
    predicted = data["vit"]["predicted_class"].lower()
    return "Lymphoblast" if predicted in MALIGNANT_CLASSES else "Lymphocyte"


def build_prompt(data, baseline_context, baseline_record):
    predicted = data["vit"]["predicted_class"].lower()
    baseline_row = infer_baseline_row(data)

    if predicted == "benign":
        clinical_framework = (
            "CLINICAL FRAMEWORK (pre-computed from the ViT output - do not override):\n"
            "The ViT model classified this smear as BENIGN (predominantly mature leukocytes). Your task is to write "
            "a report confirming a non-neoplastic, healthy morphology. Do not use acute leukemia diagnostic codes."
        )
    else:
        clinical_framework = (
            "CLINICAL FRAMEWORK (pre-computed from the ViT output - do not override):\n"
            f"The ViT model classified this smear as {predicted.upper()} (B-cell Acute Lymphoblastic Leukemia / "
            "precursor lymphoblasts). Your task is to write a report confirming a malignant, neoplastic morphology "
            "aligning with WHO B-ALL/LBL criteria. Do not describe the smear as benign or non-neoplastic."
        )

    system = f"""You are an expert hematopathologist generating a standardized peripheral blood smear synoptic report.

{clinical_framework}

RULES:
1. NEVER label pixel-area measurements as micrometers (µm). Explicitly use 'px²' for Area and 'px' for Perimeter (Perimeter is a length, so 'px' only, never 'px²').
2. Only discuss metrics provided in the findings (Area, Perimeter, Circularity, Overlaps). DO NOT claim N/C ratio evaluation unless explicit nuclear and cytoplasmic measurements are provided.
3. If overlapping/clumped cells or extreme area outliers exist (e.g., area > 3x mean), comment in the Interpretation whether this represents cell aggregation/clumping rather than a single giant blast.
4. Provide a clear 'Differential Summary' (percentage of Benign vs Blast cells).
5. Base every statement only on the patient-derived findings and the retrieved reference context. If a required element is unavailable, say so explicitly instead of inventing it.
6. Finish the report COMPLETELY, including all reference citations in the final section; never truncate the output.
7. Do not copy raw retrieved text verbatim; paraphrase, except exact confidence figures and reference values.
8. Distinguish strictly between PATIENT-DERIVED measurements (imaging pipeline) and ESTABLISHED CLINICAL BASELINES (retrieved reference table).
9. Keep Section 5 strictly limited to diagnostic categorization and formal WHO-HEM5 criteria; it MUST agree with the CLINICAL FRAMEWORK above.
10. Keep Section 6 focused on qualitative cytomorphological narrative; it MUST agree with the CLINICAL FRAMEWORK above. DO NOT repeat the ViT confidence score or duplicate sentences from Section 5.
11. Format references using clean document titles and page numbers; do not output raw Windows filesystem paths.
12. NEVER write 'µm' (micrometers), physical cell-size estimates, or pixel-to-micron conversions; report sizes only in pixel space (px / px²).
13. NEVER state counts or percentages that are not given in the findings, and never report percentages above 100%.
14. In Section 4 you MUST output the exact Area (px²), Perimeter (px), and Circularity Index numbers (mean and range) given in the findings. NEVER skip, drop, or omit these numbers."""

    baseline_block = (
        f"APPLICABLE REFERENCE BASELINE for lineage \"{baseline_row}\":\n{baseline_record}"
        if baseline_record
        else f"APPLICABLE REFERENCE BASELINE for lineage \"{baseline_row}\": not found in retrieval - state as unavailable."
    )

    user = f"""PATIENT-DERIVED FINDINGS (from the imaging pipeline)
{format_vit_summary(data)}

{format_morphometrics_summary(data)}

{summarize_morphometrics_stats(data)}

DIFFERENTIAL SUMMARY
{format_differential_summary(data)}

CLUMPING / OVERLAP ANALYSIS
{format_overlap_analysis(data)}

MICROSCOPIC CALIBRATION / SCALE NOTE
All morphometrics are reported in image pixel space (px, px2). No optical micron conversion factor is applied. No N/C ratio calculation exists because cell nuclei are not separately segmented; nuclear/cytoplasmic boundary data are NOT available.

{baseline_block}

RETRIEVED REFERENCE CONTEXT (WHO 5th edition / ICC / ICH-ISHBT synoptic template)
{baseline_context}

INSTRUCTION
The ViT classified this specimen as {predicted.upper()} (confidence {data['vit']['confidence'] * 100:.2f}%). Write the complete report now using EXACTLY this section order:

**1. Specimen / Clinical Indication:** Peripheral Blood Smear
**2. Diagnostic Technique & Interpretability:** Strictly two short bullets: 'Segmentation: RF-DETR' and 'Classification: Vision Transformer (ViT, confidence: {data['vit']['confidence'] * 100:.2f}%)'. No other content.
**3. Synoptic Cell Differential:** Bullets: 'Total Cells Analyzed', 'Benign Leukocytes (count, %)', 'Precursor Blasts (Early / Pre / Pro) (count, %)', and the blast-threshold implication - from the DIFFERENTIAL SUMMARY. Always include the percentages.
**4. Quantitative Cytomorphometrics:** You MUST include the exact numbers: Cell Area (px2) mean and range; Cell Perimeter (px) mean and range; Circularity Index (CI) mean and range; then the Clumping / Overlap Analysis with area-outlier correlation (from CLUMPING / OVERLAP ANALYSIS). Never omit the Area/Perimeter/Circularity numbers.
**5. Diagnostic Classification & WHO Alignment:** Final Prediction + ViT confidence; Classification Framework that MUST match the CLINICAL FRAMEWORK in the system prompt. STRICTLY diagnostic categorization and formal WHO-HEM5 criteria, nothing else.
**6. Pathological Interpretation:** A qualitative cytomorphological narrative that integrates ONLY the provided metrics, the outlier/clumping analysis, and the applicable lineage baseline. It MUST match the CLINICAL FRAMEWORK (malignant narrative for Early/Pre/Pro; benign narrative for Benign). DO NOT repeat the ViT confidence score and DO NOT duplicate sentences from Section 5.
**7. Retrieved Corpus References:** List the retrieved documents as clean clinical titles with page numbers.

Be precise and concise; write in a formal clinical consulting tone. Do not truncate."""

    return system, user


def generate_report(system, user, llm):
    return llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content


def finalize_references(report, sources):
    refs = format_clean_references(sources)
    match = re.search(r"(?m)^\*{0,2}\s*7\.\s*Retrieved Corpus References\s*:?(?:\*\*)?", report)
    if match:
        head = report[: match.start()].rstrip()
    else:
        head = report.rstrip()
    return head + "\n\n**7. Retrieved Corpus References:**\n" + refs + "\n"


def _split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"*])", text.strip()) if s.strip()]


def dedupe_cross_sections(report):
    m5 = re.search(r"(?m)^\*{0,2}\s*5\.\s*Diagnostic Classification & WHO Alignment\s*:?(?:\*\*)?", report)
    m6 = re.search(r"(?m)^\*{0,2}\s*6\.\s*Pathological Interpretation\s*:?(?:\*\*)?", report)
    m7 = re.search(r"(?m)^\*{0,2}\s*7\.\s*Retrieved Corpus References", report)
    if not (m5 and m6 and m7):
        return report
    s5_body = report[m5.end() : m6.start()].strip()
    s6_body = report[m6.end() : m7.start()].strip()
    s5_sentences = _split_sentences(s5_body)
    s6_sentences = _split_sentences(s6_body)
    if not s5_sentences or not s6_sentences:
        return report

    def normalize(s):
        return re.sub(r"[^a-z0-9%<>=]", "", s.lower())

    s5_norm = [normalize(s) for s in s5_sentences]
    kept = []
    removed = 0
    for i, sentence in enumerate(s6_sentences):
        duplicate = i > 0 and any(
            difflib.SequenceMatcher(None, normalize(sentence), ref).ratio() >= 0.70
            for ref in s5_norm
        )
        if duplicate:
            removed += 1
        else:
            kept.append(sentence)
    if not kept or removed == 0:
        return report
    return (
        report[: m6.start()]
        + "**6. Pathological Interpretation:** "
        + " ".join(kept)
        + "\n\n"
        + report[m7.start() :]
    )


def finalize_clumping(report, data):
    rfdetr = data["rfdetr"]
    cells = rfdetr["cells"]
    outliers = find_area_outliers(cells)
    sentence = f"Overlapping/clumped cell pairs: {rfdetr['overlapping_pairs_count']} detected."
    if outliers:
        mean_area = sum(c["morphometrics"]["area_px"] for c in cells) / len(cells)
        outlier_desc = "; ".join(
            f"Cell {c['cell_id']} ({c['morphometrics']['area_px']:,.1f} px2)" for c in outliers
        )
        sentence += (
            f" Area outlier observed at {outlier_desc} (>3x mean {mean_area:,.1f} px2), "
            "consistent with multi-cell aggregation/clumping rather than blast gigantism."
        )
    else:
        sentence += " No area outliers (>3x the mean) detected."
    start = report.find("4. Quantitative Cytomorphometrics")
    end = report.find("5. Diagnostic")
    if start == -1 or end == -1:
        return report
    section4 = report[start:end].strip()
    sentence_parts = re.split(r"(?<=[.!?])\s+", section4)
    section4 = sentence_parts[0]
    for part in sentence_parts[1:]:
        if re.search(r"(?i)clump|overlap|aggregat|outlier", part):
            break
        section4 += " " + part
    section4 = section4.rstrip()
    if section4.endswith("**"):
        section4 = section4[:-2].rstrip()
        
    return report[:start] + section4 + f"\n\n  Clumping / Overlap Analysis:\n{sentence}\n" + report[end:].lstrip()


def save_report(report_markdown, sources, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(report_markdown)
    payload = {
        "report_markdown": report_markdown,
        "retrieved_sources": sources,
    }
    sidecar = output_path.with_suffix(".json")
    with open(sidecar, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return sidecar


def main():
    parser = argparse.ArgumentParser(description="Generate an ICH-ISHBT synoptic report via MedGemma RAG")
    parser.add_argument("--json", required=True, help="Path to the Step A pipeline JSON")
    parser.add_argument("--output", default=None, help="Output .md path (default: working-outputs/<stem>_synoptic_report.md)")
    parser.add_argument("--top-k", type=int, default=4, help="Retrieved docs per baseline query")
    parser.add_argument("--persist-dir", default=str(DB_DIR), help="ChromaDB persistence directory")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="ChromaDB collection name")
    parser.add_argument("--model", default=GENERATION_MODEL, help="Ollama generation model")
    args = parser.parse_args()

    data = load_pipeline_json(args.json)
    print(f"Loaded pipeline JSON: {data['image_path']}")
    print(f"ViT prediction: {data['vit']['predicted_class'].upper()} ({data['vit']['confidence'] * 100:.2f}%)")

    print("Retrieving from ChromaDB...")
    _, contexts = build_retriever(args.persist_dir, args.collection, args.top_k)
    baseline_context = format_baseline_context(contexts)
    sources = collect_sources(contexts)
    baseline_row = infer_baseline_row(data)
    baseline_record = extract_baseline_record(contexts, baseline_row)

    system, user = build_prompt(data, baseline_context, baseline_record)

    print(f"Generating report with {args.model}...")
    llm = ChatOllama(
        model=args.model,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
        num_predict=4096,
        num_ctx=8192,
        repeat_penalty=1.3,
        repeat_last_n=64,
    )
    report_markdown = generate_report(system, user, llm)
    report_markdown = finalize_references(report_markdown, sources)
    report_markdown = finalize_differential(report_markdown, data)
    report_markdown = finalize_classification(report_markdown, data)
    report_markdown = finalize_morphometrics(report_markdown, data)
    report_markdown = finalize_clumping(report_markdown, data)
    report_markdown = dedupe_cross_sections(report_markdown)
    report_markdown = normalize_headers(report_markdown)
    report_markdown = finalize_units(report_markdown)
    report_markdown = finalize_safety(report_markdown)
    report_markdown = finalize_directives(report_markdown)

    if args.output:
        output_path = Path(args.output)
    else:
        stem = Path(args.json).stem.replace("_pipeline", "")
        output_path = OUTPUT_DIR / f"{stem}_synoptic_report.md"

    sidecar = save_report(report_markdown, sources, output_path)
    print(f"Report saved to: {output_path}")
    print(f"JSON (report + sources) saved to: {sidecar}")
    print(f"Retrieved sources ({len(sources)}):")
    for src in sources:
        print(f"  - {src}")


if __name__ == "__main__":
    main()
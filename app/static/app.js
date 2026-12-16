"use strict";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const fileInfo = document.getElementById("file-info");
const patientName = document.getElementById("patient-name");
const btnProcess = document.getElementById("btn-process");
const processStatus = document.getElementById("process-status");
const resultsCard = document.getElementById("results-card");
const reportCard = document.getElementById("report-card");
const inputPreview = document.getElementById("input-preview");
const segmentedPreview = document.getElementById("segmented-preview");
const metaLine = document.getElementById("meta-line");
const morphTable = document.getElementById("morph-table");
const classBadge = document.getElementById("class-badge");
const summaryTable = document.getElementById("summary-table");
const reportBody = document.getElementById("report-body");
const btnPrint = document.getElementById("btn-print");
const btnReset = document.getElementById("btn-reset");
const serverStatus = document.getElementById("server-status");
const patientSelect = document.getElementById("patient-select");
const historyStatus = document.getElementById("history-status");
const patientDetails = document.getElementById("patient-details");

let currentFile = null;

function setStatus(el, text, isErr) {
  el.textContent = text || "";
  el.classList.toggle("err", !!isErr);
}
function show(el) { el.classList.remove("hidden"); }
function hide(el) { el.classList.add("hidden"); }
function escapeHtml(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}
function fmtDate(value) {
  if (!value) return "";
  const d = new Date(value);
  return isNaN(d.getTime()) ? String(value) : d.toLocaleString();
}
function refreshButton() {
  btnProcess.disabled = !(currentFile && patientName.value.trim());
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});
patientName.addEventListener("input", refreshButton);

function selectFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus(processStatus, "Please choose a JPG or PNG image.", true);
    return;
  }
  currentFile = file;
  hide(resultsCard);
  hide(reportCard);
  fileInfo.textContent = `${file.name}  (${(file.size / 1024).toFixed(1)} KB)`;
  show(fileInfo);
  setStatus(processStatus, "");
  refreshButton();
}

btnProcess.addEventListener("click", async () => {
  if (!currentFile) return;
  btnProcess.disabled = true;
  setStatus(processStatus, "Uploading and running RF-DETR segmentation (first run loads the model, please wait)...");
  try {
    const form = new FormData();
    form.append("file", currentFile);
    form.append("patient_name", patientName.value.trim());
    const resp = await fetch("/api/v1/process_smear", { method: "POST", body: form });
    if (!resp.ok) throw new Error(await resp.text());
    const record = await resp.json();
    render(record);
    show(resultsCard);
    show(reportCard);
    setStatus(processStatus, "Done.");
    loadPatients();
    resultsCard.scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    setStatus(processStatus, `Processing failed: ${err.message}`, true);
    btnProcess.disabled = false;
  }
});

function render(record) {
  const m = record.morphometrics || {};

  metaLine.innerHTML =
    `<strong>Analysis id:</strong> ${record.analysis_id || "—"} &nbsp;·&nbsp; ` +
    `<strong>Patient id:</strong> ${record.patient_id || "—"}` +
    (record.created_at ? ` &nbsp;·&nbsp; <strong>Created:</strong> ${record.created_at}` : "");

  inputPreview.src = record.image_url || "";
  if (record.segmented_image_url) {
    segmentedPreview.src = record.segmented_image_url;
    segmentedPreview.closest("figure").classList.remove("hidden");
  } else {
    segmentedPreview.removeAttribute("src");
    segmentedPreview.closest("figure").classList.add("hidden");
  }

  const cells = m.cells || [];
  let rows = '<tr><th>Cell</th><th>Class</th><th>Area (px²)</th><th>Perimeter (px)</th><th>Circularity</th></tr>';
  if (cells.length === 0) {
    rows += '<tr><td colspan="5" style="text-align:left;color:#5b6b80;">No cells detected.</td></tr>';
  }
  for (const c of cells) {
    rows += `<tr>
      <td>${c.cell_id}</td>
      <td>${c["class"]} (${(c.confidence * 100).toFixed(0)}%)</td>
      <td>${Number(c.area_px).toLocaleString()}</td>
      <td>${Number(c.perimeter_px).toLocaleString()}</td>
      <td>${c.circularity}</td>
    </tr>`;
  }
  morphTable.innerHTML = rows;

  const label = (record.vit_classification || "—").toUpperCase();
  const conf = record.vit_confidence != null ? (record.vit_confidence * 100).toFixed(2) + "%" : "—";
  const benign = label === "BENIGN";
  classBadge.textContent = `${label}  ·  confidence ${conf}`;
  classBadge.style.background = benign ? "#e6f4ea" : "#fdeeea";
  classBadge.style.color = benign ? "#1b873f" : "#b3261e";

  summaryTable.innerHTML =
    `<tr><td>Total cells</td><td>${m.total_cells ?? "—"}</td></tr>` +
    `<tr><td>Overlapping pairs</td><td>${m.overlapping_pairs ?? "—"}</td></tr>` +
    `<tr><td>Mean area (px²)</td><td>${m.mean_area_px != null ? Number(m.mean_area_px).toLocaleString() : "—"}</td></tr>` +
    `<tr><td>Mean perimeter (px)</td><td>${m.mean_perimeter_px != null ? Number(m.mean_perimeter_px).toLocaleString() : "—"}</td></tr>` +
    `<tr><td>Mean circularity</td><td>${m.mean_circularity ?? "—"}</td></tr>`;

  reportBody.textContent = record.synoptic_report || "No report generated.";
}

btnPrint.addEventListener("click", () => window.print());
btnReset.addEventListener("click", () => window.location.reload());

async function loadPatients() {
  try {
    const resp = await fetch("/api/v1/patients");
    if (!resp.ok) throw new Error(await resp.text());
    const { patients } = await resp.json();
    if (!patients || !patients.length) {
      patientSelect.innerHTML = '<option value="">No patients stored yet</option>';
      return;
    }
    patientSelect.innerHTML = '<option value="">Select a patient&hellip;</option>' +
      patients.map((p) => (
        `<option value="${escapeHtml(p.id)}">${escapeHtml(p.patient_name)} &mdash; ${escapeHtml(fmtDate(p.created_at))}</option>`
      )).join("");
  } catch (err) {
    patientSelect.innerHTML = '<option value="">Failed to load patients</option>';
    setStatus(historyStatus, `Could not load patients: ${err.message}`, true);
  }
}

patientSelect.addEventListener("change", async () => {
  const id = patientSelect.value;
  patientDetails.innerHTML = "";
  if (!id) return;
  setStatus(historyStatus, "Loading patient record\u2026");
  try {
    const resp = await fetch(`/api/v1/patients/${encodeURIComponent(id)}`);
    if (!resp.ok) throw new Error(await resp.text());
    const { patient, analyses } = await resp.json();
    renderPatient(patient, analyses || []);
    setStatus(historyStatus, "");
  } catch (err) {
    setStatus(historyStatus, `Failed to load record: ${err.message}`, true);
  }
});

function renderPatient(patient, analyses) {
  const header =
    `<div class="meta"><strong>Patient:</strong> ${escapeHtml(patient.patient_name)}` +
    ` &nbsp;&middot;&nbsp; <strong>ID:</strong> ${escapeHtml(patient.id)}` +
    (patient.created_at ? ` &nbsp;&middot;&nbsp; <strong>Registered:</strong> ${escapeHtml(fmtDate(patient.created_at))}` : "") +
    `</div>`;
  if (!analyses.length) {
    patientDetails.innerHTML = header + '<p class="status">No smear analyses stored for this patient.</p>';
    return;
  }
  patientDetails.innerHTML = header + analyses.map((a, i) => renderAnalysis(a, i + 1)).join("");
}

function renderAnalysis(a, n) {
  const m = a.morphometrics || {};
  const label = (a.vit_classification || "\u2014").toUpperCase();
  const conf = a.vit_confidence != null ? (a.vit_confidence * 100).toFixed(2) + "%" : "\u2014";
  const benign = label === "BENIGN";
  const badgeStyle = benign ? "background:#e6f4ea;color:#1b873f;" : "background:#fdeeea;color:#b3261e;";
  const images = `
    <div class="image-map">
      <figure>
        <figcaption>Input smear</figcaption>
        <img class="overlay" src="${escapeHtml(a.input_image_url || "")}" alt="Input smear">
      </figure>
      <div class="map-arrow">&rarr;</div>
      <figure${a.segmented_image_url ? "" : ' class="hidden"'}>
        <figcaption>Segmented output</figcaption>
        <img class="overlay" src="${escapeHtml(a.segmented_image_url || "")}" alt="Segmented output">
      </figure>
    </div>`;
  return `
    <div class="record">
      <div class="meta">
        <strong>Analysis ${n}</strong>${a.created_at ? ` &nbsp;&middot;&nbsp; ${escapeHtml(fmtDate(a.created_at))}` : ""}
        &nbsp;&middot;&nbsp; <span class="badge" style="${badgeStyle}">${escapeHtml(label)} &middot; ${conf}</span>
      </div>
      ${images}
      <table class="table">
        <tr><td>Total cells</td><td>${m.total_cells ?? "\u2014"}</td></tr>
        <tr><td>Overlapping pairs</td><td>${m.overlapping_pairs ?? "\u2014"}</td></tr>
        <tr><td>Mean area (px\u00b2)</td><td>${m.mean_area_px != null ? Number(m.mean_area_px).toLocaleString() : "\u2014"}</td></tr>
        <tr><td>Mean perimeter (px)</td><td>${m.mean_perimeter_px != null ? Number(m.mean_perimeter_px).toLocaleString() : "\u2014"}</td></tr>
        <tr><td>Mean circularity</td><td>${m.mean_circularity ?? "\u2014"}</td></tr>
      </table>
      <div class="report">${escapeHtml(a.synoptic_report || "No report stored.")}</div>
    </div>`;
}

loadPatients();

fetch("/health").then((r) => r.json()).then((j) => {
  serverStatus.textContent = `Server: ${j.service} · ${j.status}`;
}).catch(() => {
  serverStatus.textContent = "Server unreachable";
});

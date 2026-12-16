# ALL-ViT: A Segmentation-Grounded Vision Transformer and Retrieval-Augmented Reporting Pipeline for Acute Lymphoblastic Leukemia Classification

\<p align="center">   \<strong>Automated ALL Classification from Peripheral Blood Smear Images\</strong> \</p>

\<p align="center">   \<em>RF-DETR-Seg · Vision Transformer · Swin Transformer · Grad-CAM · Attention Rollout · RAG · MedGemma\</em> \</p>

---

## 1. Overview

**ALL-ViT** is an integrated deep learning research framework for Acute Lymphoblastic Leukemia (ALL) classification from peripheral blood smear images.

The framework combines white blood cell (WBC) segmentation, transformer-based image classification, explainability analysis, external localization evaluation, and retrieval-augmented report generation into a unified pipeline.

The primary objective is to reduce the influence of irrelevant image backgrounds, investigate the spatial localization of model activations, and incorporate relevant hematopathology knowledge into structured report generation.

The framework consists of five major components:

1. **WBC Segmentation:** RF-DETR-Seg-Medium detects and segments WBC regions.
2. **Background Suppression:** Predicted instance masks are combined to generate multi-cell cutout images with black backgrounds.
3. **ALL Classification:** ViT-Base/16 serves as the primary classifier, while Swin-B provides a comparative transformer architecture.
4. **Explainability and Localization:** Grad-CAM and attention rollout are used to investigate model activation patterns and their overlap with cellular regions.
5. **Retrieval-Augmented Reporting:** A RAG pipeline integrated with MedGemma generates structured hematopathology-oriented reports.

## 2. Proposed Architecture

The overall ALL-ViT workflow is illustrated below:

```text
Peripheral Blood Smear Images
            |
            v
     RF-DETR-Seg-Medium
            |
            v
   WBC Instance Segmentation
            |
            v
    Combined Binary Masks
            |
            v
 Background Suppression
            |
            v
 Multi-Cell Segmented Cutouts
            |
            v
     Image Classification
            |
       +----+----+
       |         |
       v         v
   ViT-Base/16  Swin-B
   (Primary)   (Comparative)
       |         |
       +----+----+
            |
            v
     Classification Results
            |
            v
  Grad-CAM and Attention Rollout
            |
            v
     Localization Analysis

Classification Results + Image Analysis
            |
            v
     Retrieval-Augmented Generation
            |
            v
         MedGemma
            |
            v
   Structured Synoptic Report
```

### 2.1 WBC Segmentation and Background Suppression

RF-DETR-Seg-Medium is employed to identify and segment WBC regions in peripheral blood smear images.

The predicted instance masks are combined into a single binary mask for each original image. The combined mask is applied to the RGB image, preserving detected cellular regions while setting the surrounding background pixels to black.

Multiple detected WBC regions are retained in a single output image rather than being cropped into separate individual-cell images.

### 2.2 Transformer-Based Classification

The segmentation-derived cutouts are used to train two transformer-based classification models:

| Model       | Role                   | Architecture                  |
| ----------- | ---------------------- | ----------------------------- |
| ViT-Base/16 | Primary classifier     | Global self-attention         |
| Swin-B      | Comparative classifier | Shifted-window self-attention |

Both models classify images into four categories:

- Benign
- Early
- Pre
- Pro

### 2.3 Explainability and Localization

Two explainability techniques are incorporated:

- **Grad-CAM:** Generates class-discriminative activation maps to investigate the spatial regions associated with model predictions.
- **Attention Rollout:** Aggregates attention information across transformer layers to investigate token-level spatial relationships. It is implemented for the ViT model.

Internal localization analysis evaluates activation overlap with the segmentation masks. An additional external localization experiment uses the BCCD dataset and annotated WBC bounding boxes to investigate model activation within annotated cellular regions.

The BCCD experiment evaluates WBC localization behaviour; it does not evaluate external ALL subtype classification.

### 2.4 Retrieval-Augmented Report Generation

The reporting component combines a hematopathology-oriented knowledge corpus, vector retrieval, and MedGemma.

The knowledge corpus includes selected WHO classification material, international consensus classification material, peripheral blood smear reporting guidance, and supporting hematopathology references.

Retrieved information is used to provide contextual knowledge for generating structured synoptic reports.

The generated reports are evaluated using an LLM-as-a-judge approach. This evaluation represents an initial automated assessment and does not constitute clinical validation.

## 3. Experimental Results

### 3.1 ALL Classification Performance

The final classification experiment uses 7,487 segmentation-derived images, divided into training, validation, and test subsets.

| Dataset split | Number of images |
| ------------- | ---------------: |
| Training      |            5,615 |
| Validation    |            1,123 |
| Testing       |              749 |
| **Total**     |        **7,487** |

The held-out test-set results are summarized below:

| Metric          | ViT-Base/16 | Swin-B |
| --------------- | ----------: | -----: |
| Accuracy        |      99.73% | 99.73% |
| Macro-Precision |      99.74% | 99.74% |
| Macro-Recall    |      99.72% | 99.72% |
| Macro-F1        |      99.73% | 99.73% |

Both transformer architectures achieved comparable classification performance on the final segmentation-derived test set.

### 3.2 RF-DETR-Seg-Medium Test Performance

| Metric       | Test result |
| ------------ | ----------: |
| Mask mAP\@50 |      0.8561 |
| Precision    |      0.8675 |
| Recall       |      0.8467 |
| F1-score     |      0.8540 |

### 3.3 External Localization Evaluation

The BCCD dataset is used for an additional WBC localization evaluation using annotated bounding boxes.

| Localization metric                 |    ViT |          Swin-B |
| ----------------------------------- | -----: | --------------: |
| Mean Grad-CAM-in-box ratio          | 24.56% |           8.87% |
| Mean Grad-CAM enrichment            |  2.08× |           0.72× |
| Mean attention rollout-in-box ratio | 19.28% | Not implemented |

These results indicate differences in activation localization behaviour between the two architectures. They should not be interpreted as external ALL classification performance.

### 3.4 RAG Report Evaluation

The retrieval-augmented reporting pipeline was evaluated on 190 generated reports using an LLM-as-a-judge approach.

| Evaluation measure          |   Result |
| --------------------------- | -------: |
| Number of reports evaluated |      190 |
| Mean judge score            | 3.81 / 5 |

This represents an initial automated evaluation of report quality rather than independent clinical validation.

## 4. Dataset Information

### 4.1 Classification Dataset

The classification dataset consists of four categories of peripheral blood smear images:

| Class     | Number of images |
| --------- | ---------------: |
| Benign    |            1,574 |
| Early     |            2,056 |
| Pre       |            2,005 |
| Pro       |            1,852 |
| **Total** |        **7,487** |

The dataset was derived from publicly available ALL image data and processed using RF-DETR-Seg-Medium. Original class labels were preserved during dataset preparation, with manual correction of class-folder inconsistencies where required.

### 4.2 External Localization Dataset

The BCCD dataset is used separately for external WBC localization analysis. Its annotations provide bounding boxes for WBCs, RBCs, and platelets. Only WBC bounding boxes are used for the reported localization evaluation.

**Note:** The original datasets and trained model weights are not included in this repository unless explicitly provided. Refer to the original dataset sources and their respective licenses before reuse.

## 5. Repository Structure

```text
ALL-ViT/
│
├── batch_eval.py
├── BCCD_External_Generalization_Evaluation.ipynb
├── bridge_pipeline.py
├── build_rag_db.py
├── database.py
├── dataset-conversion.ipynb
├── evaluation_results.csv
├── evaluator.py
├── generate_synoptic_report.py
├── main.py
├── MedGemma Response Evaluation.ipynb
├── requirements.txt
├── start_app.bat
│
├── app/
│   ├── api.py
│   ├── schemas.py
│   ├── services.py
│   ├── __init__.py
│   │
│   └── static/
│       ├── app.css
│       ├── app.js
│       └── index.html
│
├── bccd_localization_results/
│   ├── bccd_failed_images.csv
│   ├── bccd_localization_results.csv
│   └── bccd_localization_summary.csv
│
├── corpus/
│   ├── 1-Fifth-Edition-of-WHO-Classification.pdf
│   ├── 2-International-Consensus-Classificaton-of-Myeloid-Neoplasms.pdf
│   ├── 3-Synoptic-Reporting-of-Peripheral-Blood-Smears.pdf
│   ├── 4-nc_ratios_table.md
│   └── 5-Flow-Cytometry-of-BLL-cells.pdf
│
└── IPython-notebook-files/
    ├── dataset-conversion.ipynb
    ├── rf-detr-b-all-segmentation.ipynb
    ├── rf-detr-seg-colab-optimized.ipynb
    ├── vit-swin-b-all-classification-merged-segmented-dataset.ipynb
    ├── vit_swin_b_all_classification_merged_segmented_dataset_split_verified.ipynb
    ├── vit_swin_b_all_classification_segmented_dataset.ipynb
    └── yolo26m-seg-colab-optimized.ipynb
```

### Main Files and Their Functions

| File                                            | Description                                                    |
| ----------------------------------------------- | -------------------------------------------------------------- |
| `main.py`                                       | Main application entry point                                   |
| `bridge_pipeline.py`                            | Connects classification and reporting pipeline components      |
| `build_rag_db.py`                               | Builds the retrieval-augmented knowledge database              |
| `generate_synoptic_report.py`                   | Generates structured synoptic reports                          |
| `database.py`                                   | Database-related operations                                    |
| `batch_eval.py`                                 | Batch evaluation workflow                                      |
| `evaluator.py`                                  | Report or evaluation-related processing                        |
| `app/api.py`                                    | Application API endpoints                                      |
| `app/services.py`                               | Application service functions                                  |
| `app/static/`                                   | Web interface assets                                           |
| `BCCD_External_Generalization_Evaluation.ipynb` | External WBC localization evaluation                           |
| `MedGemma Response Evaluation.ipynb`            | Automated evaluation of generated reports                      |
| `IPython-notebook-files/`                       | Model training, dataset conversion, and experimental notebooks |
| `corpus/`                                       | Knowledge documents used by the RAG component                  |

## 6. Installation and Setup

### Prerequisites

The project uses Python and deep learning libraries for image segmentation, classification, and report generation.

The reporting pipeline additionally uses local language-model inference and external or connected services where configured.

### Clone the Repository

```bash
git clone https://github.com/sanjaikumarv2004-ops/ALL-ViT-Acute-Lymphoblastic-Leukemia-Classification-from-Peripheral-Blood-Smears.git

cd ALL-ViT-Acute-Lymphoblastic-Leukemia-Classification-from-Peripheral-Blood-Smears
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** Install the appropriate PyTorch and CUDA versions for your hardware if required. The RF-DETR and transformer workflows may require GPU acceleration for practical execution.

## 7. Running the Application

On Windows, the application can be started using:

```bash
start_app.bat
```

Alternatively, depending on the application configuration, the FastAPI application can be launched using:

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Open the application in a browser at:

```text
http://localhost:8000
```

The application requires the relevant trained model weights, database configuration, and language-model services to be configured before all pipeline components can run successfully.

## 8. RAG Knowledge Base

The `corpus/` directory contains reference documents used to construct the retrieval database.

The knowledge base is built using document processing, embedding generation, and vector storage. The reporting workflow retrieves relevant information to provide context for MedGemma-generated reports.

The project uses:

- **Vector database:** ChromaDB
- **Embedding model:** `nomic-embed-text`
- **Language model:** MedGemma through Ollama
- **Retrieval framework:** LangChain

The exact model availability and local inference configuration depend on the user's environment.

## 9. Technologies Used

- Python
- PyTorch
- RF-DETR-Seg
- Vision Transformer (ViT-Base/16)
- Swin Transformer (Swin-B)
- Grad-CAM
- Attention Rollout
- OpenCV
- Pillow
- FastAPI
- LangChain
- ChromaDB
- Ollama
- MedGemma
- Supabase
- Groq

## 10. Limitations

- Classification performance has been evaluated using a single primary ALL dataset; broader external ALL subtype-classification validation is required.
- BCCD evaluation is limited to external WBC localization and does not establish ALL classification generalization.
- Explainability visualizations and localization metrics do not establish causal reliance on diagnostically relevant morphology.
- Generated reports have undergone automated evaluation but require independent hematopathologist assessment.
- The current reporting logic and morphometric analysis require further refinement before clinical application.

## 11. Future Work

Future development will focus on:

- Evaluating the framework on larger, multi-centre ALL datasets.
- Validating ALL subtype classification across different staining and imaging conditions.
- Improving segmentation robustness and cellular morphometric analysis.
- Conducting expert-based evaluation of generated synoptic reports.
- Refining the diagnostic logic and expanding the hematopathology knowledge corpus.
- Investigating the reliability and clinical relevance of model explanations.

## 12. Citation

If you use this project in academic work, please cite the associated research paper:

**ALL-ViT: A Segmentation-Grounded Vision Transformer and Retrieval-Augmented Reporting Pipeline for Acute Lymphoblastic Leukemia Classification from Peripheral Blood Smears.**

A formal citation and DOI can be added once the manuscript is published or a preprint is made available.

## 13. Data and Code Availability

The datasets and source code supporting this study are available from the corresponding author upon reasonable request.

## 14. Disclaimer

This project is intended for academic research and educational purposes. It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical assessment or hematopathological diagnosis.


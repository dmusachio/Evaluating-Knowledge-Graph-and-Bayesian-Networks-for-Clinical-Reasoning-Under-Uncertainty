# MED 262 Final Project: Knowledge Graph and Bayesian Network Augmentation for Clinical Reasoning

This project evaluates whether external knowledge graph evidence and pediatric Bayesian network evidence improve large language model performance on Script Concordance Test (SCT) questions. It compares prompt-only reasoning, automatic GraphRAG, selective GraphRAG, and Bayesian network augmentation using Qwen2.5-Instruct models.

The workflow is designed for **Google Colab with Google Drive storage**. It includes 174 SCT questions, with a predefined subset of 28 pediatric questions used for Bayesian network experiments. Models return a single integer from −2 to +2 and receive the corresponding normalized SCT partial-credit score.

> **Start here:** Create a folder named **`Med262FinalProject` directly inside Google Drive → My Drive**, then upload **all seven project files** into that folder. The supplied code uses `MED262FinalProject`; replace that folder name with `Med262FinalProject` everywhere it appears in the six workflow files before running them. Paths are case-sensitive.

## 1. Repository files

Use the following filenames without download or copy suffixes. Keep spelling, capitalization, underscores, and extensions as shown.

| File | Role |
| --- | --- |
| `01_Questions_To_Concepts.ipynb` | Normalize SCT scoring and extract clinical concepts using GPT-5 mini. |
| `02_KG_Extraction.ipynb` | Map concepts to PrimeKG and ClinGraph, retrieve and rank graph paths, and select relevant evidence. |
| `03_BN_To_Info.json` | Contains a complete Jupyter notebook: build and validate the pediatric Bayesian network, extract question evidence, and export BN context. |
| `04_GraphRag_Experiment_14B.ipynb` | Evaluate prompt only, automatic GraphRAG, and selective GraphRAG on all 174 questions. |
| `05_Bayesian_14B.ipynb` | Evaluate three BN augmentation conditions on the 28 pediatric questions. |
| `06_visualization_14B.ipynb` | Analyze results, calculate paired comparisons, and generate figures and tables. |
| `sct_cleaned_full.csv` | Input dataset containing question text and SCT answer scores. |

Despite the `_14B` suffix, files 04–06 are configured for **four model sizes: 1.5B, 3B, 7B, and 14B**.

### Opening file 03 in Colab

`03_BN_To_Info.json` is notebook-format JSON containing `cells`, `metadata`, and `nbformat`; it is not just a model configuration file. For Colab, rename a local copy to **`03_BN_To_Info.ipynb`**, then open that copy as a notebook. Changing the extension does not change its contents. The repository may retain the supplied `.json` filename.

## 2. CPU versus GPU: all six workflow files

Select the runtime **before** running a notebook. In Colab, use **Runtime → Change runtime type** and choose a CPU runtime or a GPU hardware accelerator as indicated below.

| Step | File | Runtime | Explanation |
| --- | --- | --- | --- |
| 01 | `01_Questions_To_Concepts.ipynb` | **CPU** | GPT-5 mini runs through the OpenAI API. Local work consists of data preparation, validation, and saving. |
| 02 | `02_KG_Extraction.ipynb` | **GPU** | BioLORD embeddings explicitly require CUDA in the supplied code. Keep the GPU runtime for the full notebook because later cells reuse the graph and embedding objects in memory. |
| 03 | `03_BN_To_Info.json`, opened as `.ipynb` | **CPU** | Bayesian network construction, pgmpy inference, validation, and information gain calculations run on CPU. The appended GPT-5 mini evidence extraction uses the API. |
| 04 | `04_GraphRag_Experiment_14B.ipynb` | **GPU** | Runs Qwen2.5 locally with bitsandbytes 4-bit quantization and explicitly asserts CUDA availability. |
| 05 | `05_Bayesian_14B.ipynb` | **GPU** | Runs the same local Qwen models with BN evidence and explicitly requires CUDA. |
| 06 | `06_visualization_14B.ipynb` | **CPU** | Loads saved results, runs statistical analyses, and creates plots. It does not load Qwen. |

**Runtime sequence: CPU → GPU → CPU → GPU → GPU → CPU.** The CSV input does not require a runtime.

Files 04 and 05 load one model at a time. GPU memory requirements depend on model size and prompt length; 14B may require a larger GPU or more available memory than smaller runs. The code does not implement CPU offloading as a fallback. Graph loading in file 02 also uses substantial **system RAM**, independently of GPU memory.

Changing the runtime can clear installed packages and Python variables. Use a fresh session for each notebook and rerun that notebook's setup cells; Google Drive files provide the handoff between stages.

## 3. Google Drive setup

### Required project folder

1. Open **Google Drive → My Drive**.
2. Create a folder named **`Med262FinalProject`** directly under My Drive.
3. Upload the seven files listed above into that folder.
4. Confirm that the input dataset is named exactly **`sct_cleaned_full.csv`**.
5. Replace every occurrence of **`MED262FinalProject`** with **`Med262FinalProject`** in the six workflow files, including repeated configuration and output-path cells. For file 03, make the changes in the notebook copy opened in Colab.

The resulting Colab project path must be:

```python
from pathlib import Path

WORK_DIR = Path("/content/drive/MyDrive/Med262FinalProject")
```

File 01 calls this variable `PROJECT_DIR`. File 02 constructs it as `ROOT / "Med262FinalProject"`. Preserve those variable names; change only the folder spelling.

Mount Drive whenever prompted and authorize access to the account containing this folder. Opening a notebook from GitHub or downloading a repository does **not** automatically populate its expected Drive folder.

### Additional ClinGraph inputs

**The seven project files do not include the ClinGraph data required by file 02.** Provide these two preprocessed files separately:

| Required path in My Drive | Required columns used by the notebook |
| --- | --- |
| `ClinGraph/clingraph_nodes.pkl` | `node_index`, `node_id`, `node_name`, `ntype` |
| `ClinGraph/clingraph_edges.pkl` | `node_index_x`, `node_index_y`, `relationship` |

Create **`ClinGraph` as a separate folder directly under My Drive**, alongside `Med262FinalProject`. These paths are hard-coded in file 02. The notebook does not download or generate these ClinGraph pickle files; obtain compatible preprocessed inputs before running that stage.

File 02 downloads PrimeKG automatically to `Med262FinalProject/kg.csv` if it is absent, using the [Harvard Dataverse data-file endpoint included in the code](https://dataverse.harvard.edu/api/access/datafile/6180620). An existing `kg.csv` is reused.

The initial folder arrangement is:

| Location | Contents |
| --- | --- |
| `My Drive/Med262FinalProject/` | The seven supplied files, followed by generated data and results. |
| `My Drive/ClinGraph/` | `clingraph_nodes.pkl` and `clingraph_edges.pkl`. |

The initial `KGs` folder search and printed `Bayesian` folder path in file 02 are exploratory diagnostics; they do not replace the actual ClinGraph input paths.

### Fresh-runtime setup adjustments

File 02 assumes Drive is already mounted. Add this cell **before its first existing cell** when opening it in a fresh runtime:

```python
from google.colab import drive
drive.mount("/content/drive")
```

File 04 imports Transformers and bitsandbytes before its later bitsandbytes installation cell. Add the following installation cell **at the top of file 04**, before the existing cells:

```python
%pip install -q -U transformers accelerate bitsandbytes sentencepiece scipy statsmodels tqdm
```

If imports in file 06 fail in a fresh runtime, install its analysis dependencies before its first existing cell:

```python
%pip install -q numpy pandas matplotlib statsmodels
```

The other notebooks include their own installation cells. If Colab requests a session restart after installation, restart and rerun setup before continuing.

## 4. Run the workflow in order

Run each notebook's cells from top to bottom, with the stage-specific notes below. Complete and verify its saved outputs before opening the next stage.

### Step 01 — Prepare scores and extract concepts

**File:** `01_Questions_To_Concepts.ipynb`  
**Runtime:** CPU  
**Requires:** `sct_cleaned_full.csv` and an OpenAI API key with access to `gpt-5-mini`.

This notebook:

1. Loads the 174 input questions.
2. Divides each question's five answer scores by that question's maximum score and saves `all_sct.csv`.
3. Repairs text encoding in the working question data.
4. Extracts 2–4 stem concepts, 1–2 hypothesis concepts, and 1–2 additional-information concepts per question.
5. Runs a five-question pilot, then processes the remaining questions while saving checkpoints.
6. Exports the complete concept dataset.

Concepts normally have a strict 1–3 word limit. The notebook includes a dedicated retry cell for question 59 that relaxes the word limit for additional information. **Run that cell only if question 59 remains incomplete**; rerunning it after success makes extra API calls and replaces that question's extracted concepts.

The final export asserts that all questions have successful extractions. Resolve failed extractions before proceeding.

**Main outputs in the project folder:**

- `all_sct.csv`
- `all_sct_gpt5mini_concepts.csv`
- `gpt5mini_checkpoint.json`
- `gpt5mini_token_usage.json`

### Step 02 — Build automatic and selective graph evidence

**File:** `02_KG_Extraction.ipynb`  
**Runtime:** GPU  
**Requires:** Step 01 outputs, the two ClinGraph pickle files, internet access for initial downloads, and an OpenAI API key for selective filtering.

After mounting Drive and checking the project path, run the notebook in order. It:

1. Loads PrimeKG, ClinGraph, SCT questions, and extracted concepts.
2. Filters graph nodes to the clinical types specified in the code.
3. Uses `FremyCompany/BioLORD-2023` to create normalized embeddings.
4. Finds the top 10 node matches per concept per graph and retains candidates with cosine similarity **≥ 0.70**.
5. Retrieves one-hop and two-hop paths connecting concepts from different question roles.
6. Ranks paths using embedding similarity, hop length, and role pairing; keeps up to **20 paths per question** for automatic GraphRAG.
7. Uses GPT-5 mini to select relevant existing paths for selective GraphRAG.
8. Merges graph evidence with the question text and scoring columns, then exports both experiment inputs.

Graph loading, retrieval, and the API selection pass include CPU work, but the notebook should remain on a GPU runtime throughout. Switching runtimes midway discards objects required by subsequent cells.

**Required final outputs:**

- `output/SCT_174_Automatic_GraphRAG.csv`
- `output/SCT_174_Selective_GraphRAG.csv`

Both must contain 174 unique question IDs. Selective extraction must finish successfully before the final export, except for explicitly handled questions with no candidate paths. Intermediate embeddings, match tables, ranked paths, and `gpt5mini_selective_checkpoint.json` are also saved.

### Step 03 — Build the Bayesian network and export question evidence

**File:** `03_BN_To_Info.json`, opened in Colab as `03_BN_To_Info.ipynb`  
**Runtime:** CPU  
**Requires:** `all_sct.csv`; an OpenAI API key is needed for the appended SCT extraction section.

Run the **entire notebook**, including the SCT-specific cells after the model-building documentation and references. The initial Bayesian network demonstrations and model export alone do not create the final question-evidence dataset.

The first section constructs a modular discrete Bayesian network with:

- **65 named pediatric conditions**, plus an `other` diagnosis state.
- **Seven clinical modules**, 124 binary observations, six risk factors, and age-dependent diagnosis priors.
- Posterior updates, expected information gain, model validation, and reusable exports.

The later cells use GPT-5 mini to map the 28 selected questions into the frozen BN vocabulary. They then calculate diagnostic probabilities before and after the additional information, and information gain where a proposed investigation has a supported test mapping. The resulting evidence is saved for the Qwen experiment.

Explicit negative findings are distinguished from unknown or unobserved findings. Unsupported mappings and unavailable inference are recorded rather than treated as negative findings. Treatment questions do not acquire an estimate of treatment effectiveness from this diagnostic network.

An intermediate save cell may print **`bn_final does not exist yet. Run the BN inference cell.`** on the first pass. Continue to the final inference cell below it; that cell creates and saves `bn_final`.

**Main Drive outputs:**

- `SCT_28_Extraction_Only.csv`
- `gpt5mini_bn_extraction_checkpoint.json`
- **`output/SCT_28_Bayesian_Network.csv`** — required by step 05.

The earlier section also creates `pediatric_bn_export.zip` in the notebook's current working directory. To retain it beyond the runtime, download it using `DOWNLOAD_EXPORT = True` or copy it into the project folder. It includes the network, CPDs, source configuration, provenance, observation dictionary, integration schema, and validation metadata.

**Model limitation:** All bundled numerical parameters are LLM-generated, unreviewed, and uncalibrated. Clinical references guide qualitative scope, not empirical parameter estimation. Structural and probability-table checks establish mathematical consistency, not clinical validity. The model assumes one dominant primary diagnosis and conditional independence of observations given diagnosis; it is a research prototype, not a patient-care tool.

### Step 04 — Evaluate GraphRAG on all 174 questions

**File:** `04_GraphRag_Experiment_14B.ipynb`  
**Runtime:** GPU  
**Requires:** `all_sct.csv` and both GraphRAG datasets from step 02.

Install the fresh-runtime dependencies described above before executing the existing cells. This notebook runs the following models sequentially using 4-bit NF4 quantization:

- `Qwen/Qwen2.5-1.5B-Instruct`
- `Qwen/Qwen2.5-3B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- `Qwen/Qwen2.5-14B-Instruct`

Each model is evaluated under three conditions:

| Condition key | Evidence supplied |
| --- | --- |
| `prompt_only` | Clinical question only. |
| `automatic_graphrag` | Clinical question plus ranked graph paths. |
| `selective_graphrag` | Clinical question plus GPT-5 mini selected paths. |

Default generation settings are **20 repetitions**, temperature **0.7**, top-p **0.9**, and a maximum of **16 generated tokens**. The matched seed is `2026 + question_id * 1000 + repeat`, with repetitions numbered 0–19.

The complete experiment contains **174 × 3 × 20 = 10,440 generations per model**, or **41,760 generations across four models**. This stage performs local inference and does not need an OpenAI API key.

**Main outputs under `GraphRAG_Evaluation/`:**

- `Qwen_1.5B_results.csv`, `Qwen_3B_results.csv`, `Qwen_7B_results.csv`, and `Qwen_14B_results.csv`
- `all_generation_results.csv`
- `experiment_progress.csv`
- `checkpoints/generation_results.jsonl`
- `checkpoints/run_config.json`

### Step 05 — Evaluate Bayesian network augmentation

**File:** `05_Bayesian_14B.ipynb`  
**Runtime:** GPU  
**Requires:** All three datasets in `output/` from steps 02 and 03.

This notebook runs the same four models on the predefined 28 pediatric questions with three additional conditions:

| Condition key | Evidence supplied |
| --- | --- |
| `bayesian_network` | BN evidence only. |
| `automatic_graphrag_bn` | Automatic GraphRAG plus BN evidence. |
| `selective_graphrag_bn` | Selective GraphRAG plus BN evidence. |

The original clinical question is included in every condition. The earlier three conditions come from step 04, restricted to the same 28 questions, enabling six-condition comparisons in step 06.

The default experiment contains **28 × 3 × 20 = 1,680 generations per model**, or **6,720 across four models**. It uses local Qwen inference and does not call the OpenAI API. An early setup printout still reports three models and 5,040 generations; the actual inference configuration includes all four models and calculates the correct totals.

**Main outputs under `BN_GraphRAG_Full_JSON_Evaluation/`:**

- `Qwen_1.5B_BN_results.csv`, `Qwen_3B_BN_results.csv`, `Qwen_7B_BN_results.csv`, and `Qwen_14B_BN_results.csv`
- `all_bn_generation_results.csv`
- `bn_experiment_progress.csv`
- `bn_only_checkpoints/generation_results.jsonl`
- `bn_only_checkpoints/experiment_config.json`

### Step 06 — Analyze results and generate figures

**File:** `06_visualization_14B.ipynb`  
**Runtime:** CPU  
**Requires:** `all_sct.csv`, saved step 04 results, and step 05 results for the complete six-condition pediatric analysis.

The notebook validates result keys, score ranges, and matched seeds. It compares the three GraphRAG conditions on all 174 questions and combines GraphRAG and BN results for the six-condition pediatric analysis.

Analysis uses matched question–repetition pairs, averages repetitions within each question, and accounts for shared vignettes in resampling. It calculates 95% confidence intervals using **10,000 vignette-cluster bootstrap samples**, paired cluster sign-flip tests, and Holm correction across each planned comparison family. Sign-flip tests enumerate all signs when there are at most 16 clusters; otherwise they use **100,000 sampled permutations**.

Results are written to **`graphs_14B/`**, including:

- `performance_174.csv` and `performance_28.csv`
- `statistics_174.csv` and `statistics_28.csv`
- Up to eight figure sets, each saved as PNG and PDF: overall performance, baseline improvement, paired effects, token efficiency, pediatric performance, incremental BN benefit, pediatric pairwise heatmaps, and repetition stability.

The notebook can analyze available partial results and marks incomplete comparisons as interim. **A generated plot does not establish that every model and repetition has finished**; inspect the experiment progress files and analysis completeness flags. The final cell prints and verifies the 28 pediatric question texts.

## 5. Scoring and interpretation

Each question has five reference score columns: `-2`, `-1`, `0`, `1`, and `2`. Step 01 divides these by the row maximum so the highest-credit response receives **1.0**.

A model must output exactly one integer on that scale. Its score is the normalized reference value for that response; invalid responses receive zero. Reported percentages are **mean normalized SCT partial-credit scores × 100**, rather than ordinary exact-match accuracy.

The uniform random baseline is the mean reference credit obtained by choosing uniformly among the five answers. It is calculated separately for the full dataset and pediatric subset, and need not equal 20%. Positive paired differences indicate higher mean credit for the comparison condition than for the reference condition.

## 6. API usage, checkpoints, and reproducibility

Files **01, 02, and 03** prompt for an OpenAI API key using hidden input. Their API stages use `gpt-5-mini`; GPU selection does not accelerate those remote calls. Each stage defines its own **1,000,000-token limit**. These are separate local limits, not a shared project budget or an account-wide daily limit. Review the token counters and account usage when rerunning stages.

Saved checkpoints support resuming interrupted extraction and inference. After reconnecting, reopen the same notebook with the same runtime type and project path, rerun setup, and let the code load existing checkpoints. Extraction checkpoints avoid repeating completed work; inference checkpoints track model, question ID, condition, and repetition. CSV summaries may lag the latest JSONL records between periodic exports, so preserve the checkpoints.

Use a separate results/checkpoint location for a new experiment if changing prompts, model selection, evidence, generation settings, or input data. Existing configuration checks guard some changes but do not replace versioning the complete inputs and environment.

For reproducible reporting, retain the exact notebooks, SCT data, ClinGraph inputs, PrimeKG file, generated evidence datasets, configuration files, checkpoints, package versions, and GPU details. Some installation cells upgrade packages rather than pinning them; fixed seeds alone do not guarantee identical output across software versions or hardware.

## 7. Troubleshooting

| Problem | What to check |
| --- | --- |
| Project directory missing | Confirm `My Drive/Med262FinalProject` exists and replace every uppercase `MED262FinalProject` path in the workflow files. Mount the correct Drive account. |
| Input CSV missing | Rename the dataset to `sct_cleaned_full.csv` and place it directly in the project folder. |
| File 02 cannot see Drive | Add and run the Drive mount cell before its first existing cell. |
| ClinGraph pickle missing | Supply both required `.pkl` files in `My Drive/ClinGraph/`; they are not included in the seven-file bundle. |
| File 03 will not open in Colab | Rename a copy from `.json` to `.ipynb`, then open that notebook copy. |
| Missing Transformers or bitsandbytes in file 04 | Run the dependency installation cell before any existing import cells. Restart and rerun setup if prompted. |
| CUDA assertion fails | Choose a GPU runtime for steps 02, 04, and 05, then rerun setup. |
| GPU out of memory | Free other GPU allocations, reconnect to a fresh GPU runtime, or use a GPU with more memory; retain checkpoints and resume with the same configuration. |
| API extraction incomplete | Review the reported errors and budget, then rerun the checkpoint-aware extraction cells. Use file 01's special question-59 retry only when needed. |
| `reasoner` is undefined in file 03 | Run the BN construction cells in that same runtime before the SCT extraction and inference cells. |
| `bn_final` does not exist yet | Continue to file 03's final inference cell; it creates and saves the final BN dataset. |
| Step 04 or 05 input missing | Finish the earlier export stages and confirm the expected CSV files exist in `output/`. |
| Fewer plots or interim labels in step 06 | Check per-model progress and available matched repetitions, complete the missing inference, then rerun analysis. |

## 8. Project scope

This repository provides an experimental workflow for studying clinical reasoning under uncertainty. Knowledge graph paths can be noisy, mapping can be imperfect, and BN probabilities reflect illustrative assumptions. Interpret augmentation results in that context. Source data, knowledge graphs, and model weights retain their respective upstream terms; this README does not assign a license to those resources.

# Investigating Product Search Relevance

Our project compares product ranking systems using the CrowdFlower dataset and investigates whether titles improve relevance when descriptions lack query-term coverage. Included, are an experiment pipeline, an application and a Jupyter notebook.

- S0: Body-only
- S1: Field-based (body and title)
- S2: Proximity-based
- Extension A: Title-only ablation

## How to run

From the project root, create a virtual environment.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` on Windows (PowerShell) or `source .venv/bin/activate` on Linux/macOS.

Install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Download `train.csv.zip` from the [CrowdFlower dataset on Kaggle](https://www.kaggle.com/c/crowdflower-search-relevance/data) and extract the original `train.csv` into `data/raw/`.

## Running the project

### 1. Generate the experimental results

Run the following commands in order.

```bash
python src/preprocess.py
python src/experiments.py --split development
python src/experiments.py --split evaluation
python tests/test.py
```

These commands preprocess the dataset, generate results for both splits and run the correctness tests. Extension A runs automatically. Keep the supplied `evaluation/config.json` when reproducing the experiments.

### 2. Launch the app

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Restart the app after regenerating the results.

### 3. Open the notebook

In a terminal with `.venv` active, run the following command.

```bash
python -m jupyterlab notebooks/demonstration.ipynb
```

Select the Python 3 kernel associated with `.venv`, then choose **Kernel > Restart Kernel and Run All Cells**.

## Project structure

```text
.
├── data/
│   ├── raw/train.csv           # Original dataset
│   └── processed/              # Preprocessed development and evaluation data
├── evaluation/
│   ├── config.json             # Frozen parameters
│   ├── manifest.json           # Dataset and split metadata
│   ├── development/            # Development results and parameter trials
│   ├── evaluation/             # Frozen evaluation results
│   └── bonus/
│       ├── development/        # Title-only development results
│       └── evaluation/         # Title-only evaluation results
├── src/
│   ├── preprocess.py           # Dataset preparation
│   ├── scoring.py              # S0-S2 ranking systems
│   ├── metrics.py              # Evaluation metrics
│   ├── experiments.py          # Experiment pipeline
│   ├── analysis.py             # Research diagnostics
│   └── bonus.py                # Extension A
├── notebooks/
│   └── demonstration.ipynb     # Interactive demonstration
├── tests/
│   └── test.py                 # Correctness tests
├── .streamlit/config.toml      # App configuration
├── app.py                      # Streamlit application
├── style.css                   # App styling
├── requirements.txt            # Python dependencies
├── .gitignore                  # Ignored files
├── .gitattributes              # Git file settings
└── README.md                   # Project documentation
```

## Output files

| File | Description |
| --- | --- |
| `development.jsonl`, `evaluation.jsonl` | Preprocessed candidate records. |
| `manifest.json` | Query split and dataset metadata. |
| `config.json` | Frozen experiment configuration. |
| `rankings.csv` | Candidate rankings and scores. |
| `per_query.csv` | Metrics for each query and system. |
| `summary.csv` | Overall nDCG@10 and MRR@10 results. |
| `comparisons.csv` | Per-query wins, ties and losses. |
| `development_trials.csv` | Parameter tuning results. |
| `query_diagnostics.csv` | Query-level research diagnostics. |
| `diagnostic_groups.csv` | Research results grouped by body-term coverage. |

# Benefits Eligibility Navigator

CPE 595 Group 9: Aaron Shieh, Eddie Rodriguez, Joseph Nadeau

Describe a household in plain English and get a likelihood of eligibility for three
Louisiana benefits programs: SNAP, Medicaid and WIC. The app extracts household details
from the description, asks for anything required that is missing, and pre-fills a form the
user can review and correct.

**Demo video:** https://youtu.be/Bt3IO91sP6E

> Classroom prototype. Results are estimates from models trained on synthetic data, not
> official eligibility decisions. Do not enter real names, addresses or other sensitive
> information.

## How it works

```mermaid
flowchart LR
    A[Household description] --> B[Extractor<br/>regex or LLM]
    B --> C{Required fields<br/>present?}
    C -- yes --> D[Classifiers<br/>SNAP / Medicaid / WIC]
    C -- no --> E[More information needed]
    D --> F[Likelihood per program]
    B -. pre-fill .-> G[Review form]
    G --> H[SNAP income check<br/>rules-based, with reason]
```

1. **Extraction** (`src/nlp/`): turns free text into the household fields in
   `src/data/schema.py`, following the rules in `docs/data_contract.md`. Two extractors:
   - **Regex** (`regex_extractor.py`): fast, offline, deterministic.
   - **LLM** (`llm_extractor.py`): Claude Haiku 5.5 with structured JSON output. Responses
     are cached in `.cache/`. If the LLM call fails, the pipeline falls back to regex.
2. **Required-fields guard** (`src/pipeline.py`): a program is only predicted when its key
   fields are present: household size and gross monthly income for all three, plus
   applicant age for Medicaid.
3. **Classifiers** (`src/models/`): one scikit-learn model per program, trained on 1,000
   synthetic Louisiana households labeled with each program's rules (`src/rules/`).
4. **App** (`src/api/main.py`, `frontend/index.html`): FastAPI backend and a web page with
   the description box, prediction cards and a review form.

## Setup

Requires Python 3.12 (scikit-learn 1.9.1 needs 3.11+).

With conda:

    conda env create -f environment.yml
    conda activate cpe595

Or with pip in your own Python 3.12 environment:

    pip install -r requirements.txt

The LLM extractor needs an Anthropic API key in the `ANTHROPIC_API_KEY` environment
variable. Without one, use the regex extractor, which works offline.

    # Windows PowerShell
    $env:ANTHROPIC_API_KEY = "your-key"

    # macOS / Linux
    export ANTHROPIC_API_KEY="your-key"

## Usage

All commands run from the repository root.

**Web app:**

    uvicorn src.api.main:app --reload

Open http://127.0.0.1:8000, describe a household (or click "Use sample household"),
choose an extraction method and click "Analyze and pre-fill form".

**Command line:**

    python -m src.pipeline "I'm a single mom with 2 kids, I make $1,800 a month"
    python -m src.pipeline --extractor regex "..."   # offline, no API key needed

**Extractor evaluation** (labeled-value accuracy, invented values):

    python -m src.nlp.evaluate --extractor regex
    python -m src.nlp.evaluate --extractor llm --cases tests/data/heldout_cases.json

**Tests:**

    python -m pytest -q

## Results

| Extractor | Build cases (29) | Held-out cases (11) |
|---|---|---|
| Regex | 94.8% | 86.0% |
| LLM (Claude Haiku 5.5) | 93.3% | 94.0% |

Labeled-value accuracy: only fields the text actually states. Held-out scores were
measured before a later regex fix ("one kid"), after which regex held-out is 88.0%.

| Classifier | Accuracy | F1 |
|---|---|---|
| SNAP | 0.930 | 0.93 |
| WIC | 0.975 | 0.98 |
| Medicaid | 0.945 | 0.94 |

Accuracy on a 200-household synthetic test split.

## Repo layout

    src/
      api/            FastAPI app
      data/           shared field schema and per-program feature lists
      data_gen/       synthetic household generation, noise, labels
      models/         training scripts and trained models (.joblib)
      nlp/            regex and LLM extractors, money normalization, evaluation
      preprocessing/  feature preprocessing
      rules/          SNAP, Medicaid and WIC eligibility rules
      pipeline.py     text -> extractor -> required-fields guard -> predictions
    frontend/         web page
    data/             synthetic households and labels
    docs/             data contract (extraction and labeling rules)
    tests/            pytest suite and labeled extraction cases

## AI tools used

- **Claude (Anthropic):** drafted code for the extraction and pipeline work, which was
  reviewed, edited, tested and committed by the team; helped design the extractor
  evaluation and debug it; helped research Louisiana census and income data for the
  synthetic data generator.
- **ChatGPT (OpenAI):** reviewed the browser-to-FastAPI connection and suggested test cases
  for conflicting income entries.
- **Claude Haiku 5.5:** runs the LLM extractor in the app itself.

## Limitations

- Trained and evaluated on synthetic data, not real households.
- Small extraction evaluation sets (29 build and 11 held-out cases).
- The regex extractor misses many casual phrasings.
- Editing the review form does not rerun the model predictions.
- Single state (Louisiana), fixed snapshot of program rules.
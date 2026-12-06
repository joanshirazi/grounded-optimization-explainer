# Grounded Optimization Explainer

Turn a linear optimization model and a solver result into a natural-language report you can audit. Ask about decisions, constraints and what-if scenarios in a local chat interface.

**LP and MILP · HiGHS · Python 3.12 · Streamlit · optional OpenAI API**

## Run the demo

```bash
git clone https://github.com/joanshirazi/grounded-optimization-explainer.git
cd grounded-optimization-explainer/code
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m grounded_explainer ui
```

On Windows PowerShell, replace the environment steps with `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1` after confirming `python --version` reports Python 3.12. Alternatively, run the last two commands with `.\.venv\Scripts\python.exe`.

Open [the local app](http://127.0.0.1:8501). Keep **Manual · deterministic** selected, choose **Production planning LP**, and click **Run new analysis**.

1. **Analysis** shows the audited solver solution and provides a Markdown report.
2. **Evidence** exposes the checks, tolerances and source records.
3. **Dialogue** answers questions such as “Explain the constraints”, “What objective value was obtained?” and “What if we set production_a to 3?” Expand **Show evidence** to follow a claim back to its audit.

Try **Batch production MILP** for a discrete case and ask “Why not set x to 1.5?”. The domain check can answer that question before HiGHS re-solves.

## How it works

```mermaid
flowchart LR
    M["LP / MPS model"] --> A["Parse model and independently solve with HiGHS"]
    S["Supplied solver result"] --> B["Audit the selected solution"]
    V["Metadata and validation assertions"] --> B
    A --> B
    B --> C["Versioned claims and evidence"]
    C --> D["Deterministic templates"]
    C --> E["Optional LLM drafts"]
    E --> F["Compile values and check drafts"]
    D --> R["Markdown report"]
    F --> R
    D --> I["Local evidence index"]
    F --> I
```

The audit checks the model hash, variable coverage, bounds, integrality, row activities and objective. An accepted uploaded solution becomes the primary explanation baseline. HiGHS provides a separate comparison. If no solver result is uploaded, the independent solve supplies the baseline. If the upload fails audit, its solution claims are withheld with the failed checks.

```mermaid
flowchart TD
    Q["Question about a selected run"] --> T["Rules or bounded LLM routing proposal"]
    T --> J{"Validated action"}
    J -->|"Existing fact"| I["Retrieve relevant claims from this run"]
    J -->|"New supported scenario"| H["Validate target and re-solve with HiGHS"]
    H --> I
    J -->|"Ambiguous or unsupported"| L["Clarify or explain the limit"]
    I --> E["Template or evidence-bound LLM answer"]
    E --> A["Cited answer + expandable checks"]
```

## Use your own model and solver output

| Input | Accepted format |
|---|---|
| Model | Linear `.lp` or `.mps` with continuous, integer or binary variables |
| Solver result | Optional [solver-results JSON](code/examples/production_external_results.json) with exact model SHA-256, solver details, termination, objective and full decision vector |
| Domain context | Optional [metadata YAML](code/examples/production_metadata.yaml) for names, descriptions, units and assumptions |
| Verification | Optional [validation YAML](code/examples/production_milp_validation.yaml) containing explicit expectations, such as a solver status, model class, objective interval, variable interval or scenario check |
| Analysis requests | Optional [structured questions YAML](code/examples/production_questions.yaml) to compute selected analyses at run time |

Select **Upload** on the Inputs tab. Convert existing solver reports to the JSON contract and extract checkable expectations from verification reports into validation YAML. The app reads these structured formats. Free-form PDFs and solver logs require conversion.

If you need a solution record for a model, capture one with HiGHS:

```bash
python -m grounded_explainer capture-solution --model my_model.mps --output my_result.json
python -m grounded_explainer run --model my_model.mps --external-results my_result.json --validation checks.yaml --mode deterministic
python -m grounded_explainer ask <run-id> --question "Explain the constraints" --mode deterministic
python -m grounded_explainer ask <run-id> --question "What if we set x to 1?" --mode deterministic
python -m grounded_explainer verify <run-id>
```

Omit any optional argument whose file you do not have. Replace `x` with a variable from your model. Solver values must use original variable names or the normalized identifiers. The SHA-256 is over the exact model bytes. Regenerate the result record if the model changes.

## Manual and AI-assisted modes

| | Manual · deterministic | AI-assisted |
|---|---|---|
| Input, solving and numerical checks | Local | Local |
| Explanation | Templates filled from audited evidence | Sol drafts explanations from selected claims. Code inserts values and checks the drafts. |
| Chat routing and answers | Rules and evidence templates | Existing rules plus bounded Luna proposals and checked language generation |
| Credentials | None | Your own OpenAI API key with access to the configured models |

Set `OPENAI_API_KEY` in the shell that launches the app. A prompt keeps the key out of your command history:

**Windows PowerShell**

```powershell
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenAI API key' -AsSecureString)).Password
python -m grounded_explainer ui
```

**Bash**

```bash
read -rs -p "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
python -m grounded_explainer ui
```

Choose **AI-assisted** in the app, or use `--mode ai` with the CLI. The supplied [model configuration](code/config/llm.yaml) uses `gpt-6.1-sol` and `gpt-6-luna`. For CLI runs, `--generation-model gpt-6-sol` selects the other supported generation model. Model access depends on your API project. The app records unavailable or rejected generations and can present a labelled deterministic answer when evidence supports one.

The app runs on localhost. In AI mode, selected model claims, context and question text are sent to the configured OpenAI API. Use inputs you are authorized to send. Local spending reservations use configured rate estimates and are separate from your provider balance. Keep keys, private inputs and generated run directories out of commits.

## Outputs and scope

Each analysis creates a local `runs/<run-id>/` directory with a Markdown report, solver result, audit, claim assessments, retrieval data and manifest. Chat turns have their own manifests. Retain the original input files to verify a run later. Default CLI and UI retrieval use local keyword and token similarity, which requires no neural-model download.

This research prototype supports single-variable what-if targets, audited model and solution facts, and selected numerical infeasibility analyses. Unknown entities can trigger clarification. Unsupported model edits and inconclusive solver outcomes are reported explicitly. Numerical checks depend on the input and recorded tolerances. The release gate checks specific features of the prose. The [evidence policy](docs/evidence-policy.md) describes the verification boundary.

From `code/`, install `requirements-dev.txt` and run `python -m pytest -q`. The standalone test suite constructs a new mixed-integer model in both LP and MPS formats and exercises the solver upload, verification input, report, chat and replay without calling a paid API.

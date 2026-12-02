# Telecom churn training demo

A small Streamlit app using Python and LangGraph, configured for a downloaded local `qwen3.5:4b` model through Ollama. `app.py` contains the UI, `main.py` contains the workflow and terminal entry point, and `data.json` contains the fictional records and policies. There is no API server, database, or bundled model in this project.

## Start the UI

Keep Ollama running. In the cloned project folder, run:

```bat
git pull --ff-only
uv sync --python 3.12 --group dev
uv run streamlit run app.py --server.address 127.0.0.1
```

Open `http://localhost:8501` in your browser if it does not open automatically. Keep the terminal running while using the UI. The app uses the same `.env` configuration as the terminal version; no API key is required for your downloaded local model.

Enter the customer ID, agent question, channel, and stated reason on the left, then select **Analyse**. Risk and the recommended action appear first on the right, followed by summary, cited evidence, conflicts, missing information, and unsupported information. The UI uses your configured Ollama model whenever verified evidence is available. The sample-record date is fixed internally at October 15, 2026; there is no date or inference-mode control to configure in the UI.

For CUST-1004, the graph pauses and the UI shows **Approve next step** and **Reject next step**. Complete the review or select **Clear result** before starting another analysis. Results and pending reviews are kept for the current browser session. Refreshing or closing the session can lose them. Approval is a training simulation; it does not issue an offer or change an account.

To stop the app, press Ctrl+C in its terminal. Restart it after changing `.env`. The PowerShell shortcut `run.ps1` also starts this UI. The terminal commands below remain available.

## Run without a model

Install Python 3.12 or newer and uv. Copy this entire folder to the work laptop, open a terminal in it, then run:

```powershell
uv sync
uv run python main.py --offline --customer CUST-1001 --reason "calls keep dropping at home"
```

Offline mode uses a fixed evidence selection instead of calling a model. It exercises the actual scoring, policy checks, citations, and graph routing. The output explicitly labels this mode. It is for setup and testing; it does not demonstrate live AI inference.

The bundled records are dated around October 2026. The default session date is deliberately fixed at **2026-10-15** so that the sample risk windows and expired-offer test remain repeatable. Use `--date YYYY-MM-DD` to evaluate another date. Old interactions will then age out of the thirty-day risk window.

## Run with Ollama

The application connects directly to Ollama's local HTTP API. A coding assistant, cloud account, and API key are not needed for a downloaded local model.

If you can run `ollama run qwen3.5:4b` and get a reply, keep Ollama running. Enter `/bye` to leave its chat, or open another terminal for this project. Use `ollama ls` to confirm the exact model name. If the Ollama service is not running, start `ollama serve` in a separate terminal.

On the work laptop, open the cloned project folder in Command Prompt:

```bat
git pull
uv sync --python 3.12 --group dev
copy .env.example .env
```

The copy command creates or replaces your local configuration. If you already have a customized `.env`, edit its values instead. An old `.env` pointing at a cloud model must be updated; Git does not replace this ignored file.

The local settings are:

```text
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_API_KEY=
OLLAMA_NUM_CTX=8192
OLLAMA_TIMEOUT_SECONDS=180
```

Run actual inference without the offline flag:

```bat
uv run python main.py --customer CUST-1001 --reason "calls keep dropping at home"
```

The app prints the selected model before waiting for a reply. The sample should return high risk, score 6, and network escalation. Check `escalation_reason` if it pauses because of a connection or model error.

For local models the request sets an 8192-token context window and a maximum of 512 output tokens. Local Qwen requests disable thinking output and request JSON matching the response schema. This avoids the large coding-assistant prompt and context settings. You do not need to allocate a 64K or 1M context window for this demo. The default timeout is 180 seconds to allow time for model loading or CPU inference; increase it if your laptop needs longer.

## Optional cloud configuration

The case study's original `gpt-oss:120b-cloud` can still be used through a signed-in local Ollama service by changing `OLLAMA_MODEL`. The default in this project is now local Qwen.

For direct Ollama cloud access, set:

```text
OLLAMA_BASE_URL=https://ollama.com
OLLAMA_MODEL=gpt-oss:120b
OLLAMA_API_KEY=your-key-here
```

An existing environment variable takes precedence over `.env`. Never copy a real key into source code or commit `.env`. Cloud access and charges depend on the selected model and your provider account.

The Python app reads its own model settings from the environment or `.env`. It currently supports Ollama's API; changing to another provider requires changing `call_model`.

`run.ps1` is an optional shortcut that runs `uv sync` and launches the Streamlit UI.

## Examples

```powershell
uv run python main.py --offline --customer CUST-1002 --question "The roaming charge is still disputed"
uv run python main.py --offline --customer CUST-1003 --question "Can I give the festive offer?"
uv run python main.py --offline --customer CUST-1004 --question "The customer wants 50% off for 6 months"
uv run python main.py --offline --customer CUST-1005
uv run python main.py --offline --customer CUST-1006
```

For CUST-1004 the graph actually pauses at `interrupt()`. The terminal displays the pending response and asks the supervisor for `yes` or `no`. Approval allows the proposed next step to be displayed; rejection removes the recommendation. Neither choice issues a discount, changes an account, or executes a retention action. The requested exception remains unapproved by this demo. `escalate` remains true in the response as a record that supervisor review was required.

Checkpoint state lives in memory, matching the course's Day 8 example. Restarting the program loses pending reviews. The supervisor prompt simulates a review and has no authentication or role controls.

## How the code works

The graph has eight small functions:

```text
request -> check_input -> retrieve_records -> score_risk
    -> generate -> guard_checks -> supervisor, if needed -> respond
```

Unknown customers go straight from `check_input` to `respond` without calling a model.

Risk is calculated in Python: three network complaints +3; an open billing dispute +3; competitor or port-out intent +3 total; usage decline over 30% +2; repeat contact on the same issue +1. Each signal is scored once. The risk bands are 0-2 low, 3-5 medium, and 6+ high. A recent complaint with no weighted signal has score zero. With no recent observations and no open billing issue, risk is null and missing information is listed.

The thirty-day window includes the session date and the previous 29 calendar dates. Usage uses the latest verified observation in that window. Open billing issues remain relevant until resolved, even if older than thirty days. Repeat contacts are grouped by issue ID; a competitor mention and a port-out request do not count as two separate weighted signals.

For conflicting billing statuses, the latest dated verified record wins and both source IDs appear in `data_conflicts`. Conflicting records on the same latest date require supervisor review. A `verified: true` record represents a source-approved fictional record; the flag is assumed to be set by the source system, not by the model. Future records and `verified: false` records are excluded before scoring or generation.

The LLM performs **extractive summarization**: it chooses up to three known fact IDs. Python builds the summary from the corresponding verified sentences and attaches their IDs. The model also returns the policy-selected action for validation. The model cannot write arbitrary claims, alter scores, invent citations, set offer amounts, or authorize actions. Recommendations and their explanations are deliberately selected in Python to keep this training implementation straightforward and controlled.

The model receives approved facts, plan/tenure metadata, risk, and active policy text. It never receives the raw agent question or stated reason. Those inputs are reduced to a small set of intent flags and numeric offer requests before entering the graph. No names, phone numbers, addresses, or payment details are needed for the fictional data pack. Do not put personal data into shell arguments; the terminal itself may keep command history.

Policy exceptions, unresolved billing conflicts, missing retention policy, invalid model output, failed citations, and unavailable model calls pause for supervisor review. A safe response from the verified facts is shown while review is pending. Unsupported competitor prices and network repair dates are explicitly identified. Expired offers are excluded and never suggested. Billing correction requires verification and is distinct from a discretionary goodwill credit.

Request interpretation is intentionally small and rule based: it recognizes the demonstrated competitor-price, repair-date, festive-offer, numeric discount, duration, and credit phrasings. It is not a general natural-language intent parser. Requests outside those patterns need an extension and tests. A low-risk customer with no scored signal gets no recommendation because the response contract requires actions to name a scored signal.

## Tests

```powershell
uv sync --group dev
uv run pytest -q
```

The 13 workflow tests cover T1-T8 plus five checks: the additional sixth customer, an invalid model citation, a successful local Qwen request with personal-data exclusion, an unavailable model, and supervisor approval. Three UI tests check results survive reruns without another model call, supervisor approval, and supervisor rejection/reset. All 16 tests use simple fixed model responses or offline mode and make no inference calls.

Live inference with the actual downloaded model must be checked on the target laptop. The automated tests verify the HTTP request and response handling using a fixed reply. Software dependencies still need to be installed on the target laptop; the project does not bundle Python packages or model weights.

## Course examples to read

- [Day 8 supervisor interrupt and resume](https://github.com/srajore/L2-Agent-Engineering-Oct/blob/main/Day-08-Human-In-The-Loop/example.py)
- [Day 9 retrieve, then call the model](https://github.com/srajore/L2-Agent-Engineering-Oct/blob/main/Day-09-RAG-Engineering/example.py)
- [Day 2 model call](https://github.com/srajore/L2-Agent-Engineering-Oct/blob/main/Day-02-Development-Foundation/example.py)

These are useful patterns to learn and adapt. The repository does not include a complete telecom churn implementation. This version narrows model output to evidence IDs and adds the case study's data, scoring, policies, and validation.

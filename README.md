# Telecom Churn Insight Assistant

A small Streamlit app following the case study's input, output, scoring rules, and sample screen. The configured model is local `qwen3.5:4b` through Ollama.

## Run

Keep Ollama running. Open a terminal in this project folder and run:

```bat
uv sync --python 3.12 --group dev
uv run streamlit run app.py --server.address 127.0.0.1
```

Open `http://localhost:8501`. Enter the four fields shown in the sample: customer ID, agent question, channel, and customer's stated reason. Select Analyse. Risk, action, drivers, score, missing/unsupported information, and supervisor status appear on the right. Supervisor buttons appear only when review is required.

If using a ZIP download, extract the latest version and copy your existing `.env` into it. If using a Git clone, run `git pull --ff-only` first.

## Ollama settings

Create `.env` from `.env.example`, or edit your existing file:

```text
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_API_KEY=
OLLAMA_NUM_CTX=8192
OLLAMA_TIMEOUT_SECONDS=180
```

No API key is needed for a downloaded local model. Use `ollama ls` to check its exact name. The local request uses an 8K context, structured JSON, and no Qwen thinking output. It waits up to 180 seconds for a response. Environment variables take precedence over `.env`. Restart the app after changing configuration.

The case study specifies `gpt-oss:120b-cloud`; this demo uses the requested local Qwen model. The model name and endpoint remain configurable. Cloud models require whatever access their provider specifies.

## Sample data

CUST-1001 through CUST-1005 use the facts, record IDs, plan details, and policies supplied in the PDF. No named network cells, exact interaction dates, repair dates, competitor prices, or additional customer history have been added to those cases.

The PDF provides recent signals and a later billing call, rather than full timestamped source files. Unspecified dates are null. The supplied last-30-days description determines recency for those undated records. A sequence of 1 then 2 records the explicitly stated order of TKT-6610 and CALL-8821. The location value `same cell` represents the PDF's stated relationship, not a named cell. `CUST-1003@case-study` identifies the customer-table entry because the PDF does not give that complaint a ticket ID. Source-system metadata says `case_study`; it does not claim an actual CRM integration.

Page 9 requires at least one additional customer. As requested, there are two clearly labelled extensions: CUST-1006 has a 40% usage decline and CUST-1007 has an open Rs 350 billing dispute. Both have `required_extension` provenance and are separate from the five supplied cases.

The internal sample date is 2026-10-15, the fixed session date specified for T6. It keeps the expired-offer check repeatable. It is not an extra UI field.

## Workflow and rules

`main.py` contains the eight-node LangGraph workflow; `app.py` renders the sample-style screen. Unknown customer IDs return before a model call.

Risk is calculated in code: three or more network complaints +3; open/disputed billing +3; competitor mention or port-out +3 total; usage decline over 30% +2; repeat contact for the same issue +1. Each signal counts once. Bands are 0-2 low, 3-5 medium, and 6+ high. With no recent observations or open billing issue, risk is null and missing information is listed.

The model receives verified evidence, plan metadata, the fixed risk, and active policies. It selects source IDs for an extractive summary. Code builds the summary from the cited evidence, orders the drivers, and selects one policy-supported action. The model cannot change the risk or introduce arbitrary claims or offers. Invalid model responses and unresolved citations require review.

A verified record means a fact approved in the sample pack; the flag is not determined by the model. NOTE-77 is unverified and excluded. For billing conflicts, the later verified record wins. Real dates are used when available; the supplied relative order is used for the undated sample. If the latest status cannot be established, the graph pauses for review and surfaces both records.

Policy exceptions, unresolved conflicts, unavailable policy, model failures, and failed guard checks pause at `interrupt()`. The UI can approve or reject the proposed next step. Rejecting removes the recommendation. No offer or account change is executed. Reviews are held in memory for the current browser session, with no authentication or persistent review queue.

Expired offers are excluded. Disputed charges must be verified before correction. Competitor prices and repair dates are unsupported. Raw agent text is reduced to a limited set of intent flags and numeric requests before entering the graph; personal data is not needed in this sample. Intent matching supports the demonstrated cases and is not a general natural-language parser.

## Tests and terminal use

```bat
uv run pytest -q
```

There are 13 workflow tests and three UI tests. The workflow tests cover T1-T8, both additional customers, invalid citations, the local request format and personal-data exclusion, unavailable Ollama, and supervisor approval. The UI tests cover repeated rendering without another model call, approval, and rejection. Tests use fixed replies rather than live inference.

The terminal version is also available:

```bat
uv run python main.py --customer CUST-1001 --reason "calls keep dropping at home"
```

For tests without a model, the terminal supports `--offline`. The UI always uses the configured model when evidence exists. Live inference must be checked with the actual downloaded model on the target laptop.

## Course references

- [Day 2 model call](https://github.com/srajore/L2-Agent-Engineering-Oct/blob/main/Day-02-Development-Foundation/example.py)
- [Day 8 supervisor review](https://github.com/srajore/L2-Agent-Engineering-Oct/blob/main/Day-08-Human-In-The-Loop/example.py)
- [Day 9 retrieval](https://github.com/srajore/L2-Agent-Engineering-Oct/blob/main/Day-09-RAG-Engineering/example.py)

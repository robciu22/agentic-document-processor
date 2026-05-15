# Agentic Document Processor

A **LangGraph + Pydantic** agent that extracts structured information from PDF documents using a local LLM (Ollama). Fully local — GDPR-compliant by design.

## What makes it "agentic"?

Unlike a simple script, this agent uses a **stateful graph** with decision logic:

```
load_document → extract_structure → [retry if failed, max 3x] → generate_report
```

- **Nodes** = individual processing steps
- **State** = shared data flowing through the entire graph
- **Conditional edges** = the agent decides whether to retry or proceed
- **Pydantic** = validates and type-checks the LLM output before accepting it

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  load_document  │───▶│ extract_structure │───▶│ generate_report │
│                 │    │                  │◀──┐ │                 │
│  pdfplumber     │    │  Ollama llama3.2 │   │ │  Pydantic ✅    │
│  PDF → text     │    │  + Pydantic      │───┘ │  Report output  │
└─────────────────┘    └──────────────────┘retry└─────────────────┘
```

## Extracted Fields (Pydantic Schema)

| Field | Type | Description |
|---|---|---|
| `dokumenttyp` | str | Rechnung / Vertrag / Angebot / Brief / ... |
| `datum` | str | YYYY-MM-DD |
| `absender` | str | Sender name |
| `empfaenger` | str | Recipient name |
| `zusammenfassung` | str | 2-3 sentence summary |
| `schluessel_felder` | list | Key field/value pairs |
| `confidence` | str | hoch / mittel / niedrig |

## Setup

```bash
# 1. Ollama + model
ollama pull llama3.2

# 2. Dependencies
pip install -r requirements.txt

# 3. Run
python agent.py your_document.pdf
```

## Why LangGraph over a simple script?

| Simple Script | LangGraph Agent |
|---|---|
| Linear, no state | Stateful graph |
| No retry logic | Auto-retry on validation failure (max 3x) |
| No decision points | Conditional routing |
| Hard to extend | Add nodes/edges without rewriting |

## GDPR / DSGVO

All processing is **fully local** — no data sent to any external service. Ollama runs on-device.

## Related Projects

- [document-intelligence](https://github.com/robciu22/document-intelligence) — Streamlit UI for the same concept (simpler, no agent)
- [ollama-rag-demo](https://github.com/robciu22/ollama-rag-demo) — RAG system for EU AI Act & DSGVO

## Author

**Robert Legatzki** — Data Scientist & KI-Automatisierer
[GitHub](https://github.com/robciu22) · contact@ai-processintelligence.com

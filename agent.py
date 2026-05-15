"""
Agentic Document Processor
LangGraph + Pydantic + Claude — lokale DSGVO-konforme Dokumentenanalyse

Flow:
  load_document → extract_structure → validate_output → generate_report
"""

import os
import json
from pathlib import Path
from typing import Optional, List

import pdfplumber
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict


# ── Pydantic Output-Schema ────────────────────────────────────────────────────

class DocumentField(BaseModel):
    bezeichnung: str
    wert: str

class DocumentResult(BaseModel):
    dokumenttyp: str = Field(description="Rechnung | Vertrag | Angebot | Brief | Verordnung | Sonstiges")
    datum: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    absender: Optional[str] = Field(default=None)
    empfaenger: Optional[str] = Field(default=None)
    zusammenfassung: str = Field(description="2-3 Sätze Kerninhalt")
    schluessel_felder: List[DocumentField] = Field(default_factory=list)
    confidence: str = Field(description="hoch | mittel | niedrig")


# ── Agent State ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    pdf_path: str
    raw_text: str
    extraction_attempts: int
    result: Optional[dict]
    error: Optional[str]
    report: Optional[str]


# ── Nodes ─────────────────────────────────────────────────────────────────────

def load_document(state: AgentState) -> AgentState:
    """Node 1: PDF laden und Text extrahieren."""
    print(f"📄 [Node 1] Lade Dokument: {Path(state['pdf_path']).name}")
    try:
        with pdfplumber.open(state["pdf_path"]) as pdf:
            pages = [p.extract_text() for p in pdf.pages if p.extract_text()]
            text = "\n\n".join(pages)
        print(f"   ✅ {len(text)} Zeichen extrahiert ({len(pages)} Seiten)")
        return {**state, "raw_text": text, "error": None}
    except Exception as e:
        return {**state, "error": f"PDF-Fehler: {e}"}


def extract_structure(state: AgentState) -> AgentState:
    """Node 2: Claude extrahiert strukturierte Daten (mit Pydantic-Schema)."""
    if state.get("error"):
        return state

    attempt = state.get("extraction_attempts", 0) + 1
    print(f"🤖 [Node 2] Claude analysiert (Versuch {attempt}/3)...")

    llm = ChatOllama(model="llama3.2", temperature=0)
    schema = DocumentResult.model_json_schema()

    prompt = f"""Analysiere das folgende Dokument und extrahiere Informationen.
Antworte NUR mit validem JSON gemäß diesem Schema (keine Erklärungen, kein Markdown):
{json.dumps(schema, ensure_ascii=False, indent=2)}

Dokument (max. 3000 Zeichen):
{state['raw_text'][:3000]}

JSON:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()
    if "```" in raw:
        import re
        m = re.search(r'\{[\s\S]*\}', raw)
        raw = m.group() if m else raw

    try:
        data = json.loads(raw)
        validated = DocumentResult(**data)
        print(f"   ✅ Extraktion erfolgreich (confidence: {validated.confidence})")
        return {**state, "result": validated.model_dump(), "extraction_attempts": attempt}
    except Exception as e:
        print(f"   ⚠️  Validierungsfehler: {e}")
        return {**state, "result": None, "extraction_attempts": attempt, "error": str(e)}


def generate_report(state: AgentState) -> AgentState:
    """Node 3: Lesbaren Report aus validiertem Ergebnis erstellen."""
    if not state.get("result"):
        return {**state, "report": f"❌ Analyse fehlgeschlagen: {state.get('error')}"}

    r = state["result"]
    lines = [
        f"{'='*60}",
        f"  {Path(state['pdf_path']).name}",
        f"{'='*60}",
        f"📄 Typ:          {r.get('dokumenttyp', '—')}",
        f"📅 Datum:        {r.get('datum') or '—'}",
        f"📤 Absender:     {r.get('absender') or '—'}",
        f"📥 Empfänger:    {r.get('empfaenger') or '—'}",
        f"🎯 Konfidenz:    {r.get('confidence', '—')}",
        f"\n💬 Zusammenfassung:\n   {r.get('zusammenfassung', '—')}",
    ]
    if r.get("schluessel_felder"):
        lines.append("\n🔑 Schlüsselfelder:")
        for f in r["schluessel_felder"]:
            lines.append(f"   • {f['bezeichnung']}: {f['wert']}")
    lines.append(f"{'='*60}")

    report = "\n".join(lines)
    print(report)
    return {**state, "report": report}


# ── Routing: Retry bei niedrigem Confidence oder Fehler ──────────────────────

def should_retry(state: AgentState) -> str:
    if state.get("error") and state.get("extraction_attempts", 0) < 3:
        print("   🔄 Retry...")
        return "extract_structure"
    return "generate_report"


# ── Graph aufbauen ────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("load_document", load_document)
    graph.add_node("extract_structure", extract_structure)
    graph.add_node("generate_report", generate_report)

    graph.set_entry_point("load_document")
    graph.add_edge("load_document", "extract_structure")
    graph.add_conditional_edges("extract_structure", should_retry)
    graph.add_edge("generate_report", END)

    return graph.compile()


# ── Main ──────────────────────────────────────────────────────────────────────

def process_document(pdf_path: str) -> dict:
    app = build_graph()
    initial_state: AgentState = {
        "pdf_path": pdf_path,
        "raw_text": "",
        "extraction_attempts": 0,
        "result": None,
        "error": None,
        "report": None,
    }
    final_state = app.invoke(initial_state)
    return final_state


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python agent.py <pdf_path>")
        sys.exit(1)
    process_document(sys.argv[1])

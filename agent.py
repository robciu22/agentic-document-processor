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
    """Node 2: Claude extrahiert strukturierte Daten — mit internem Retry (max 3x)."""
    if state.get("error"):
        return state

    llm = ChatOllama(model="llama3.2", temperature=0)

    prompt = f"""Analysiere das folgende Dokument und extrahiere Informationen.
Antworte NUR mit validem JSON in exakt diesem Format (keine Erklärungen, kein Markdown):
{{
  "dokumenttyp": "Rechnung | Vertrag | Angebot | Verordnung | Brief | Sonstiges",
  "datum": "YYYY-MM-DD oder null",
  "absender": "Name des Absenders oder null",
  "empfaenger": "Name des Empfängers oder null",
  "zusammenfassung": "2-3 Sätze über den Kerninhalt",
  "schluessel_felder": [
    {{"bezeichnung": "Beispiel-Feld", "wert": "Beispiel-Wert"}},
    {{"bezeichnung": "Weiteres Feld", "wert": "Weiterer Wert"}}
  ],
  "confidence": "hoch | mittel | niedrig"
}}

Dokument (max. 3000 Zeichen):
{state['raw_text'][:3000]}

JSON:"""

    last_error = None
    for attempt in range(1, 4):
        print(f"🤖 [Node 2] Analysiere (Versuch {attempt}/3)...")
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            raw = response.content.strip()
            if "```" in raw:
                import re
                m = re.search(r'\{[\s\S]*\}', raw)
                raw = m.group() if m else raw
            data = json.loads(raw)
            validated = DocumentResult(**data)
            print(f"   ✅ Extraktion erfolgreich (confidence: {validated.confidence})")
            return {**state, "result": validated.model_dump(), "extraction_attempts": attempt, "error": None}
        except Exception as e:
            last_error = str(e)
            print(f"   ⚠️  Versuch {attempt} fehlgeschlagen: {e}")

    return {**state, "result": None, "extraction_attempts": 3, "error": last_error}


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


# ── Graph aufbauen (linear — Retry ist intern in extract_structure) ───────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("load_document", load_document)
    graph.add_node("extract_structure", extract_structure)
    graph.add_node("generate_report", generate_report)

    graph.set_entry_point("load_document")
    graph.add_edge("load_document", "extract_structure")
    graph.add_edge("extract_structure", "generate_report")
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

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
import os
from datetime import datetime, timedelta
import requests
from google import genai
from pydantic import BaseModel

# Configurazione Client Gemini (imposta GEMINI_API_KEY nelle variabili d'ambiente)
client = genai.Client()

# Mappatura Ambiti del Sapere -> Categorie arXiv
DOMAINS = {
    "Matematica Pura": "cat:math.* AND (all:AI OR all:LLM OR all:Lean OR all:formalization)",
    "Biologia Molecolare": "cat:q-bio.* AND (all:protein OR all:genomics OR all:deep learning)",
    "Fisica Teorica": "cat:physics.* AND (all:neural OR all:quantum OR all:simulation)",
    "Scienza dei Materiali": "cat:cond-mat.* AND (all:crystal OR all:generative OR all:catalyst)"
}

# Schema JSON garantito per il Triage LLM
class PaperEvaluation(BaseModel):
    is_relevant_breakthrough: bool
    impact_score: int  # 0 - 100
    verification_level: str  # "MACHINE_VERIFIED" | "PEER_REVIEWED" | "PREPRINT_WITH_CODE" | "PREPRINT_ONLY"
    one_line_summary_it: str
    has_formal_proof_or_repo: bool

def fetch_arxiv(query: str, max_results: int = 10) -> list[dict]:
    """Interroga l'API ufficiale di arXiv."""
    base_url = "http://export.arxiv.org/api/query?"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending"
    }
    url = base_url + urllib.parse.urlencode(params)
    response = urllib.request.urlopen(url).read()
    root = ET.fromstring(response)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    
    papers = []
    for entry in root.findall("atom:entry", ns):
        arxiv_id = entry.find("atom:id", ns).text.split("/abs/")[-1]
        title = " ".join(entry.find("atom:title", ns).text.split())
        abstract = " ".join(entry.find("atom:summary", ns).text.split())
        published = entry.find("atom:published", ns).text
        papers.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "abstract": abstract,
            "published": published
        })
    return papers

def enrich_with_openalex(title: str, email: str = "tuamail@esempio.it") -> dict:
    """Incrocia il paper con OpenAlex per verificare istituzioni, citazioni e stato peer-review."""
    url = "https://api.openalex.org/works"
    params = {
        "search": title,
        "per-page": 1,
        "mailto": email
    }
    try:
        res = requests.get(url, params=params, timeout=10).json()
        results = res.get("results", [])
        if not results:
            return {"found": False, "citations": 0, "institutions": [], "is_oa": False}
        
        work = results[0]
        institutions = []
        for authorship in work.get("authorships", []):
            for inst in authorship.get("institutions", []):
                if inst.get("display_name"):
                    institutions.append(inst["display_name"])
                    
        return {
            "found": True,
            "openalex_id": work.get("id"),
            "citations": work.get("cited_by_count", 0),
            "institutions": list(set(institutions)),
            "type": work.get("type"), # es. 'article' vs 'preprint'
            "is_oa": work.get("open_access", {}).get("is_oa", False)
        }
    except Exception as e:
        return {"found": False, "error": str(e)}

def evaluate_paper_with_llm(paper: dict, openalex_data: dict) -> PaperEvaluation:
    """Usa Gemini per filtrare il rumore e assegnare il badge di verifica."""
    prompt = f"""
    Analizza questo paper scientifico e i suoi metadati OpenAlex.
    Scarta qualsiasi lavoro puramente speculativo, privo di rigore o clickbait.
    
    TITOLO: {paper['title']}
    ABSTRACT: {paper['abstract']}
    ISTITUZIONI RILEVATE (OpenAlex): {openalex_data.get('institutions', [])}
    CITAZIONI OPENALEX: {openalex_data.get('citations', 0)}
    
    Criteri:
    - Se menziona dimostrazioni formali (es. Lean 4, Coq, Isabelle) -> verification_level = "MACHINE_VERIFIED"
    - Se ha citazioni > 5 o tipo 'article' su rivista -> verification_level = "PEER_REVIEWED"
    - Se include link GitHub/HuggingFace o dataset riproducibili -> verification_level = "PREPRINT_WITH_CODE"
    - Altrimenti -> "PREPRINT_ONLY"
    """
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": PaperEvaluation,
            "temperature": 0.1
        }
    )
    return PaperEvaluation.model_validate_json(response.text)

def compute_traffic_light(validated_papers: list[dict], baseline_monthly_avg: float) -> str:
    """Calcola lo stato del semaforo in base ai paper validati negli ultimi 30 giorni."""
    count = len(validated_papers)
    if count == 0:
        return "STASIS"
    
    max_impact = max(p["evaluation"]["impact_score"] for p in validated_papers)
    has_machine_or_peer = any(
        p["evaluation"]["verification_level"] in ["MACHINE_VERIFIED", "PEER_REVIEWED"]
        for p in validated_papers
    )
    momentum_ratio = count / max(baseline_monthly_avg, 1.0)
    
    if max_impact >= 88 and has_machine_or_peer and momentum_ratio >= 2.0:
        return "HOT"       # 🔥 Accelerazione critica + scoperta verificata
    elif momentum_ratio >= 1.2 and has_machine_or_peer:
        return "GROWING"   # 🟢 Crescita costante e verificata
    elif count > 0:
        return "RAMP_UP"   # 🟡 Segnali esplorativi in preparazione
    return "STASIS"        # ⚪ Nessun movimento rilevante

def run_pipeline():
    dashboard_payload = {"updated_at": datetime.utcnow().isoformat(), "domains": {}}
    
    for domain_name, arxiv_query in DOMAINS.items():
        print(f"🔍 Scansione ambito: {domain_name}...")
        raw_papers = fetch_arxiv(arxiv_query, max_results=5)
        validated = []
        
        for p in raw_papers:
            oa_data = enrich_with_openalex(p["title"])
            eval_result = evaluate_paper_with_llm(p, oa_data)
            
            # Filtro Anti-Rumore: teniamo solo paper rilevanti con score >= 65
            if eval_result.is_relevant_breakthrough and eval_result.impact_score >= 65:
                validated.append({
                    **p,
                    "openalex": oa_data,
                    "evaluation": eval_result.model_dump()
                })
                
        status = compute_traffic_light(validated, baseline_monthly_avg=1.5)
        dashboard_payload["domains"][domain_name] = {
            "status": status,
            "validated_count": len(validated),
            "papers": validated
        }
        
    with open("frontier_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2, ensure_ascii=False)
    print("✅ Pipeline completata! Dati salvati in frontier_data.json")

if __name__ == "__main__":
    run_pipeline()

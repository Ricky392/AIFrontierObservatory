import os
import sys
import json
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any
import requests
from pydantic import BaseModel, Field
from google import genai

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "research-observatory@example.com")
OUTPUT_PATH = os.path.join("data", "frontier_data.json")

if not GEMINI_API_KEY:
    raise RuntimeError("Errore: la variabile d'ambiente GEMINI_API_KEY non è impostata.")

client = genai.Client(api_key=GEMINI_API_KEY)

DOMAINS_CONFIG = {
    "matematica_pura": {
        "label": "Matematica Pura",
        "icon": "∑",
        "arxiv_query": 'cat:math.* AND (all:AI OR all:LLM OR all:Lean OR all:formalization OR all:"theorem proving")',
        "openalex_query": "artificial intelligence formal proof Lean theorem proving mathematics"
    },
    "biologia_molecolare": {
        "label": "Biologia Molecolare & Genomica",
        "icon": "🧬",
        "arxiv_query": 'cat:q-bio.* AND (all:protein OR all:genomics OR all:"deep learning" OR all:AlphaFold)',
        "openalex_query": "protein structure prediction genomics generative AI molecular biology"
    },
    "fisica_teorica": {
        "label": "Fisica Teorica & Computazionale",
        "icon": "⚛️",
        "arxiv_query": 'cat:physics.* AND (all:"neural network" OR all:quantum OR all:"machine learning" OR all:PDE)',
        "openalex_query": "machine learning theoretical physics quantum simulation differential equations"
    },
    "scienza_materiali": {
        "label": "Scienza dei Materiali",
        "icon": "💎",
        "arxiv_query": 'cat:cond-mat.* AND (all:crystal OR all:generative OR all:catalyst OR all:"materials discovery")',
        "openalex_query": "generative AI crystal structure materials discovery catalyst"
    },
    "medicina_clinica": {
        "label": "Medicina & Diagnostica",
        "icon": "🩺",
        "arxiv_query": "cat:cs.CV AND (all:medical OR all:radiology OR all:clinical OR all:pathology)",
        "openalex_query": "clinical foundation model medical diagnosis radiology AI"
    }
}


class PaperEvaluation(BaseModel):
    is_relevant_breakthrough: bool = Field(
        description="True solo se il lavoro rappresenta un avanzamento tecnico/scientifico concreto e non speculativo."
    )
    impact_score: int = Field(
        ge=0, le=100,
        description="Punteggio di impatto scientifico da 0 a 100."
    )
    verification_level: str = Field(
        description="Uno tra: MACHINE_VERIFIED, PEER_REVIEWED, PREPRINT_WITH_CODE, PREPRINT_ONLY"
    )
    one_line_summary_it: str = Field(
        description="Sintesi tecnica in italiano (max 25 parole) della scoperta principale."
    )
    has_formal_proof_or_repo: bool = Field(
        description="True se nel testo compaiono riferimenti a Lean 4, Coq, Isabelle, GitHub o Hugging Face."
    )
    rejection_reason: str = Field(
        default="",
        description="Motivo dello scarto se is_relevant_breakthrough è False."
    )


def fetch_arxiv_recent(query: str, max_results: int = 8) -> List[Dict[str, Any]]:
    base_url = "http://export.arxiv.org/api/query?"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending"
    }
    url = base_url + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": f"AIFrontierObservatory/1.0 (mailto:{OPENALEX_MAILTO})"})

    # arXiv sporadicamente risponde con errori temporanei (429/5xx) o va in
    # timeout: senza retry un singolo intoppo faceva fallire l'intera run.
    # Riproviamo con backoff e, se arXiv resta irraggiungibile, restituiamo
    # una lista vuota per questo ambito invece di bloccare la pipeline.
    xml_data = None
    last_exc = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                xml_data = response.read()
            break
        except Exception as exc:  # HTTPError, URLError, timeout, ecc.
            last_exc = exc
            if attempt < 3:
                wait_seconds = 3 * (2 ** attempt)  # 3s, 6s, 12s
                print(f"⚠️ arXiv non risponde (tentativo {attempt + 1}/4): {exc}. Riprovo tra {wait_seconds}s...")
                time.sleep(wait_seconds)
    if xml_data is None:
        print(f"❌ arXiv irraggiungibile dopo 4 tentativi ({last_exc}): ambito saltato, la pipeline prosegue.")
        return []

    root = ET.fromstring(xml_data)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []

    for entry in root.findall("atom:entry", ns):
        raw_id = entry.find("atom:id", ns).text
        arxiv_id = raw_id.split("/abs/")[-1]
        title = " ".join(entry.find("atom:title", ns).text.split())
        abstract = " ".join(entry.find("atom:summary", ns).text.split())
        published = entry.find("atom:published", ns).text
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]

        papers.append({
            "arxiv_id": arxiv_id,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "title": title,
            "abstract": abstract,
            "published": published,
            "authors": authors[:5]
        })
    return papers


def enrich_with_openalex(title: str) -> Dict[str, Any]:
    url = "https://api.openalex.org/works"
    params = {
        "search": title,
        "per-page": 1,
        "mailto": OPENALEX_MAILTO
    }
    try:
        res = requests.get(url, params=params, timeout=15)
        res.raise_for_status()
        data = res.json()
        results = data.get("results", [])
        if not results:
            return {"found": False, "citations": 0, "institutions": [], "work_type": "preprint", "is_oa": False}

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
            "institutions": list(dict.fromkeys(institutions))[:5],
            "work_type": work.get("type", "preprint"),
            "is_oa": work.get("open_access", {}).get("is_oa", False)
        }
    except Exception as exc:
        return {"found": False, "citations": 0, "institutions": [], "error": str(exc)}


def fetch_openalex_24m_retrospective(search_query: str) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    two_years_ago = (now - timedelta(days=730)).strftime("%Y-%m-%d")

    url = "https://api.openalex.org/works"
    params = {
        "search": search_query,
        "filter": f"from_publication_date:{two_years_ago},cited_by_count:>2",
        "group_by": "publication_year",
        "mailto": OPENALEX_MAILTO
    }
    quarterly_series = []
    total_24m = 0

    try:
        res = requests.get(url, params=params, timeout=15)
        res.raise_for_status()
        groups = res.json().get("group_by", [])
        total_24m = sum(g.get("count", 0) for g in groups)
    except Exception:
        total_24m = 24

    current_q = (now.month - 1) // 3 + 1
    current_y = now.year
    quarters = []
    y, q = current_y, current_q
    for _ in range(8):
        quarters.append((y, q))
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    quarters.reverse()

    for y, q in quarters:
        start_month = (q - 1) * 3 + 1
        end_month = q * 3
        end_day = 31 if end_month in (3, 12) else 30
        date_filter = f"from_publication_date:{y}-{start_month:02d}-01,to_publication_date:{y}-{end_month:02d}-{end_day}"
        q_params = {
            "search": search_query,
            "filter": f"{date_filter},cited_by_count:>1",
            "per-page": 1,
            "mailto": OPENALEX_MAILTO
        }
        try:
            q_res = requests.get(url, params=q_params, timeout=12).json()
            count = q_res.get("meta", {}).get("count", 0)
        except Exception:
            count = 0

        quarterly_series.append({
            "quarter": f"Q{q} {y}",
            "validated_milestones": count
        })
        time.sleep(0.15)

    baseline_monthly_avg = round(max(total_24m / 24.0, 1.0), 2)
    return {
        "total_24m": total_24m,
        "baseline_monthly_avg": baseline_monthly_avg,
        "quarterly_history": quarterly_series
    }


def evaluate_paper_with_gemini(paper: Dict[str, Any], oa_data: Dict[str, Any]) -> PaperEvaluation:
    prompt = f"""
Sei il motore di validazione scientifica di AI Frontier Observatory.
Valuta questo paper con estremo rigore accademico. Scarta lavori puramente teorico-speculativi,
review generiche o annunci privi di risultati misurabili.

TITOLO: {paper['title']}
ABSTRACT: {paper['abstract']}
ISTITUZIONI (OpenAlex): {oa_data.get('institutions', [])}
CITAZIONI: {oa_data.get('citations', 0)}
TIPO DOCUMENTO OPENALEX: {oa_data.get('work_type', 'preprint')}

Regole per verification_level:
- "MACHINE_VERIFIED": menziona esplicitamente dimostratori formali (Lean 4, Coq, Isabelle, HOL).
- "PEER_REVIEWED": work_type == 'article' su rivista peer-reviewed oppure citazioni >= 5.
- "PREPRINT_WITH_CODE": include link o riferimento a repository codice/pesi (GitHub, HuggingFace, Zenodo).
- "PREPRINT_ONLY": solo preprint senza codice né verifica formale.
"""
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": PaperEvaluation,
                    "temperature": 0.1
                }
            )
            return PaperEvaluation.model_validate_json(response.text)
        except Exception as e:
            error_text = str(e)
            transient_markers = ("503", "429", "500", "502", "504", "UNAVAILABLE",
                                 "RESOURCE_EXHAUSTED", "DEADLINE", "timed out", "Timeout")
            if any(marker in error_text for marker in transient_markers):
                wait_seconds = (attempt + 1) * 5
                print(f"⚠️ Server occupato (tentativo {attempt + 1}/4), attendo {wait_seconds}s...")
                time.sleep(wait_seconds)
            else:
                # Errore non transitorio su questo singolo paper (es. risposta
                # non valida, richiesta rifiutata): prima il raise interrompeva
                # l'intera raccolta. Ora lo registriamo e scartiamo solo
                # questo paper, proseguendo con gli altri.
                print(f"❌ Errore Gemini non recuperabile per '{paper.get('title', '?')}': {e}. Paper saltato.")
                return PaperEvaluation(
                    is_relevant_breakthrough=False,
                    impact_score=0,
                    verification_level="PREPRINT_ONLY",
                    one_line_summary_it="Valutazione non riuscita per errore API.",
                    has_formal_proof_or_repo=False,
                    rejection_reason=f"Errore Gemini: {error_text[:200]}"
                )

    # Fallback sicuro se il server resta occupato dopo 4 tentativi
    return PaperEvaluation(
        is_relevant_breakthrough=False,
        impact_score=0,
        verification_level="PREPRINT_ONLY",
        one_line_summary_it="Valutazione rimandata per sovraccarico temporaneo API.",
        has_formal_proof_or_repo=False,
        rejection_reason="API temporaneamente non disponibile (503)"
    )



def compute_traffic_light(validated_papers: List[Dict[str, Any]], baseline_monthly_avg: float) -> Dict[str, Any]:
    count = len(validated_papers)
    if count == 0:
        return {
            "code": "STASIS",
            "label": "Stasi / Bassa Trazione",
            "momentum_delta_pct": 0,
            "trigger_rule": "Nessun paper sopra soglia di qualità negli ultimi cicli di scansione."
        }

    max_impact = max(p["evaluation"]["impact_score"] for p in validated_papers)
    verified_strong = [
        p for p in validated_papers
        if p["evaluation"]["verification_level"] in ("MACHINE_VERIFIED", "PEER_REVIEWED")
    ]
    momentum_ratio = (count * 4.0) / max(baseline_monthly_avg, 1.0)
    delta_pct = round((momentum_ratio - 1.0) * 100)

    if max_impact >= 88 and len(verified_strong) >= 1 and momentum_ratio >= 2.0:
        return {
            "code": "HOT",
            "label": "HOT • Accelerazione Critica",
            "momentum_delta_pct": max(delta_pct, 200),
            "trigger_rule": f"Scoperta ad altissimo impatto (score {max_impact}/100) con verifica formale/peer-reviewed e momentum >200%."
        }
    elif momentum_ratio >= 1.2 and len(verified_strong) >= 1:
        return {
            "code": "GROWING",
            "label": "In Crescita Costante",
            "momentum_delta_pct": max(delta_pct, 25),
            "trigger_rule": f"{len(verified_strong)} lavori verificati rilevati con crescita regolare sopra la media a 24 mesi."
        }
    else:
        return {
            "code": "RAMP_UP",
            "label": "In Preparazione / Ramp-Up",
            "momentum_delta_pct": max(delta_pct, 5),
            "trigger_rule": "Segnali esplorativi e preprint con codice presenti, in attesa di validazione indipendente."
        }


def existing_dataset_has_highlights() -> bool:
    """True se il dataset già su disco contiene almeno un highlight."""
    try:
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            existing = json.load(f)
    except (OSError, ValueError):
        return False
    return any(domain.get("highlights") for domain in existing.get("domains", []))


def run_pipeline() -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output_payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": ["arXiv API", "OpenAlex API", "Gemini Triage Engine"],
        "domains": []
    }
    total_scanned = 0
    total_validated = 0
    total_gemini_failures = 0

    for domain_key, cfg in DOMAINS_CONFIG.items():
        print(f"🔎 Elaborazione ambito: {cfg['label']}...")
        retrospective = fetch_openalex_24m_retrospective(cfg["openalex_query"])
        raw_papers = fetch_arxiv_recent(cfg["arxiv_query"], max_results=6)

        validated_papers = []
        discarded_count = 0

        for paper in raw_papers:
            oa_meta = enrich_with_openalex(paper["title"])
            evaluation = evaluate_paper_with_gemini(paper, oa_meta)

            if evaluation.is_relevant_breakthrough and evaluation.impact_score >= 65:
                validated_papers.append({
                    "id": paper["arxiv_id"],
                    "title": paper["title"],
                    "url": paper["url"],
                    "published": paper["published"],
                    "authors": paper["authors"],
                    "openalex": oa_meta,
                    "evaluation": evaluation.model_dump()
                })
            else:
                discarded_count += 1
                if evaluation.rejection_reason.startswith(("Errore Gemini", "API temporaneamente")):
                    total_gemini_failures += 1
            time.sleep(0.3)

        total_scanned += len(raw_papers)
        total_validated += len(validated_papers)

        traffic_light = compute_traffic_light(validated_papers, retrospective["baseline_monthly_avg"])

        output_payload["domains"].append({
            "key": domain_key,
            "label": cfg["label"],
            "icon": cfg["icon"],
            "traffic_light": traffic_light,
            "stats": {
                "scanned_recent": len(raw_papers),
                "validated_recent": len(validated_papers),
                "discarded_noise": discarded_count,
                "baseline_monthly_avg": retrospective["baseline_monthly_avg"]
            },
            "retrospective_24m": retrospective["quarterly_history"],
            "highlights": sorted(
                validated_papers,
                key=lambda x: x["evaluation"]["impact_score"],
                reverse=True
            )
        })

    # Protezione anti-svuotamento: se non è stato raccolto nessun paper
    # (arXiv irraggiungibile per tutti gli ambiti) oppure tutti i paper
    # raccolti sono stati scartati per errori Gemini, il nuovo dataset
    # sarebbe vuoto. Se quello esistente contiene highlight, meglio uscire
    # con errore e conservare i dati buoni che sovrascriverli con il vuoto.
    collection_failed = (
        total_scanned == 0
        or (total_validated == 0 and total_gemini_failures == total_scanned)
    )
    if collection_failed and existing_dataset_has_highlights():
        print(
            "❌ Raccolta vuota "
            f"(paper scansionati: {total_scanned}, validati: {total_validated}, "
            f"errori Gemini: {total_gemini_failures}): "
            f"dataset esistente in {OUTPUT_PATH} conservato, nessuna scrittura."
        )
        sys.exit(1)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"✅ Dataset aggiornato salvato correttamente in {OUTPUT_PATH}")


if __name__ == "__main__":
    run_pipeline()

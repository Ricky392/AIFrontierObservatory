# 🔭 AI Frontier Observatory — Repository Completo (Frontend + Backend)

Web app con design Neon e pipeline dati automatizzata per monitorare le frontiere di scoperta dell'IA nei vari ambiti del sapere umano (arXiv + OpenAlex + Gemini).

## 📂 Struttura del Pacchetto
- `index.html`: Dashboard interattiva Neon (Semaforo di Momentum + Heatmap Retrospettiva 24 mesi) collegata direttamente a `data/frontier_data.json`.
- `frontier_collector.py`: Script Python che interroga arXiv e OpenAlex, filtra il rumore con Gemini e aggiorna il JSON.
- `.github/workflows/update.yml`: Automazione GitHub Actions ogni 12 ore.
- `data/frontier_data.json`: Dataset JSON alimentato dalla pipeline.
- `requirements.txt`: Dipendenze Python.

## 🚀 Pubblicazione Gratuita su GitHub (100% da iPad/Browser)
1. Crea un nuovo repository pubblico o privato su GitHub.
2. Carica tutti i file estratti dallo ZIP (inclusa la cartella `.github/workflows/update.yml`).
3. Vai su **Settings → Secrets and variables → Actions** e aggiungi:
   - `GEMINI_API_KEY`: la tua API key di Google AI Studio.
   - `OPENALEX_MAILTO`: la tua email.
4. Vai su **Actions → Update AI Frontier Data → Run workflow** per popolare `data/frontier_data.json`.
5. Attiva **Settings → Pages** (branch `main`, cartella `/ (root)`) per avere la web app online e consultabile ovunque!

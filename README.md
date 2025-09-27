
# Smart Document Chat (RAG) — Day 3 (Streamlit UI)

Day 3 adds a **Streamlit UI** on top of the Day 2 backend:
- Upload **PDF/TXT** into a **namespace** (collection) via the UI
- Ask questions against that namespace
- Provider toggle (**local** or **openai**)
- Everything runs with **docker-compose**

## Run

```bash
docker compose up --build
# UI:       http://localhost:8501
# Backend:  http://localhost:8000
```

## How to demo
1. Open the UI → upload a small TXT/PDF (e.g., a short resume paragraph).
2. Pick a namespace (default: `default`) and provider (`local` recommended for demos without API key).
3. Ask: *"Who is the author?"* → see the answer + sources.

If you want OpenAI synthesis, re-run with an API key:
```bash
OPENAI_API_KEY=sk-... docker compose up --build
```
Then select **openai** as provider in the UI.

## Next steps
- Day 4 → Microservices split and CI/CD hardening (separate indexer/QA services)
- Day 5 → Helm chart + Ingress + Secrets for Kubernetes
- Day 6 → Observability (Prometheus/Grafana) and request metrics

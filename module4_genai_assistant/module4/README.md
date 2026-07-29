# Module 4 — Generative AI Powered HR Assistant
## Intelligent HR Analytics Platform

### Features
- **RAG Pipeline** — Retrieves relevant HR documents + generates intelligent answers
- **Live HR Snapshot** — Real-time stats from ML models in sidebar
- **8 Suggested Questions** — Click to ask instantly
- **Policy Knowledge Base** — 10 HR policy documents (leave, promotion, training etc.)
- **Conversational Chat UI** — Natural language questions and answers

---

### Setup

```bash
python -m venv venv
venv\Scripts\activate.bat       # Windows
source venv/bin/activate        # Mac/Linux

pip install -r requirements.txt

# Run the app (no training needed — uses pre-built models)
python app.py

# Open browser
http://localhost:5003
```

---

### Project Structure

```
module4/
├── app.py              # Flask API (3 endpoints)
├── rag_engine.py       # RAG pipeline, intent detection, response generation
├── requirements.txt
├── knowledge_base/
│   ├── employees.json
│   ├── attrition_model.pkl
│   ├── performance_model.pkl
│   ├── encoders.pkl
│   └── metrics.json
└── templates/
    └── index.html      # Chat dashboard UI
```

---

### How RAG Works

```
User asks question
        ↓
Intent Detection — what is the user asking about?
        ↓
Document Retrieval — find relevant HR policy docs
        ↓
Context Building — combine ML analytics + policy docs
        ↓
Response Generation — structured natural language answer
        ↓
Sources shown — which documents were used
```

---

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| /api/chat | POST | Send query, get RAG response |
| /api/suggestions | GET | 8 suggested questions |
| /api/snapshot | GET | Live HR metrics snapshot |

---

### Example Questions

- "Which employees are at highest risk of leaving?"
- "What is the attrition rate by department?"
- "What skills are most commonly missing?"
- "How many people do we need to hire next year?"
- "What is the leave policy?"
- "How can we reduce attrition in Sales?"

---

### Key Technologies

| Technology | Purpose |
|-----------|---------|
| RAG | Retrieval Augmented Generation pipeline |
| Flask | REST API backend |
| Keyword Retrieval | Simulates vector similarity search |
| Intent Detection | Routes query to correct analytics |
| HR Knowledge Base | 10 policy documents |

---

### Integration
- Consumes all outputs from Modules 1, 2, and 3
- Final user-facing interface of the platform
- In production: replace keyword retrieval with ChromaDB + sentence-transformers

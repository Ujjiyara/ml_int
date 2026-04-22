# AutoStream AI Agent

A LangGraph-powered conversational AI that converts social media conversations into qualified leads for AutoStream.

## Quick Start

### Prerequisites
- Python 3.9+
- Google AI Studio API key (Gemini)

### Setup
```bash
git clone <your-repo>
cd ml_int
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (or GEMINI_API_KEY)
```

### Ingest Knowledge Base (first run)
```bash
python scripts/ingest_kb.py
```

### Run Streamlit App
```bash
streamlit run ui/streamlit_app.py
```

### Run Tests
```bash
pytest tests/ -v
```

## Architecture Explanation
I chose LangGraph because this assignment needs deterministic, inspectable control over a multi-step flow. The lead capture sequence must always happen in a strict order (name, then email, then platform), and LangGraph allows this through explicit node transitions rather than relying on free-form LLM behavior. The graph begins with intent classification, then conditionally routes to either RAG retrieval or direct response generation. If high intent is detected, the graph enters a guarded collection path where routing is controlled by a state cursor (`collection_step`) instead of prompt text.

State is maintained in a single `AgentState` TypedDict that includes chat history, latest intent, retrieved context, lead fields, and collection status. In Streamlit, this state is persisted in `st.session_state`, preserving continuity across 5-6+ turns. RAG is implemented with a local Markdown knowledge base chunked by headings, embedded with Gemini embeddings, and stored in ChromaDB for similarity retrieval. This design cleanly separates concerns (intent, retrieval, response, collection, tool execution), improves testability, and makes future extension straightforward.

## WhatsApp Deployment (Webhook Plan)
Use Meta WhatsApp Cloud API with a FastAPI webhook service:
1. Verify webhook requests using `X-Hub-Signature-256` (HMAC-SHA256).
2. Parse sender number and incoming message.
3. Load serialized `AgentState` from Redis using `session:{phone_number}`.
4. Append user message, invoke the LangGraph agent, and persist updated state back to Redis with TTL.
5. Send the agent reply through Meta Graph API `/messages` endpoint.

This architecture keeps WhatsApp interactions stateful, secure, and horizontally scalable.

## Project Structure
```text
app/
  config.py
  state.py
  prompts.py
  rag.py
  nodes.py
  edges.py
  tools.py
  agent.py
knowledge_base/
  autostream_kb.md
scripts/
  ingest_kb.py
tests/
  test_intent.py
  test_rag.py
  test_lead_flow.py
ui/
  streamlit_app.py
```

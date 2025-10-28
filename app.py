import os
import re
import uuid
import json
import html as pyhtml
import requests
import streamlit as st
from PyPDF2 import PdfReader
from docx import Document
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---- Config ----

# Load configuration from environment variables
AOAI_KEY = os.getenv("AOAI_KEY")
AOAI_ENDPOINT = os.getenv("AOAI_ENDPOINT")              # e.g. https://<aoai>.openai.azure.com
AOAI_EMBED_DEPLOY = os.getenv("AOAI_EMBED_DEPLOY", "text-embedding-3-large")          # e.g. text-embedding-3-large deployment name
AOAI_GPT_DEPLOY = os.getenv("AOAI_GPT_DEPLOY", "gpt-4.1")              # e.g. gpt-4-1 deployment name
AOAI_API_VERSION = os.getenv("AOAI_API_VERSION", "2024-12-01-preview")

SEARCH_ENDPOINT = os.getenv("SEARCH_ENDPOINT")            # e.g. https://<search>.search.windows.net
SEARCH_KEY = os.getenv("SEARCH_KEY")
SEARCH_INDEX = os.getenv("SEARCH_INDEX", "docs-rag")
SEARCH_API_VERSION = os.getenv("SEARCH_API_VERSION", "2025-09-01")  # supports vectorQueries

# Admin password from environment
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "12345")

# Validate required environment variables
required_vars = {
    "AOAI_KEY": AOAI_KEY,
    "AOAI_ENDPOINT": AOAI_ENDPOINT,
    "SEARCH_ENDPOINT": SEARCH_ENDPOINT,
    "SEARCH_KEY": SEARCH_KEY
}

missing_vars = [var for var, value in required_vars.items() if not value]
if missing_vars:
    st.error(f"Missing required environment variables: {', '.join(missing_vars)}")
    st.stop()


# ---- Clients ----

# ---- Clients ----
aoai = AzureOpenAI(
    api_key=AOAI_KEY,
    api_version=AOAI_API_VERSION,
    azure_endpoint=AOAI_ENDPOINT
)

# ---- Global UI CSS for chat alignment/bubbles ----
st.markdown(
    """
    <style>
      /* Page tweaks */
      .main { padding-top: 0.5rem; }
      /* Chat container */
      .chat-wrap { width: 100%; }
      /* A single message row (flex) */
      .msg-row {
        display: flex;
        margin: 6px 0;
        width: 100%;
      }
      /* Left (assistant) alignment */
      .left { justify-content: flex-start; }
      /* Right (user) alignment */
      .right { justify-content: flex-end; }

      /* The bubble itself */
      .bubble {
        max-width: 80%;
        padding: 10px 14px;
        border-radius: 16px;
        line-height: 1.4;
        word-wrap: break-word;
        box-shadow: 0 1px 2px rgba(0,0,0,0.06);
        font-size: 0.95rem;
      }

      /* Assistant bubble (left) */
      .assistant-bubble {
        background: #F1F0F0;
        color: #111;
        border-top-left-radius: 8px;
      }

      /* User bubble (right) */
      .user-bubble {
        background: #DCF8C6;
        color: #111;
        border-top-right-radius: 8px;
      }

      /* Optional: give a tiny gap from edges on small screens */
      @media (max-width: 600px) {
        .bubble { max-width: 92%; }
      }
    </style>
    """,
    unsafe_allow_html=True
)

# ---- Helpers ----
def ensure_index():
    """Create the Azure AI Search index if it doesn't exist."""
    idx_url = f"{SEARCH_ENDPOINT}/indexes/{SEARCH_INDEX}?api-version={SEARCH_API_VERSION}"
    headers = {"api-key": SEARCH_KEY, "Content-Type": "application/json"}

    r = requests.get(idx_url, headers=headers)
    if r.status_code == 200:
        return  # already exists

    # NOTE: fileName set to retrievable=True so we CAN return it if you later want sources.
    schema = {
        "name": SEARCH_INDEX,
        "fields": [
            {"name": "id", "type": "Edm.String", "key": True, "filterable": True, "sortable": True},
            {"name": "fileName", "type": "Edm.String", "filterable": True, "facetable": True, "retrievable": True},
            {"name": "page", "type": "Edm.Int32", "filterable": True, "sortable": True},
            {"name": "chunk", "type": "Edm.String", "searchable": True, "retrievable": True},
            {
                "name": "contentVector",
                "type": "Collection(Edm.Single)",
                "searchable": True,
                "retrievable": False,
                "dimensions": 3072,  # text-embedding-3-large
                "vectorSearchProfile": "vsg"
            }
        ],
        "vectorSearch": {
            "algorithms": [
                {"name": "hnsw", "kind": "hnsw", "parameters": {"metric": "cosine"}}
            ],
            "profiles": [
                {"name": "vsg", "algorithm": "hnsw"}
            ]
        }
    }
    r = requests.put(
        f"{SEARCH_ENDPOINT}/indexes/{SEARCH_INDEX}?api-version={SEARCH_API_VERSION}",
        headers=headers,
        data=json.dumps(schema),
    )
    r.raise_for_status()

def embed_text(text: str):
    resp = aoai.embeddings.create(input=text, model=AOAI_EMBED_DEPLOY)
    return resp.data[0].embedding  # list[float]

def chunk_text(text: str, max_chars=1200, overlap=100):
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+max_chars]
        chunks.append(chunk)
        i += max_chars - overlap
    return chunks

def extract_text(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join([p.extract_text() or "" for p in reader.pages])
    elif uploaded_file.name.lower().endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join([p.text for p in doc.paragraphs])
    else:
        return uploaded_file.read().decode("utf-8", errors="ignore")

def upsert_docs(items):
    url = f"{SEARCH_ENDPOINT}/indexes/{SEARCH_INDEX}/docs/index?api-version={SEARCH_API_VERSION}"
    headers = {"api-key": SEARCH_KEY, "Content-Type": "application/json"}
    payload = {"value": items}
    r = requests.post(url, headers=headers, data=json.dumps(payload))
    if r.status_code != 200:
        print("==== Azure error response ====")
        print(r.text)
    r.raise_for_status()
    return r.json()

def vector_search(query_embedding, k=5):
    url = f"{SEARCH_ENDPOINT}/indexes/{SEARCH_INDEX}/docs/search?api-version={SEARCH_API_VERSION}"
    headers = {"api-key": SEARCH_KEY, "Content-Type": "application/json"}
    body = {
        "select": "id,fileName,page,chunk",
        "vectorQueries": [
            {
                "kind": "vector",
                "vector": query_embedding,   # must be 3072 floats for text-embedding-3-large
                "fields": "contentVector",
                "k": k
            }
        ]
    }
    r = requests.post(url, headers=headers, data=json.dumps(body))
    if r.status_code != 200:
        print("==== Azure search error ====")
        print(r.text)
    r.raise_for_status()
    return r.json().get("value", [])

def answer_with_gpt(question, context_chunks, history, hits=None, top_k_sources=1):
    # Build context for GPT
    context = "\n\n".join([f"- {c}" for c in context_chunks]) if context_chunks else ""

    # Prepare citations (but don't append yet)
    citations = ""
    if hits:
        seen = set()
        unique = []
        for h in hits[:top_k_sources]:  # only top 1 by default
            key = (h.get("fileName"), h.get("page"))
            if key not in seen:
                seen.add(key)
                unique.append(f"[{h.get('fileName')}, page {h.get('page')}]")
        citations = "\n".join(unique)

    # Prompt for GPT
    prompt = (
        "Answer the question using only the information from the context below.\n"
        "If the answer is not in the context, reply 'I don't know'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    # Build conversation
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    resp = aoai.chat.completions.create(
        model=AOAI_GPT_DEPLOY,
        messages=messages,
        max_tokens=350,
        temperature=0.2
    )
    answer = resp.choices[0].message.content

    # Append sources ONLY if user explicitly asked
    question_lower = question.lower()
    if any(word in question_lower for word in ["source", "page", "where", "citation", "reference"]):
        if hits and citations.strip():
            answer += f"\n\nSources:\n{citations}"

    return answer

def rewrite_query(latest_question, history):
    """Rewrites vague follow-ups into standalone questions using chat history."""
    context_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-4:]])  # last few messages
    prompt = (
        f"You are a query rewriter. Rewrite the user's latest question so it is standalone.\n"
        f"Chat history:\n{context_text}\n\n"
        f"Latest question: {latest_question}\n\n"
        "Rewritten standalone question:"
    )

    resp = aoai.chat.completions.create(
        model=AOAI_GPT_DEPLOY,
        messages=[{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": prompt}],
        max_tokens=100,
        temperature=0.0
    )
    return resp.choices[0].message.content.strip()

# ---- Simple HTML bubble renderer (forces alignment) ----
def render_message(role: str, content: str):
    # role: "user" => right; "assistant" => left
    safe = pyhtml.escape(content).replace("\n", "<br>")
    side_class = "right" if role == "user" else "left"
    bubble_class = "user-bubble" if role == "user" else "assistant-bubble"
    html = f"""
      <div class="chat-wrap">
        <div class="msg-row {side_class}">
          <div class="bubble {bubble_class}">{safe}</div>
        </div>
      </div>
    """
    st.markdown(html, unsafe_allow_html=True)

# ---- UI ----
st.title("🤖 AI Chatbot")

role = st.sidebar.radio("Choose role", ["Admin", "User (Chatbot)"])

ensure_index()

if role == "Admin":
    pwd = st.text_input("🔒 Enter Admin Password", type="password")
    if pwd == ADMIN_PASSWORD:
        st.success("✅ Access granted. You can now upload files.")
        up = st.file_uploader("Upload PDF/DOCX (or TXT)", type=["pdf", "docx", "txt"])
        if up is not None and st.button("Process & Store"):
            text = extract_text(up) or ""
            chunks = [c for c in chunk_text(text) if c.strip()]
            results = []
            safe_file = re.sub(r'[^a-zA-Z0-9_\-=]', '_', up.name)
            for idx, c in enumerate(chunks, start=1):
                emb = embed_text(c)
                item = {
                    "@search.action": "mergeOrUpload",
                    "id": f"{safe_file}-{uuid.uuid4()}",
                    "fileName": up.name,
                    "page": idx,
                    "chunk": c,
                    "contentVector": emb
                }
                results.append(item)
            try:
                upsert_docs(results)
            except Exception as e:
                st.error(f"Error while uploading: {e}")
                st.stop()
            st.success(f"Stored {len(results)} chunks in Azure AI Search.")
    elif pwd:  # If entered but not correct
        st.error("Wrong password. Access denied.")

elif role == "User (Chatbot)":
    # Initialize chat memory
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list of {"role": "user"/"assistant", "content": "..."}

    # Render chat history with forced alignment
    for msg in st.session_state.messages:
        render_message(msg["role"], msg["content"])

    # Chat input at bottom
    prompt = st.chat_input("Ask something about the uploaded docs...")
    if prompt:
        # Add and render user message (right)
        st.session_state.messages.append({"role": "user", "content": prompt})
        render_message("user", prompt)

        # Retrieve and answer
        try:
            # 👉 Rewrite query if it's vague (page?, source?, etc.)
            query_for_embedding = rewrite_query(prompt, st.session_state.messages)

            # Use rewritten query for search
            qemb = embed_text(query_for_embedding)
            hits = vector_search(qemb, k=3)  # smaller k reduces noise
            top_chunks = [h["chunk"] for h in hits]

            # Build minimal history (only roles user/assistant)
            history = [m for m in st.session_state.messages if m["role"] in ["user", "assistant"]]
            ans = answer_with_gpt(prompt, top_chunks, history, hits)

            # Add and render assistant message (left)
            st.session_state.messages.append({"role": "assistant", "content": ans})
            render_message("assistant", ans)

        except Exception as e:
            st.error(f"Error while querying: {e}")
            st.stop()

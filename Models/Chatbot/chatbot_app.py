"""
chatbot_app.py - Aviation Safety RAG chatbot (Streamlit)

How a question is answered:
  1. The question is embedded on your laptop with mixedbread-ai/mxbai-embed-xsmall-v1
     (OpenVINO int8 through Optimum Intel - the same model used for the stored vectors).
  2. Zilliz Cloud (Milvus) collection `aviation_reports` is searched:
     Hybrid (dense + BM25 merged with RRF), Vector only, or BM25 only.
  3. Matching chunks are grouped by report_uid, so each report appears once.
  4. Qwen3-1.7B (OpenVINO int4, Optimum Intel) runs locally and answers ONLY from those reports.
  5. The sources are shown under the answer, with the full record from MongoDB.

Run:    python -m streamlit run chatbot_app.py
Needs:  python -m pip install streamlit "optimum[openvino]" pymilvus pymongo "sentence-transformers[openvino]"
Env:    ZILLIZ_URI, ZILLIZ_TOKEN   (optional: MONGO_URI)
"""

import json
import math
import os
from pathlib import Path
from collections import OrderedDict
from threading import Thread

import streamlit as st

# ----------------------------------------------------------------- settings
# Models (both downloaded automatically from Hugging Face on first run, then cached):
#   Embedding: mixedbread-ai/mxbai-embed-xsmall-v1  https://huggingface.co/mixedbread-ai/mxbai-embed-xsmall-v1
#   LLM:       OpenVINO/Qwen3-1.7B-int4-ov (Intel's OpenVINO int4 version of Qwen/Qwen3-1.7B by the Qwen team, Alibaba Cloud)
#              https://huggingface.co/OpenVINO/Qwen3-1.7B-int4-ov
EMBED_MODEL = "mixedbread-ai/mxbai-embed-xsmall-v1"
OV_FILE = "openvino/openvino_model_qint8_quantized.xml"
# Use the model folder inside the project (Backend\Models\Qwen3-1.7B-int4-ov) if it exists,
# otherwise download it from Hugging Face on the first run.
LOCAL_LLM = Path(__file__).resolve().parent.parent / "Qwen3-1.7B-int4-ov"
LLM_MODEL = str(LOCAL_LLM) if LOCAL_LLM.is_dir() else "OpenVINO/Qwen3-1.7B-int4-ov"
MILVUS_COLLECTION = "aviation_reports"
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "AviationDB_clean"
COLLECTIONS = {"NTSB": "NTSB_clean", "SDR": "SDR_clean", "ASRS": "ASRS_clean"}

CHUNKS_PER_REPORT_SHOWN = 4     # chunks fetched from Milvus per report shown (several chunks can be from one report)
MIN_CANDIDATE_CHUNKS = 40
RRF_K = 60                      # standard RRF constant
MAX_CHUNKS_PER_REPORT = 2       # chunks of one report given to the LLM
CONTEXT_CHARS_PER_REPORT = 3000
HISTORY_TURNS = 3               # previous question/answer pairs sent to the LLM
MAX_NEW_TOKENS = 1024

SYSTEM_PROMPT = """You are an aviation safety analyst assistant. You answer questions using ONLY the \
aviation safety reports given in the user's message. They come from NASA ASRS (voluntary incident \
reports), NTSB accident/incident investigations and FAA Service Difficulty Reports (SDR).

Rules:
- Base every statement on the provided reports and cite their IDs in square brackets, \
e.g. [ASRS-1234567] or [NTSB-ERA22LA123].
- If the reports do not contain enough information to answer, say so clearly. Never invent facts.
- When asked about causes, trends or common factors, summarise the patterns across the reports.
- Be concise and factual. Use short paragraphs or bullet points."""


# ------------------------------------------------------- cached resources
# AI WAS USED HERE FOR CACHING THE RESOUCES - HUUGING FACE CHACHE
@st.cache_resource(show_spinner="Loading the embedding model (Optimum Intel / OpenVINO)...")
def load_embedder():
    from sentence_transformers import SentenceTransformer
    try:
        model = SentenceTransformer(EMBED_MODEL, device="cpu", backend="openvino",
                                    model_kwargs={"file_name": OV_FILE})
        backend = "OpenVINO int8 (Optimum Intel)"
    except Exception:
        import torch
        model = SentenceTransformer(EMBED_MODEL, device="cpu", model_kwargs={"dtype": torch.float32})
        backend = "PyTorch float32 (OpenVINO not available)"
    model.max_seq_length = 512
    return model, backend


@st.cache_resource(show_spinner="Loading Qwen3-1.7B with Optimum Intel (first time: ~1 GB automatic fetch)...")
def load_llm():
    from optimum.intel import OVModelForCausalLM
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = OVModelForCausalLM.from_pretrained(LLM_MODEL)
    return model, tokenizer


@st.cache_resource(show_spinner="Connecting to Zilliz...")
def get_milvus():
    from pymilvus import MilvusClient
    uri, token = os.environ.get("ZILLIZ_URI"), os.environ.get("ZILLIZ_TOKEN")
    if not uri or not token:
        return None
    return MilvusClient(uri=uri, token=token)


@st.cache_resource(show_spinner="Connecting to MongoDB...")
def get_mongo():
    from pymongo import MongoClient
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        return client[DB_NAME]
    except Exception:
        return None

# AI WAS USED TILL HERE..NOWHERE ELSE SIR..SORRY SIR..WE APOLOGISE.
# ------------------------------------------------------------------ search
def search_reports(query, mode, source, n_reports):
    """Search Milvus and return up to n_reports reports (best first), each with its best chunks."""
    from pymilvus import AnnSearchRequest, RRFRanker

    CANDIDATE_CHUNKS = max(MIN_CANDIDATE_CHUNKS, n_reports * CHUNKS_PER_REPORT_SHOWN)
    client = get_milvus()
    flt = f'source == "{source}"' if source != "All" else ""
    fields = ["report_uid", "source", "chunk_no", "event_date", "aircraft", "text"]

    qvec = None
    if mode != "BM25":
        model, _ = load_embedder()
        qvec = model.encode([query], normalize_embeddings=True)[0].tolist()

    if mode == "Vector":
        hits = client.search(MILVUS_COLLECTION, data=[qvec], anns_field="dense", limit=CANDIDATE_CHUNKS,
                             filter=flt, search_params={"metric_type": "COSINE"}, output_fields=fields)[0]
    elif mode == "BM25":
        hits = client.search(MILVUS_COLLECTION, data=[query], anns_field="sparse", limit=CANDIDATE_CHUNKS,
                             filter=flt, search_params={"metric_type": "BM25"}, output_fields=fields)[0]
    else:
        reqs = [
            AnnSearchRequest(data=[qvec], anns_field="dense", param={"metric_type": "COSINE"},
                             limit=CANDIDATE_CHUNKS, expr=flt),
            AnnSearchRequest(data=[query], anns_field="sparse", param={"metric_type": "BM25"},
                             limit=CANDIDATE_CHUNKS, expr=flt),
        ]
        hits = client.hybrid_search(MILVUS_COLLECTION, reqs=reqs, ranker=RRFRanker(RRF_K),
                                    limit=CANDIDATE_CHUNKS, output_fields=fields)[0]
    return group_hits(hits, n_reports)


def group_hits(hits, n_reports):
    """Chunks arrive best first. Keep the first n_reports distinct reports, max 2 chunks each."""
    reports = OrderedDict()
    for h in hits:
        e = h["entity"]
        uid = e["report_uid"]
        if uid not in reports:
            if len(reports) >= n_reports:
                continue
            reports[uid] = {"report_uid": uid, "source": e["source"], "event_date": e.get("event_date", ""),
                            "aircraft": e.get("aircraft", ""), "score": float(h["distance"]), "chunks": []}
        if len(reports[uid]["chunks"]) < MAX_CHUNKS_PER_REPORT:
            reports[uid]["chunks"].append((e.get("chunk_no", 0), e["text"]))
    out = list(reports.values())
    for r in out:
        r["chunks"].sort()
    return out


def report_context(r):
    """Summary header once, then the matched narrative part(s)."""
    header, parts = "", []
    for _, text in r["chunks"]:
        head, sep, narrative = text.partition("\nNarrative")
        header = header or head
        parts.append(("Narrative" + narrative) if sep else text)
    return (header + "\n" + "\n".join(parts))[:CONTEXT_CHARS_PER_REPORT]


def build_messages(query, reports, history):
    context = "\n\n".join(f"=== Report {i} ===\n{report_context(r)}" for i, r in enumerate(reports, 1))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    past = [m for m in history if m["role"] in ("user", "assistant")][-2 * HISTORY_TURNS:]
    messages += [{"role": m["role"], "content": m["content"]} for m in past]
    messages.append({"role": "user", "content": f"Reports:\n\n{context}\n\nQuestion: {query}"})
    return messages


# --------------------------------------------------------------- MongoDB
def _strip_empty(obj):
    if isinstance(obj, dict):
        cleaned = {k: _strip_empty(v) for k, v in obj.items() if k != "_id"}
        return {k: v for k, v in cleaned.items() if v not in (None, "", [], {})}
    if isinstance(obj, list):
        return [x for x in (_strip_empty(v) for v in obj) if x not in (None, "", [], {})]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def fetch_full_records(reports):
    """One MongoDB query per dataset (not one per report), so 50 reports stay fast."""
    db = get_mongo()
    if db is None:
        return
    from bson import json_util
    by_source = {}
    for r in reports:
        by_source.setdefault(r["source"], []).append(r)
    for source, items in by_source.items():
        uids = [r["report_uid"] for r in items]
        docs = {d["report_uid"]: d for d in db[COLLECTIONS[source]].find({"report_uid": {"$in": uids}})}
        for r in items:
            if r["report_uid"] in docs:
                r["record"] = _strip_empty(json.loads(json_util.dumps(docs[r["report_uid"]])))


# --------------------------------------------------------------------- LLM
def stream_answer(messages):
    """Generate the answer with Qwen3-1.7B on the laptop and stream it word by word."""
    from transformers import TextIteratorStreamer

    model, tokenizer = load_llm()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600)
    error = []

    def run():
        try:
            model.generate(**inputs, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS)
        except Exception as e:
            error.append(e)
            streamer.end()

    Thread(target=run, daemon=True).start()
    for piece in streamer:
        yield piece
    if error:
        raise error[0]


# ---------------------------------------------------------------------- UI
def _show_report(rank, r):
    details = " · ".join(x for x in [r["event_date"], r["aircraft"]] if x)
    st.markdown(f"**{rank}. [{r['source']}] {r['report_uid']}**  \n{details}  \nrelevance score: {r['score']:.4f}")
    narrative = report_context(r).split("Narrative", 1)[-1]
    st.caption(narrative[:400].lstrip(" :") + ("..." if len(narrative) > 400 else ""))
    if r.get("record"):
        st.json(r["record"], expanded=False)
    st.divider()


def show_sources(reports, n_used):
    """Reports are ranked by relevance score. The first n_used were given to Qwen."""
    used, others = reports[:n_used], reports[n_used:]
    with st.expander(f"Reports used for the answer ({len(used)})"):
        for i, r in enumerate(used, 1):
            _show_report(i, r)
    if others:
        with st.expander(f"Other matching reports ({len(others)}), ranked by relevance"):
            for i, r in enumerate(others, len(used) + 1):
                _show_report(i, r)


st.set_page_config(page_title="Aviation Safety Chatbot", page_icon="✈️", layout="wide")
st.title("✈️ Aviation Safety Report Assistant")
st.caption("Answers from 189,146 NASA ASRS, NTSB and FAA SDR reports stored in Milvus "
           "(hybrid search: dense vectors + BM25, merged with RRF).")

with st.sidebar:
    st.header("Search")
    mode_label = st.radio("Search mode", ["Hybrid (dense + BM25, RRF)", "Vector (cosine)", "BM25 (keywords)"])
    mode = {"Hybrid": "Hybrid", "Vector": "Vector", "BM25": "BM25"}[mode_label.split(" ")[0]]
    source = st.selectbox("Dataset", ["All", "ASRS", "NTSB", "SDR"])
    n_show = st.slider("Reports retrieved and shown", 5, 50, 50,
                       help="Top reports by relevance score, listed under each answer.")
    n_reports = st.slider("Reports used for the answer", 3, 10, 5,
                          help="The top reports given to Qwen. More = slower answers on the CPU.")
    n_reports = min(n_reports, n_show)
    retrieved_box = st.container()      # filled at the end of the script with the latest results

    st.header("Status")
    _, embed_backend = load_embedder()
    st.write(f"Embedding: {embed_backend}")
    st.write("Milvus: " + ("connected" if get_milvus() else "ZILLIZ_URI / ZILLIZ_TOKEN not set"))
    st.write("MongoDB: " + ("connected" if get_mongo() is not None else "not reachable (full records hidden)"))
    try:
        load_llm()
        st.write("LLM: Qwen3-1.7B int4 (Optimum Intel, local)")
    except Exception as e:
        st.error(f"Qwen could not be loaded: {type(e).__name__}: {str(e)[:200]}\n\n"
                 'Install Optimum Intel: python -m pip install "optimum[openvino]"')
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if get_milvus() is None:
    st.error("ZILLIZ_URI and ZILLIZ_TOKEN are not set. Set them with setx, then restart VS Code.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"], m.get("n_used", len(m["sources"])))

query = st.chat_input("Ask about aviation safety reports, e.g. 'What causes engine fires during takeoff?'")
if query:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner(f"Searching Milvus ({mode})..."):
            reports = search_reports(query, mode, source, n_show)
            fetch_full_records(reports)

        if not reports:
            answer = "No matching reports were found. Try other words or another dataset."
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(stream_answer(build_messages(query, reports[:n_reports], history)))
                if not answer:
                    answer = "The model returned an empty answer. Please ask again."
                    st.markdown(answer)
            except Exception as e:
                answer = f"Answer generation failed: {type(e).__name__}: {str(e)[:300]}"
                st.error(answer)
            show_sources(reports, n_reports)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": reports,
                                      "n_used": n_reports})

# ------------------------------------------- sidebar: reports retrieved for the latest question
latest = next((m for m in reversed(st.session_state.messages) if m.get("sources")), None)
if latest:
    import pandas as pd
    n_used = latest.get("n_used", len(latest["sources"]))
    table = pd.DataFrame([{
        "#": i,
        "Report ID": r["report_uid"],
        "Dataset": r["source"],
        "Score": round(r["score"], 4),
        "Used": "✓" if i <= n_used else "",
    } for i, r in enumerate(latest["sources"], 1)])
    with retrieved_box:
        st.header(f"Retrieved reports ({len(table)})")
        st.caption("Latest question, ranked by relevance score. ✓ = given to Qwen for the answer.")
        st.dataframe(table, hide_index=True, height=380)
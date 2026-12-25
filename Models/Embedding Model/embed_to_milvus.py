"""
embed_to_milvus.py

Reads every report from MongoDB AviationDB_clean (NTSB_clean, SDR_clean, ASRS_clean),
builds one searchable text per report (long narratives are split into chunks),
embeds it with mixedbread-ai/mxbai-embed-xsmall-v1 and uploads it to Zilliz Cloud
(Milvus) batch by batch, as the embeddings are generated.

Milvus collection "aviation_reports":
  dense   FLOAT_VECTOR(384)    AUTOINDEX + COSINE   -> vector search
  sparse  SPARSE_FLOAT_VECTOR  AUTOINDEX + BM25     -> keyword search (built by Zilliz from `text`)
  Hybrid search = dense + sparse merged with RRF (at query time, see --search).

Usage:
  python embed_to_milvus.py --inspect            show the text built for 1 random report per dataset (no upload)
  python embed_to_milvus.py --benchmark          measure embedding speed on 512 texts (no upload)
  python embed_to_milvus.py                      full run (NTSB -> SDR -> ASRS), resumable
  python embed_to_milvus.py --source NTSB        one dataset only
  python embed_to_milvus.py --recreate           drop the Milvus collection and start over
  python embed_to_milvus.py --backend torch      skip OpenVINO, use PyTorch
  python embed_to_milvus.py --search "engine fire on takeoff"   test vector / BM25 / hybrid search

Needs: pip install -U pymilvus pymongo sentence-transformers
       (optional, faster) pip install "sentence-transformers[openvino]"
Env vars: ZILLIZ_URI, ZILLIZ_TOKEN   (optional: MONGO_URI)
"""

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path

from bson import json_util
from pymongo import MongoClient

# ----------------------------------------------------------------- settings
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "AviationDB_clean"
COLLECTIONS = {"NTSB": "NTSB_clean", "SDR": "SDR_clean", "ASRS": "ASRS_clean"}
ORDER = ["NTSB", "SDR", "ASRS"]          # smallest first, so problems show up early
SOURCE_NAMES = {
    "NTSB": "NTSB accident/incident investigation (CAROL)",
    "SDR": "FAA Service Difficulty Report (SDR)",
    "ASRS": "NASA Aviation Safety Reporting System (ASRS) report",
}

MODEL_NAME = "mixedbread-ai/mxbai-embed-xsmall-v1"
OV_FILE = "openvino/openvino_model_qint8_quantized.xml"
DIM = 384
MAX_SEQ_LEN = 512
ENCODE_BATCH = 32

MILVUS_COLLECTION = "aviation_reports"
INSERT_BATCH = 512          # chunks embedded + uploaded per round
CHUNK_WORDS = 220           # narrative words per chunk (header + chunk stays under ~512 tokens)
CHUNK_OVERLAP = 40          # words shared between neighbouring chunks
FIELD_MAX_CHARS = 600       # cap for one summary line
TEXT_MAX_BYTES = 15000      # hard cap for the `text` field

CHECKPOINT = Path(__file__).with_name("embed_checkpoint.json")


# ------------------------------------------------- which fields go in the text
class F:
    """One summary line: label, key patterns tried in order, text when missing (None = skip line)."""

    def __init__(self, label, patterns, missing=None, mode="first", sep="; "):
        self.label, self.patterns, self.missing, self.mode, self.sep = label, patterns, missing, mode, sep


# Patterns are matched against field names with case, spaces, dots and underscores removed:
# exact match first, then "ends with", then "contains". Nested fields (e.g. NTSB Vehicles.Make)
# are flattened first. Run --inspect to check that every line finds its value.
FIELDS = {
    "NTSB": [
        F("Event date", ["eventdate", "date"], "not reported"),
        F("Location", ["city", "state", "country"], None, mode="all", sep=", "),
        F("Aircraft", ["vehiclesmake", "vehiclesmodel"], "not reported", mode="all", sep=" "),
        F("Event type", ["eventtype"]),
        F("Highest injury", ["highestinjurylevel", "highestinjury"], "not reported"),
        F("Fatalities", ["fatalinjurycount"]),
        F("Probable cause", ["probablecause"], "not determined"),
    ],
    "SDR": [
        F("Difficulty date", ["difficultydate", "date"], "not reported"),
        F("Aircraft", ["aircraftmake", "aircraftmodel"], "not reported", mode="all", sep=" "),
        F("Part", ["partname"]),
        F("Part condition", ["partcondition"]),
        F("Part location", ["partlocation"]),
        F("JASC/ATA code", ["jasccode", "atacode"]),
        F("Stage of operation", ["stageofoperation"]),
        F("Nature of condition", ["natureofcondition"]),
        F("Precautionary procedure", ["precautionaryprocedure"]),
    ],
    "ASRS": [
        F("Date", ["timedate", "date"], "not reported"),
        F("Location", ["localereference", "statereference"], None, mode="all", sep=", "),
        F("Aircraft", ["makemodelname", "makemodel"], "not reported"),
        F("Flight phase", ["flightphase"]),
        F("Anomaly", ["eventsanomaly", "anomaly"]),
        F("Primary problem", ["primaryproblem"]),
        F("Synopsis", ["synopsis"]),
    ],
}
NARRATIVE = {
    "NTSB": F("Narrative", ["analysisnarrative", "factualnarrative", "prelimnarrative", "narrative"], mode="all", sep=" "),
    "SDR": F("Narrative", ["discrepancy"], sep=" "),
    "ASRS": F("Narrative", ["narrative"], sep=" "),       # picks up Report 1 and Report 2 narratives
}
MISSING_STRINGS = {"", "nan", "nat", "none", "null", "n/a", "na"}


# ------------------------------------------------------------ text building
def norm(key):
    return re.sub(r"[^a-z0-9]", "", key.lower())


def clean_value(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return str(int(v)) if v.is_integer() else str(v)
    if isinstance(v, (datetime, date)):
        return v.strftime("%Y-%m-%d")
    s = re.sub(r"\s+", " ", str(v)).strip()
    return None if s.lower() in MISSING_STRINGS else s


def flatten(obj, prefix="", out=None):
    """{'Vehicles': [{'Make': 'CESSNA'}]} -> {'Vehicles.Make': ['CESSNA']} (missing values dropped)."""
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("_id", "source", "report_uid"):
                continue
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, list):
        for x in obj:
            flatten(x, prefix, out)
    else:
        v = clean_value(obj)
        if v is not None and prefix:
            values = out.setdefault(prefix, [])
            if v not in values:
                values.append(v)
    return out


def lookup(flat, normed, spec, used):
    keys = []
    for p in spec.patterns:
        p = norm(p)
        found = ([k for k in flat if normed[k] == p]
                 or [k for k in flat if normed[k].endswith(p)]
                 or [k for k in flat if p in normed[k]])
        found = [k for k in found if k not in keys and k not in used]
        if found:
            keys.extend(found)
            if spec.mode == "first":
                break
    values = []
    for k in keys:
        for v in flat[k]:
            if v not in values:
                values.append(v)
    used.update(keys)
    return values


def build_chunks(source, doc):
    """Return (rows_without_vectors, unresolved_labels) for one MongoDB document."""
    flat = flatten(doc)
    normed = {k: norm(k) for k in flat}
    used = set()
    uid = doc.get("report_uid") or f"{source}-{doc['_id']}"

    lines = [f"Source: {SOURCE_NAMES[source]}", f"Report ID: {uid}"]
    meta, unresolved = {}, []
    for spec in FIELDS[source]:
        values = lookup(flat, normed, spec, used)
        if values:
            value = spec.sep.join(values)[:FIELD_MAX_CHARS]
            meta[spec.label] = value
        elif spec.missing:
            value = spec.missing
            unresolved.append(spec.label)
        else:
            unresolved.append(spec.label)
            continue
        lines.append(f"{spec.label}: {value}")
    header = "\n".join(lines)

    narrative = NARRATIVE[source].sep.join(lookup(flat, normed, NARRATIVE[source], used))
    if not narrative:   # fallback: any other long free-text field
        narrative = " ".join(v for k, vals in flat.items() if k not in used for v in vals if len(v) > 80)
    words = narrative.split()

    if not words:
        pieces = ["Narrative: no narrative provided"]
        unresolved.append("Narrative")
    elif len(words) <= CHUNK_WORDS + CHUNK_OVERLAP:
        pieces = ["Narrative: " + " ".join(words)]
    else:
        step = CHUNK_WORDS - CHUNK_OVERLAP
        starts = list(range(0, len(words) - CHUNK_OVERLAP, step))
        pieces = [f"Narrative (part {i + 1} of {len(starts)}): " + " ".join(words[s:s + CHUNK_WORDS])
                  for i, s in enumerate(starts)]

    date_value = meta.get("Event date") or meta.get("Difficulty date") or meta.get("Date") or ""
    rows = []
    for i, piece in enumerate(pieces):
        text = (header + "\n" + piece).encode("utf-8")[:TEXT_MAX_BYTES].decode("utf-8", "ignore")
        rows.append({
            "id": f"{uid}#{i}",
            "report_uid": uid,
            "source": source,
            "chunk_no": i,
            "event_date": date_value[:32],
            "aircraft": meta.get("Aircraft", "")[:250],
            "text": text,
        })
    return rows, unresolved


# ----------------------------------------------------------------- embedding
def load_embedder(backend):
    from sentence_transformers import SentenceTransformer

    if backend in ("auto", "openvino"):
        try:
            model = SentenceTransformer(MODEL_NAME, device="cpu", backend="openvino",
                                        model_kwargs={"file_name": OV_FILE})
            model.max_seq_length = MAX_SEQ_LEN
            model.encode(["warm up"], normalize_embeddings=True)
            print("Embedding backend: OpenVINO int8 (CPU)")
            return model
        except Exception as e:
            if backend == "openvino":
                raise
            print(f"OpenVINO not available ({type(e).__name__}: {str(e)[:150]})")
            print("Falling back to PyTorch float32.")

    import torch
    model = SentenceTransformer(MODEL_NAME, device="cpu", model_kwargs={"dtype": torch.float32})
    model.max_seq_length = MAX_SEQ_LEN
    print("Embedding backend: PyTorch float32 (CPU)")
    return model


def embed(model, texts):
    vectors = model.encode(texts, batch_size=ENCODE_BATCH, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    if vectors.shape[1] != DIM:
        sys.exit(f"Model returned {vectors.shape[1]} dims, expected {DIM}.")
    return vectors.tolist()


# -------------------------------------------------------------------- milvus
def milvus_client():
    from pymilvus import MilvusClient
    uri, token = os.environ.get("ZILLIZ_URI"), os.environ.get("ZILLIZ_TOKEN")
    if not uri or not token:
        sys.exit("ZILLIZ_URI / ZILLIZ_TOKEN are not set. Set them with setx and restart VS Code.")
    return MilvusClient(uri=uri, token=token)


def create_collection(client):
    from pymilvus import DataType, Function, FunctionType, MilvusClient

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False,
                                        description="Aviation safety reports (ASRS, NTSB, SDR)")
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field("report_uid", DataType.VARCHAR, max_length=128)
    schema.add_field("source", DataType.VARCHAR, max_length=16)
    schema.add_field("chunk_no", DataType.INT64)
    schema.add_field("event_date", DataType.VARCHAR, max_length=64)
    schema.add_field("aircraft", DataType.VARCHAR, max_length=512)
    schema.add_field("text", DataType.VARCHAR, max_length=16384,
                     enable_analyzer=True, analyzer_params={"type": "english"})
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(field_name="sparse", index_type="AUTOINDEX", metric_type="BM25")

    client.create_collection(collection_name=MILVUS_COLLECTION, schema=schema, index_params=index_params)
    print(f"Created collection '{MILVUS_COLLECTION}' (dense: COSINE, sparse: BM25).")


_use_upsert = True


def upload(client, rows):
    """Upsert (safe to repeat after a crash); retries on network errors."""
    global _use_upsert
    for attempt in range(6):
        try:
            if _use_upsert:
                client.upsert(collection_name=MILVUS_COLLECTION, data=rows)
            else:
                client.insert(collection_name=MILVUS_COLLECTION, data=rows)
            return
        except Exception as e:
            msg = str(e).lower()
            if _use_upsert and "upsert" in msg and ("not support" in msg or "function" in msg):
                print("\nUpsert not supported for BM25 collections on this server; switching to insert.")
                _use_upsert = False
                continue
            if attempt == 5:
                raise
            wait = 2 ** attempt * 2
            print(f"\nUpload failed ({type(e).__name__}: {str(e)[:120]}). Retrying in {wait}s ...")
            time.sleep(wait)


def milvus_count(client, source=None):
    flt = f'source == "{source}"' if source else ""
    res = client.query(collection_name=MILVUS_COLLECTION, filter=flt,
                       output_fields=["count(*)"], consistency_level="Strong")
    return res[0]["count(*)"]


# ---------------------------------------------------------------- checkpoint
# AI WAS USED FROM HERE. SORRY SIR..IT WAS TOO HARD TO DO THIS PART ON OUR OWN. WE APOLOGISE.
def load_checkpoint():
    if CHECKPOINT.exists():
        return json.loads(CHECKPOINT.read_text())
    return {"collection": MILVUS_COLLECTION, "sources": {}}


def save_checkpoint(cp):
    tmp = CHECKPOINT.with_suffix(".tmp")
    tmp.write_text(json.dumps(cp, indent=2))
    tmp.replace(CHECKPOINT)


# ------------------------------------------------------------------- modes
def run_inspect(db, sources):
    for source in sources:
        docs = list(db[COLLECTIONS[source]].aggregate([{"$sample": {"size": 1}}]))
        if not docs:
            print(f"\n{source}: collection is empty")
            continue
        rows, unresolved = build_chunks(source, docs[0])
        print("\n" + "=" * 80)
        print(f"{source}: {rows[0]['report_uid']}  ->  {len(rows)} chunk(s)")
        print(f"Fields in record: {sorted(flatten(docs[0]).keys())}")
        print(f"Lines with no value in this record: {unresolved or 'none'}")
        print("-" * 80)
        print(rows[0]["text"][:2500])


def run_benchmark(db, sources, backend):
    texts = []
    for source in sources:
        for doc in db[COLLECTIONS[source]].find().limit(200):
            texts.extend(r["text"] for r in build_chunks(source, doc)[0])
    texts = texts[:512]
    model = load_embedder(backend)
    start = time.perf_counter()
    embed(model, texts)
    secs = time.perf_counter() - start
    rate = len(texts) / secs
    print(f"Embedded {len(texts)} texts in {secs:.1f}s  ->  {rate:.1f} texts/second")
    print(f"Rough full-run estimate (~250,000 chunks): {250_000 / rate / 60:.0f} minutes")


def run_search(query, backend, source=None):
    from pymilvus import AnnSearchRequest, RRFRanker

    client = milvus_client()
    model = load_embedder(backend)
    qvec = embed(model, [query])[0]
    flt = f'source == "{source}"' if source else ""
    fields = ["report_uid", "source", "text"]

    def show(title, hits):
        print(f"\n--- {title} ---")
        for i, h in enumerate(hits, 1):
            e = h["entity"]
            snippet = e["text"].split("Narrative", 1)[-1][:160].replace("\n", " ")
            print(f"{i}. [{e['source']}] {e['report_uid']}  score={h['distance']:.4f}  {snippet}")

    dense = client.search(MILVUS_COLLECTION, data=[qvec], anns_field="dense", limit=5, filter=flt,
                          search_params={"metric_type": "COSINE"}, output_fields=fields)
    show("Vector search (cosine)", dense[0])

    sparse = client.search(MILVUS_COLLECTION, data=[query], anns_field="sparse", limit=5, filter=flt,
                           search_params={"metric_type": "BM25"}, output_fields=fields)
    show("BM25 keyword search", sparse[0])

    reqs = [AnnSearchRequest(data=[qvec], anns_field="dense", param={"metric_type": "COSINE"}, limit=20, expr=flt),
            AnnSearchRequest(data=[query], anns_field="sparse", param={"metric_type": "BM25"}, limit=20, expr=flt)]
    hybrid = client.hybrid_search(MILVUS_COLLECTION, reqs=reqs, ranker=RRFRanker(60), limit=5, output_fields=fields)
    show("Hybrid search (dense + BM25, merged with RRF)", hybrid[0])


def run_load(db, sources, backend, recreate):
    from tqdm import tqdm

    client = milvus_client()
    if recreate and client.has_collection(MILVUS_COLLECTION):
        client.drop_collection(MILVUS_COLLECTION)
        print(f"Dropped collection '{MILVUS_COLLECTION}'.")
    if recreate and CHECKPOINT.exists():
        CHECKPOINT.unlink()

    if not client.has_collection(MILVUS_COLLECTION):
        if CHECKPOINT.exists():
            CHECKPOINT.unlink()          # stale checkpoint for a collection that no longer exists
        create_collection(client)

    cp = load_checkpoint()
    model = load_embedder(backend)

    for source in sources:
        state = cp["sources"].setdefault(source, {"last_id": None, "reports": 0, "chunks": 0, "done": False})
        if state["done"]:
            print(f"\n{source}: already finished ({state['reports']:,} reports, {state['chunks']:,} chunks). Skipping.")
            continue

        col = db[COLLECTIONS[source]]
        query = {}
        if state["last_id"] is not None:
            query = {"_id": {"$gt": json_util.loads(state["last_id"])}}
            print(f"\n{source}: resuming after {state['reports']:,} reports.")
        total = col.count_documents(query)
        print(f"\n{source}: {total:,} reports to embed")

        buffer, last_id = [], None
        bar = tqdm(total=total, unit="report", desc=source)

        def flush():
            vectors = embed(model, [r["text"] for r in buffer])
            for r, v in zip(buffer, vectors):
                r["dense"] = v
            upload(client, buffer)
            state["chunks"] += len(buffer)
            state["last_id"] = json_util.dumps(last_id)
            save_checkpoint(cp)
            buffer.clear()

        cursor = col.find(query, no_cursor_timeout=True).sort("_id", 1).batch_size(500)
        try:
            for doc in cursor:
                rows, _ = build_chunks(source, doc)
                buffer.extend(rows)
                last_id = doc["_id"]
                state["reports"] += 1
                bar.update(1)
                if len(buffer) >= INSERT_BATCH:
                    flush()
            if buffer:
                flush()
        finally:
            cursor.close()
            bar.close()

        state["done"] = True
        save_checkpoint(cp)

    # ------------------------------------------------------------ verification
    print("\n" + "=" * 70)
    print("Verification (MongoDB reports vs Milvus chunks)")
    for source in sources:
        state = cp["sources"].get(source, {})
        mongo_n = db[COLLECTIONS[source]].count_documents({})
        milvus_n = milvus_count(client, source)
        ok = state.get("reports") == mongo_n and milvus_n == state.get("chunks")
        print(f"{source:5}: MongoDB {mongo_n:>7,} reports | embedded {state.get('reports', 0):>7,} reports | "
              f"Milvus {milvus_n:>7,} chunks (expected {state.get('chunks', 0):,})  {'OK' if ok else 'CHECK'}")
    print(f"Total chunks in Milvus: {milvus_count(client):,}")
    print("Note: Zilliz may need a few seconds to count everything; re-run with --verify if a number is low.")


def run_verify(db, sources):
    client = milvus_client()
    cp = load_checkpoint()
    for source in sources:
        state = cp["sources"].get(source, {})
        print(f"{source:5}: MongoDB {db[COLLECTIONS[source]].count_documents({}):>7,} reports | "
              f"embedded {state.get('reports', 0):>7,} | Milvus {milvus_count(client, source):>7,} chunks "
              f"(expected {state.get('chunks', 0):,})")


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Embed AviationDB_clean into Zilliz Cloud (Milvus).")
    ap.add_argument("--source", choices=ORDER, help="process one dataset only")
    ap.add_argument("--backend", choices=["auto", "openvino", "torch"], default="auto")
    ap.add_argument("--recreate", action="store_true", help="drop the Milvus collection and start over")
    ap.add_argument("--inspect", action="store_true", help="print the text built for 1 random report per dataset")
    ap.add_argument("--benchmark", action="store_true", help="time the embedding of 512 texts")
    ap.add_argument("--verify", action="store_true", help="compare MongoDB and Milvus counts")
    ap.add_argument("--search", metavar="QUERY", help="test vector, BM25 and hybrid search")
    args = ap.parse_args()

    sources = [args.source] if args.source else ORDER

    if args.search:
        run_search(args.search, args.backend, args.source)
        return

    mongo = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    mongo.admin.command("ping")
    db = mongo[DB_NAME]

    if args.recreate and not args.inspect and not args.benchmark:
        if input(f"Drop Milvus collection '{MILVUS_COLLECTION}' and start over? Type yes: ").strip().lower() != "yes":
            sys.exit("Cancelled.")

    if args.inspect:
        run_inspect(db, sources)
    elif args.benchmark:
        run_benchmark(db, sources, args.backend)
    elif args.verify:
        run_verify(db, sources)
    else:
        run_load(db, sources, args.backend, args.recreate)


if __name__ == "__main__":
    main()
"""
storedSource benchmark — mirrors run_amazon_ecommerce_voyage_15m.py exactly.

Runs two variants back-to-back against the same cluster and query set:
  baseline     — standard ANN + $project to exclude embedding field
  storedSource — returnStoredSource: True, no $project stage

Same test matrix as the original 15m script:
  no_filter / filtered / concurrency_10 / concurrency_100

Same model: voyage-3.5 (matches what save_voyage_embeddings.py used to embed the data)
Same queries: the 50 crafts/art searches from the original script
Adds P50 alongside the existing P99 / Mean Latency / QPS metrics.

== Setup (run once before this script) ==

1. Create the storedSource index via mongosh:

    use vector-test
    db.large_amazon_dataset.createSearchIndex(
      "stored_source_vector_index",
      "vectorSearch",
      {
        fields: [{
          numDimensions: 2048,
          path: "embedding",
          quantization: "scalar",   // match whatever quant your cluster has
          similarity: "dotProduct",
          type: "vector"
        }],
        storedSource: { include: ["title", "description", "category", "price"] }
      }
    )

   Wait until: db.large_amazon_dataset.getSearchIndexes("stored_source_vector_index")[0].status == "READY"

2. Set env vars:
    export MONGO_URI="mongodb+srv://..."
    export VOYAGE_API_KEY="pa-..."

3. Run:
    source .venv/bin/activate   # or however your env is set up
    python run_amazon_ecommerce_voyage_15m_storedSource.py
"""

import json
import os
import time
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from pathlib import Path
from typing import List, Set, Tuple, Union

import numpy as np
import pandas as pd
import pymongo
from voyageai import Client

# ── credentials ───────────────────────────────────────────────────────────────
VOYAGE_API_KEY = os.environ.get("VOYAGE_API_KEY", "")
MONGO_URI = os.environ.get("MONGO_URI", "")

if not VOYAGE_API_KEY:
    raise ValueError("Set VOYAGE_API_KEY env var")
if not MONGO_URI:
    raise ValueError("Set MONGO_URI env var")

vo = Client(api_key=VOYAGE_API_KEY)
client = pymongo.MongoClient(MONGO_URI, readPreference="nearest")
db = client["vector-test"]
coll = db["large_amazon_dataset"]

# ── identical to the original 15m script ──────────────────────────────────────
searches = [
   "handmade ceramic mugs for sale",
   "best acrylic paint brushes set",
   "polymer clay starter kit",
   "scrapbooking paper 12x12",
   "watercolor palette professional",
   "knitting needles bamboo set",
   "crafting scissors bulk pack",
   "crochet hooks ergonomic grip",
   "glue gun sticks mini size",
   "jewelry making supplies kit",
   "leather crafting tools beginner",
   "origami paper patterns pack",
   "calligraphy pens set black",
   "canvas panels bulk 8x10",
   "washi tape decorative pack",
   "yarn wool merino organic",
   "beading supplies wholesale",
   "resin molds jewelry silicone",
   "embroidery kit beginners",
   "chalk paint furniture diy",
   "ribbon spools assorted colors",
   "stamp pad ink waterproof",
   "mod podge gloss finish",
   "feltmaking wool roving",
   "sticker paper printable sheets",
   "drawing pencils professional set",
   "macrame cord natural cotton",
   "glass beads assorted colors",
   "sewing machine needles universal",
   "paper quilling strips multicolor",
   "paint markers permanent craft",
   "wire wrapping tools jewelry",
   "gouache paint set artist",
   "wood burning kit beginner",
   "adhesive vinyl sheets craft",
   "art easel tabletop wooden",
   "brush pen markers calligraphy",
   "craft storage organizer boxes",
   "decoupage paper vintage",
   "embossing powder heat tool",
   "fabric paint textile permanent",
   "gemstone beads natural",
   "hot glue gun cordless",
   "ink pad stamping black",
   "jute twine thick natural",
   "kraft paper rolls brown",
   "latch hook kit beginner",
   "metal stamping tools set",
   "needle felting starter kit",
   "oil pastels professional grade",
]

k_values = [5, 10, 100]
mult = [2, 5, 10, 20, 40, 100, 200, 400, 1000, 2000]
tests = ["no_filter", "filtered", "concurrency_10", "concurrency_100"]
QUERY_TEST_SIZE = 50

# The existing index on the cluster (scalar or binary — whatever is already there)
BASELINE_INDEX = "large_vector_index"
# New index to create with storedSource (see setup instructions above)
STORED_SOURCE_INDEX = "stored_source_vector_index"

# Reuse the same exact results file as the original script so ENN only runs once
EXACT_RESULTS_FILE = "exact_results_data_voyage_2048_17m.json"

# ── helpers ───────────────────────────────────────────────────────────────────

def compute_overlap(exact: List, approx: Set) -> float:
    return len(set(exact).intersection(approx)) / len(set(exact))


def write_json(data, filename=EXACT_RESULTS_FILE):
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)


def read_json(filename=EXACT_RESULTS_FILE):
    with open(filename) as f:
        return json.load(f)


def _build_ann_pipeline(index, path, embedding, k, candidates, filter_clause, return_stored):
    vs_stage = {
        "$vectorSearch": {
            "index": index,
            "path": path,
            "queryVector": embedding if isinstance(embedding, list) else embedding.tolist(),
            "limit": k,
            "numCandidates": candidates,
        }
    }
    if filter_clause:
        vs_stage["$vectorSearch"]["filter"] = filter_clause
    if return_stored:
        vs_stage["$vectorSearch"]["returnStoredSource"] = True
        return [vs_stage]           # no $project needed
    else:
        return [vs_stage, {"$project": {path: 0}}]


def run_query(embedding, index, path, k, candidates, filter_clause,
              exact_title_list=[], return_stored=False) -> Union[List, Tuple[float, float]]:
    if not isinstance(embedding, list):
        embedding = embedding.tolist()

    # ENN exact baseline (recall ground truth — always uses standard path)
    if exact_title_list == []:
        vs = {"$vectorSearch": {"index": index, "path": path,
                                "queryVector": embedding, "limit": k, "exact": True}}
        if filter_clause:
            vs["$vectorSearch"]["filter"] = filter_clause
        return [doc["title"] for doc in coll.aggregate([vs, {"$project": {path: 0}}])]

    pipeline = _build_ann_pipeline(index, path, embedding, k, candidates, filter_clause, return_stored)
    start = time.time()
    results = set(doc["title"] for doc in coll.aggregate(pipeline))
    elapsed = time.time() - start
    return compute_overlap(exact_title_list[:k], results), elapsed


# ── embed queries (cached to CSV, same pattern as original) ───────────────────
QUERY_CSV = "2048_query_embeddings_storedSource.csv"

print("Loading query embeddings...")
if Path(QUERY_CSV).exists():
    with open(QUERY_CSV, newline="") as f:
        embeddings_dict = {2048: [[float(x) for x in row] for row in csv.reader(f)]}
    print(f"  Loaded from {QUERY_CSV}")
else:
    raw = vo.embed(searches, model="voyage-3.5", input_type="document", output_dimension=2048)
    embeddings_dict = {2048: raw.embeddings}
    with open(QUERY_CSV, "w", newline="") as f:
        csv.writer(f).writerows(raw.embeddings)
    print(f"  Generated and saved to {QUERY_CSV}")

# ── produce ENN exact results (shared by both variants) ───────────────────────
print("\nChecking ENN exact results...")
try:
    exact_title_list = read_json()
    print(f"  Loaded {len(exact_title_list)} existing exact results")
except FileNotFoundError:
    exact_title_list = {}

for i, embedding in enumerate(embeddings_dict[2048]):
    for test in ["no_filter", "filtered"]:
        filter_clause = (
            {"$and": [{"price": {"$lte": 1000}}, {"category": {"$eq": "Pet_Supplies"}}]}
            if "filtered" in test else None
        )
        key = f"{'Unfiltered' if not filter_clause else test}.{i}"
        if key not in exact_title_list:
            print(f"  ENN {key}")
            exact_title_list[key] = run_query(
                embedding=embedding, index=BASELINE_INDEX, path="embedding",
                k=k_values[-1], candidates=None, filter_clause=filter_clause
            )
            write_json(exact_title_list)

print("Exact results ready.\n")

# ── run both variants ─────────────────────────────────────────────────────────
Path("results/storedSource").mkdir(parents=True, exist_ok=True)

variants = {
    "baseline":     (BASELINE_INDEX,      False),
    "storedSource": (STORED_SOURCE_INDEX, True),
}

plot_results = {}

for variant_name, (index_name, return_stored) in variants.items():
    print(f"\n{'='*60}")
    print(f"Variant: {variant_name}  (index: {index_name}, returnStoredSource={return_stored})")
    print("="*60)

    for test in tests:
        concurrency = int(test.split("_")[1]) if "concurrency" in test else 1
        filter_clause = (
            {"$and": [{"price": {"$lte": 1000}}, {"category": {"$eq": "Pet_Supplies"}}]}
            if "filtered" in test else None
        )
        filter_type = "compound" if filter_clause else "Unfiltered"
        original_concurrency = None

        for k in k_values:
            for multiplier in mult:
                candidates = k * multiplier
                if candidates > 10000:
                    continue

                if original_concurrency is not None:
                    concurrency = original_concurrency
                elif concurrency > candidates:
                    original_concurrency = copy(concurrency)
                    concurrency = candidates

                print(f"  {test} | k={k} | numCandidates={candidates} | concurrency={concurrency}")

                times, recalls, futures = [], [], []
                executor = ThreadPoolExecutor(max_workers=concurrency)

                for i, embedding in enumerate(embeddings_dict[2048][:QUERY_TEST_SIZE]):
                    exact_key = f"{'Unfiltered' if not filter_clause else test}.{i}"
                    exact_titles = exact_title_list[exact_key][:QUERY_TEST_SIZE]

                    if concurrency == 1:
                        overlap, t = run_query(
                            embedding=embedding, index=index_name, path="embedding",
                            k=k, candidates=candidates, filter_clause=filter_clause,
                            exact_title_list=exact_titles, return_stored=return_stored,
                        )
                        recalls.append(overlap)
                        times.append(t)
                    else:
                        futures.append(executor.submit(
                            run_query, embedding, index_name, "embedding",
                            k, candidates, filter_clause, exact_titles, return_stored,
                        ))

                start_time = time.time()
                if concurrency != 1:
                    for f in as_completed(futures):
                        overlap, t = f.result()
                        recalls.append(overlap)
                        times.append(t)
                    qps = QUERY_TEST_SIZE / (time.time() - start_time)
                else:
                    qps = QUERY_TEST_SIZE / np.sum(times)

                key = f"{variant_name}.15.3M.2048.k{k}.candidates{candidates}.{test}.concurrency{concurrency}"
                plot_results[key] = {
                    "Variant": variant_name,
                    "Dimensions": 2048,
                    "Limit": k,
                    "numCandidates": candidates,
                    "Concurrent Requests": concurrency,
                    "Num Test Queries": QUERY_TEST_SIZE,
                    "Filter Type": filter_type,
                    "Recall": round(np.mean(recalls) * 100, 2),
                    "Mean Latency (ms)": round(np.mean(times) * 1000, 2),
                    "P50 Latency (ms)": round(np.percentile(times, 50) * 1000, 2),
                    "P99 Latency (ms)": round(np.percentile(times, 99) * 1000, 2),
                    "QPS": round(qps, 2),
                }

# ── write results ─────────────────────────────────────────────────────────────
rows = [(k, *v.values()) for k, v in plot_results.items()]
df = pd.DataFrame(rows, columns=[
    "Test Case", "Variant", "Dimensions", "Limit", "numCandidates",
    "Concurrent Requests", "Num Test Queries", "Filter Type",
    "Recall", "Mean Latency (ms)", "P50 Latency (ms)", "P99 Latency (ms)", "QPS",
])

out = "results/storedSource/15.3M_storedSource_vs_baseline.csv"
df.to_csv(out, index=False)
print(f"\nResults written to {out}")

# ── summary table ─────────────────────────────────────────────────────────────
print("\n── Recall & Latency Summary (serial, no_filter, k=10) ──")
subset = df[
    (df["Concurrent Requests"] == 1) &
    (df["Filter Type"] == "Unfiltered") &
    (df["Limit"] == 10)
][["Variant", "numCandidates", "Recall", "Mean Latency (ms)", "P50 Latency (ms)", "P99 Latency (ms)", "QPS"]]
print(subset.to_string(index=False))

print("\n── QPS Summary (filtered out, concurrency=100, k=10) ──")
subset2 = df[
    (df["Concurrent Requests"] == 100) &
    (df["Filter Type"] == "Unfiltered") &
    (df["Limit"] == 10)
][["Variant", "numCandidates", "QPS", "P50 Latency (ms)", "P99 Latency (ms)"]]
print(subset2.to_string(index=False))

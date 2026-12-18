"""Score keyword, semantic, hybrid, and reranked hybrid search on Amazon's
Shopping Queries Dataset with Pinecone.

Companion to https://www.pinecone.io/learn/product-search/. See README.md for
the data files and setup.
"""

import math
import os
import random
import time
import uuid

import pandas as pd
from pinecone import Pinecone, SchemaBuilder

# Shopping Queries Dataset files, downloaded from github.com/amazon-science/esci-data
EXAMPLES = "shopping_queries_dataset_examples.parquet"
PRODUCTS = "shopping_queries_dataset_products.parquet"
INDEX_NAME = "esci-product-search"
NAMESPACE = "catalog"
# Cleanup deletes the index only if it carries this tag. An index that another
# run created under the same name is left alone.
RUN_ID = uuid.uuid4().hex[:12]
# Exact, substitute, complement, irrelevant
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}

# 200 English test queries from the reduced version, plus every product judged for them
examples = pd.read_parquet(EXAMPLES)
examples = examples[
    (examples.product_locale == "us")
    & (examples.small_version == 1)
    & (examples.split == "test")
]
query_ids = sorted(examples.query_id.unique())
random.Random(7).shuffle(query_ids)
examples = examples[examples.query_id.isin(set(query_ids[:200]))]

products = pd.read_parquet(
    PRODUCTS,
    columns=[
        "product_id",
        "product_locale",
        "product_title",
        "product_description",
        "product_bullet_point",
    ],
)
products = products[
    (products.product_locale == "us")
    & products.product_id.isin(set(examples.product_id))
]
products = products.drop_duplicates("product_id").fillna("")


def doc(row):
    title = row.product_title[:300]
    text = f"{title}. {row.product_bullet_point} {row.product_description}"
    text = text.replace("\n", " ")[:1200]
    return {"_id": row.product_id, "title": title, "text": text}


docs = [doc(row) for row in products.itertuples()]
text_by_id = {d["_id"]: d["text"] for d in docs}
grades, query_text = {}, {}
for row in examples.itertuples():
    grades.setdefault(row.query_id, {})[row.product_id] = GAINS[row.esci_label]
    query_text[row.query_id] = row.query
print(len(grades), "queries,", len(docs), "products")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
schema = (
    SchemaBuilder()
    .add_string_field(name="title", full_text_search={"language": "en"})
    .add_string_field(
        name="text",
        full_text_search={"language": "en"},
        embed={"model": "llama-text-embed-v2"},
    )
    .build()
)
if pc.indexes.exists(INDEX_NAME):
    raise SystemExit(
        f"An index named {INDEX_NAME!r} already exists. Change INDEX_NAME and run again."
    )
try:
    pc.indexes.create(
        name=INDEX_NAME,
        schema=schema,
        deployment={
            "deployment_type": "managed",
            "cloud": "aws",
            "region": "us-east-1",
        },
        tags={"benchmark-run": RUN_ID},
        timeout=300,
    )
    index = pc.index(name=INDEX_NAME)
    for start in range(0, len(docs), 96):
        index.documents.upsert(namespace=NAMESPACE, documents=docs[start : start + 96])

    deadline = time.time() + 600
    while time.time() < deadline:
        probe = index.documents.search(
            namespace=NAMESPACE,
            top_k=10000,
            score_by=[{"type": "embed", "fields": ["text"], "query": "product"}],
        )
        if len(probe.matches) >= len(docs):
            break
        time.sleep(15)
    else:
        raise TimeoutError(
            f"Only {len(probe.matches)} of {len(docs)} products searchable after 600 s"
        )

    def keyword(query, k=50):
        hits = index.documents.search(
            namespace=NAMESPACE,
            top_k=k,
            score_by=[{"type": "text", "fields": ["title", "text"], "query": query}],
        )
        return [m._id for m in hits.matches]

    def semantic(query, k=50):
        hits = index.documents.search(
            namespace=NAMESPACE,
            top_k=k,
            score_by=[{"type": "embed", "fields": ["text"], "query": query}],
        )
        return [m._id for m in hits.matches]

    def rrf(lists, k=60):
        scores = {}
        for ranking in lists:
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        return sorted(scores, key=scores.get, reverse=True)

    def rerank(query, ids, top_n=10):
        result = pc.inference.rerank(
            model="bge-reranker-v2-m3",
            query=query,
            documents=[{"id": i, "text": text_by_id[i]} for i in ids],
            rank_fields=["text"],
            top_n=min(top_n, len(ids)),
            return_documents=False,
            parameters={"truncate": "END"},
        )
        return [ids[row.index] for row in result.data]

    def ndcg_at_10(ranked, judged):
        dcg = sum(
            judged.get(d, 0.0) / math.log2(r + 1)
            for r, d in enumerate(ranked[:10], start=1)
        )
        ideal = sorted(judged.values(), reverse=True)[:10]
        idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal, start=1))
        return dcg / idcg if idcg else 0.0

    scores = {"keyword": [], "semantic": [], "hybrid": [], "hybrid + rerank": []}
    for query_id, judged in grades.items():
        query = query_text[query_id]
        kw, sem = keyword(query), semantic(query)
        hybrid = rrf([kw, sem])
        runs = {
            "keyword": kw,
            "semantic": sem,
            "hybrid": hybrid,
            "hybrid + rerank": rerank(query, hybrid[:50]),
        }
        for name, ranked in runs.items():
            scores[name].append(ndcg_at_10(ranked, judged))

    for name, values in scores.items():
        print(f"{name:16s} mean NDCG@10 = {sum(values) / len(values):.3f}")
finally:
    if pc.indexes.exists(INDEX_NAME):
        tags = pc.indexes.describe(name=INDEX_NAME).tags or {}
        if tags.get("benchmark-run") == RUN_ID:
            pc.indexes.delete(name=INDEX_NAME)

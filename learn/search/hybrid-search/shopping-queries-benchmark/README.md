# Hybrid product search on the Shopping Queries Dataset

This script measures how much each step of hybrid product search helps on real shopping queries. It runs four approaches against the same Pinecone index and scores each one with NDCG@10:

- Keyword search (BM25 on the title and product text)
- Semantic search (`llama-text-embed-v2` embeddings of the product text)
- Hybrid search, merging the two lists with reciprocal rank fusion
- Hybrid search reranked with `bge-reranker-v2-m3`

It's the companion to the Learn article [How to build hybrid product search for e-commerce](https://www.pinecone.io/learn/product-search/), which builds the same search step by step on a small catalog.

## Data

The script uses Amazon's [Shopping Queries Dataset](https://github.com/amazon-science/esci-data), released under Apache 2.0. Download these two files from that repository into this folder:

- `shopping_queries_dataset_examples.parquet`
- `shopping_queries_dataset_products.parquet` (about 1.1 GB)

The script takes 200 English queries from the test set of the dataset's reduced version and indexes the 4,043 products judged for them. NDCG@10 uses the dataset's own grades: 1.0 for an exact match, 0.1 for a substitute, 0.01 for a complement, and 0 for an irrelevant product.

## Run it

```bash
pip install "pinecone>=11.0.0" pandas pyarrow
export PINECONE_API_KEY="your key from the Pinecone console"
python benchmark.py
```

The script creates an index named `esci-product-search` and deletes it at the end, even if a step fails. It stops if an index with that name already exists. The rerank step makes 200 requests. The Starter plan allows [500 per month](https://docs.pinecone.io/reference/api/database-limits/rate-limits) for `bge-reranker-v2-m3` across your organization.

## Results from our run

```text
200 queries, 4043 products
keyword          mean NDCG@10 = 0.610
semantic         mean NDCG@10 = 0.687
hybrid           mean NDCG@10 = 0.678
hybrid + rerank  mean NDCG@10 = 0.710
```

These numbers describe one run on this sample with this index design. Every indexed product was judged for at least one query, which makes the search easier than on a full catalog. Your numbers will move with a different embedding model, other fields, or a tuned keyword query.

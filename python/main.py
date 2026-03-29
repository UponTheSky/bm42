"""
References:

- ElasticSearch: https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables
- Lucene's Source Code (Java): https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java

# TODO: Add
- Python library rank_bm25: https://github.com/dorianbrown/rank_bm25/blob/master/rank_bm25.py
- Python library bm25s: https://github.com/xhluca/bm25s/blob/main/bm25s/scoring.py
- Rust's bm25 implementation: https://github.com/Michael-JB/bm25/blob/main/src/scorer.rs
"""

import math

import re

doc_storage = {
    # example
    # "docs:": {
    # "doc0": {
    #   "field_len": 0,
    #   "frequencies": {
    #     "q0": 0,
    #      "q1": 1,
    #   }
    # },

    # # computable from 'docs' field (for caching)
    # "query_frequency": {
    #     "q0": 0,
    # }

    "docs": {},
    "query_doc_count": {}
}

SANITIZE_SYMBOLS = r".,"

def normalize_text(text: str) -> list[str]:
    sanitized = re.sub(SANITIZE_SYMBOLS, " ", text)
    separated = sanitized.split(" ")

    return [word.lower() for word in separated]

 
def index_document(name: str, text: str) -> None:
    normalized = normalize_text(text)

    doc = {
        "name": name,
        "field_len": len(normalized),
        "query_frequency": {}
    }

    word_visited = set()

    for word in normalized: 
        if not word in doc["query_frequency"]:
            doc["query_frequency"][word] = 0

        doc["query_frequency"][word] += 1

        if not word in doc_storage["query_doc_count"]:
            doc_storage["query_doc_count"][word] = 0

        if not word in word_visited:
            word_visited.add(word)
            doc_storage["query_doc_count"][word] += 1

    doc_storage["docs"][name] = doc


def idf(total_doc_count: int, docs_having_query_count: int) -> float:
    return math.log(
        1 + (
            (total_doc_count - docs_having_query_count + 0.5) / (docs_having_query_count + 0.5)
        )
    )

def bm25_score(query: str, doc_name: str, b: float = 0.75, k1: float = 1.2) -> float:
    normalized_query = normalize_text(query)

    total_field_len = 0

    for doc in doc_storage["docs"].values():
        total_field_len += doc["field_len"]

    average_field_len = total_field_len / len(doc_storage["docs"])

    score = 0
    doc_count = len(doc_storage["docs"])

    for word in normalized_query:
        query_doc_count = doc_storage["query_doc_count"][word]
        idf = math.log(1 + (doc_count - query_doc_count + 0.5) / (query_doc_count + 0.5))

        doc_query_freq = doc_storage["docs"][doc_name]["query_frequency"][word]
        field_len = doc_storage["docs"][doc_name]["field_len"]

        # note that in Lucene's implementation the expression (k1 + 1) in the nominator is replaced with the given parameter "boost"
        score += idf * ((doc_query_freq * (k1 + 1)) / (doc_query_freq + k1 * (1 - b + b * (field_len / average_field_len))))

    return score


def main():
    docs = [
        {
            "name": 1,
            "text": "Shane",
        },
        {
            "name": 2,
            "text": "Shane C",
        },
        {
            "name": 3,
            "text": "Shane P Connelly",
        },
        {
            "name": 4,
            "text": "Shane Connelly",
        },
        {
            "name": 5,
            "text": "Shane Shane Connelly Connelly",
        },
        {
            "name": 6,
            "text": "Shane Shane Shane Connelly Connelly Connelly",
        },
    ]

    for doc in docs:
        name, text = doc["name"], doc["text"]
        index_document(name, text)

    for doc in docs:
        score = bm25_score("shane", doc["name"], 1, 5)
        print(f"doc name: {doc['name']}, score: {score}")


if __name__ == "__main__":
    main()

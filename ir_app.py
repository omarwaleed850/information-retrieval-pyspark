#!/usr/bin/env python3
"""
PySpark-Based Information Retrieval Application
================================================
Information Storage & Retrieval course project - Technology domain.

Builds a Positional Index from a folder of .txt documents using Apache Spark,
computes TF / DF / IDF / TF-IDF / normalized TF-IDF, and answers term, phrase
and Boolean (AND, AND NOT) queries with cosine-similarity ranking.

Calculation conventions (base-10 logarithms, N = number of documents):
    Raw TF          = number of occurrences of the term in the document
    DF              = number of documents containing the term
    IDF             = log10(N / DF)
    Weighted TF     = 1 + log10(Raw TF)  when Raw TF > 0, otherwise 0
    TF-IDF          = Weighted TF * IDF
    Vector length   = sqrt(sum of squared TF-IDF weights in the document)
    Normalized      = TF-IDF / document vector length
    Similarity      = dot(normalized query vector, normalized document vector)

Usage:
    python ir_app.py [dataset_folder]          full build + assigned queries
    python ir_app.py dataset --query "machine learning AND data science"
    python ir_app.py dataset --no-interactive  skip the interactive query loop
"""

import math
import os
import re
import sys

from pyspark.sql import SparkSession

# --------------------------------------------------------------------------
# Spark setup and index construction
# --------------------------------------------------------------------------

def get_spark():
    # Keep the driver and Python workers on this interpreter, including when
    # running from a Windows virtual environment.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("IR-Positional-Index")
        .config("spark.ui.showConsoleProgress", "false")
        # Bind the driver to loopback so Spark works on machines whose
        # hostname it rejects (e.g. Windows PC names with an underscore),
        # without needing SPARK_LOCAL_HOSTNAME / SPARK_LOCAL_IP env vars.
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def tokenize(text):
    """Lowercase alphanumeric tokens, in order of appearance."""
    return re.findall(r"[a-z0-9]+", text.lower())


def doc_key(path):
    """Document id from the file name, e.g. .../d5.txt -> d5."""
    return os.path.splitext(os.path.basename(path))[0]


def natural_key(doc_id):
    """Natural ordering so d2 sorts before d10."""
    m = re.match(r"([a-zA-Z]*)(\d+)$", doc_id)
    return (m.group(1), int(m.group(2))) if m else (doc_id, 0)


def build_positional_index(spark, folder):
    """
    Read every .txt file in `folder` and build the positional index with Spark.

    Returns (pos_index, n_docs, doc_ids) where pos_index is
    {term: {doc_id: [1-based positions]}} collected on the driver.
    """
    sc = spark.sparkContext

    # Read the files in plain Python, then hand them to Spark. Reading via
    # Hadoop's wholeTextFiles would require the native winutils/hadoop.dll
    # setup on Windows; this way the project runs with just Java + PySpark.
    paths = sorted(
        (os.path.join(folder, name) for name in os.listdir(folder)
         if name.lower().endswith(".txt")),
        key=lambda p: natural_key(doc_key(p)),
    )
    if not paths:
        raise SystemExit("No .txt documents found in: " + os.path.abspath(folder))

    file_contents = []
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            file_contents.append((path, f.read()))

    # (doc_id, [tokens])
    docs = sc.parallelize(file_contents) \
             .map(lambda kv: (doc_key(kv[0]), tokenize(kv[1]))).cache()
    doc_ids = sorted(docs.keys().collect(), key=natural_key)
    n_docs = len(doc_ids)

    # ((term, doc), position) -> group -> (term, (doc, [positions]))
    term_doc_positions = (
        docs.flatMap(lambda kv: [((t, kv[0]), p)
                                 for p, t in enumerate(kv[1], start=1)])
        .groupByKey()
        .map(lambda kv: (kv[0][0], (kv[0][1], sorted(kv[1]))))
    )

    # term -> {doc: [positions]}
    pos_index = (
        term_doc_positions
        .groupByKey()
        .mapValues(lambda items: dict(sorted(items, key=lambda x: natural_key(x[0]))))
        .collectAsMap()
    )
    return pos_index, n_docs, doc_ids


def compute_statistics(spark, pos_index, n_docs):
    """TF, weighted TF, DF, IDF, TF-IDF, vector lengths, normalized TF-IDF.

    TF and DF are computed with Spark RDDs from the index entries; the small
    per-term arithmetic is finished on the driver after collect.
    """
    sc = spark.sparkContext

    entries = []  # (term, doc, raw_tf)
    for term, docs in pos_index.items():
        for doc, positions in docs.items():
            entries.append((term, doc, len(positions)))

    entries_rdd = sc.parallelize(entries)

    # Raw TF: ((term, doc), tf)
    tf = entries_rdd.map(lambda e: ((e[0], e[1]), e[2])).collectAsMap()

    # DF: (term, df)
    df = entries_rdd.map(lambda e: (e[0], 1)).reduceByKey(lambda a, b: a + b).collectAsMap()

    idf = {t: math.log10(n_docs / d) for t, d in df.items()}

    weighted_tf = {k: (1.0 + math.log10(v)) if v > 0 else 0.0 for k, v in tf.items()}

    tf_idf = {}
    for term, docs in pos_index.items():
        for doc in docs:
            tf_idf[(term, doc)] = weighted_tf[(term, doc)] * idf[term]

    doc_length = {}
    for (term, doc), w in tf_idf.items():
        doc_length[doc] = doc_length.get(doc, 0.0) + w * w
    doc_length = {d: math.sqrt(s) for d, s in doc_length.items()}

    normalized = {(t, d): (w / doc_length[d] if doc_length.get(d) else 0.0)
                  for (t, d), w in tf_idf.items()}

    return {
        "tf": tf, "df": df, "idf": idf, "weighted_tf": weighted_tf,
        "tf_idf": tf_idf, "doc_length": doc_length, "normalized": normalized,
    }

# --------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------

def fmt(x):
    """0 stays 0, everything else gets 4 decimals (matches reference style)."""
    return "0" if x == 0 else f"{x:.4f}"


def print_positional_index(pos_index, doc_ids):
    print("\n" + "=" * 72)
    print("POSITIONAL INDEX  (term -> document IDs and 1-based positions)")
    print("=" * 72)
    for term in sorted(pos_index):
        parts = []
        for doc in doc_ids:
            if doc in pos_index[term]:
                parts.append(f"{doc}: {', '.join(str(p) for p in pos_index[term][doc])}")
        print(f"{term:<20} {'; '.join(parts)}")


def print_matrix(title, row_values, terms, doc_ids):
    """Generic term x document matrix printer."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    header = f"{'Term':<16}" + "".join(f"{d:>11}" for d in doc_ids)
    print(header)
    print("-" * len(header))
    for term in terms:
        cells = "".join(f"{fmt(row_values.get((term, d), 0)):>11}" for d in doc_ids)
        print(f"{term:<16}{cells}")


def print_all_statistics(stats, pos_index, doc_ids, n_docs):
    terms = sorted(pos_index)
    print_matrix("TERM FREQUENCY (TF) MATRIX - raw counts",
                 stats["tf"], terms, doc_ids)
    print_matrix("WEIGHTED TF MATRIX - 1 + log10(TF)",
                 stats["weighted_tf"], terms, doc_ids)

    print("\n" + "=" * 72)
    print("DOCUMENT FREQUENCY (DF) AND INVERSE DOCUMENT FREQUENCY (IDF)")
    print("=" * 72)
    print(f"{'Term':<20}{'DF':>6}{'IDF = log10(' + str(n_docs) + '/DF)':>22}")
    print("-" * 48)
    for term in terms:
        print(f"{term:<20}{stats['df'][term]:>6}{fmt(stats['idf'][term]):>22}")

    print_matrix("TF-IDF MATRIX - weighted TF x IDF", stats["tf_idf"], terms, doc_ids)

    print("\n" + "=" * 72)
    print("DOCUMENT VECTOR LENGTHS - sqrt(sum of squared TF-IDF weights)")
    print("=" * 72)
    for doc in doc_ids:
        print(f"{doc:<10}{fmt(stats['doc_length'].get(doc, 0)):>10}")

    print_matrix("NORMALIZED TF-IDF MATRIX - TF-IDF / document vector length",
                 stats["normalized"], terms, doc_ids)

# --------------------------------------------------------------------------
# Query processing
# --------------------------------------------------------------------------

def phrase_matches(pos_index, phrase_tokens):
    """Documents containing the exact contiguous phrase, with start positions."""
    if not phrase_tokens:
        return {}
    first = phrase_tokens[0]
    if first not in pos_index:
        return {}
    matches = {}
    for doc, starts in pos_index[first].items():
        hits = []
        for p in starts:
            ok = True
            for i, term in enumerate(phrase_tokens[1:], start=1):
                if p + i not in pos_index.get(term, {}).get(doc, set()):
                    ok = False
                    break
            if ok:
                hits.append(p)
        if hits:
            matches[doc] = hits
    return matches


def term_matches(pos_index, term):
    return {doc: list(pos_index[term][doc]) for doc in pos_index.get(term, {})}


def match_query(pos_index, operand):
    """Match one operand: a multi-word phrase or a single term."""
    tokens = tokenize(operand)
    if len(tokens) > 1:
        return phrase_matches(pos_index, tokens), tokens
    return term_matches(pos_index, tokens[0] if tokens else ""), tokens


def evaluate_query(pos_index, stats, query):
    """
    Evaluate one query and return the result as a dictionary.

    Supported forms:
        machine                                  term search
        machine learning                         phrase search
        machine learning AND data science        Boolean AND of two operands
        machine learning AND NOT data science    Boolean AND NOT
    """
    upper = query.upper()
    phrase_len = None  # words in the matched phrase, for position ranges
    if " AND NOT " in upper:
        cut = upper.index(" AND NOT ")
        left, right = query[:cut], query[cut + len(" AND NOT "):]
        left_docs, query_tokens = match_query(pos_index, left)
        right_docs, _ = match_query(pos_index, right)
        matched = {d: p for d, p in left_docs.items() if d not in right_docs}
        mode = "Boolean AND NOT"
        phrase_len = len(query_tokens)
    elif " AND " in upper:
        cut = upper.index(" AND ")
        left, right = query[:cut], query[cut + len(" AND "):]
        left_docs, left_tokens = match_query(pos_index, left)
        right_docs, right_tokens = match_query(pos_index, right)
        matched = {d: left_docs[d] for d in left_docs if d in right_docs}
        query_tokens = left_tokens + right_tokens
        mode = "Boolean AND"
        phrase_len = len(left_tokens)
    else:
        matched, query_tokens = match_query(pos_index, query)
        mode = "Phrase query" if len(query_tokens) > 1 else "Term search"
        phrase_len = len(query_tokens)

    result = {"query": query, "mode": mode, "query_tokens": query_tokens,
              "phrase_len": phrase_len, "matched": matched,
              "query_vector": [], "query_length": 0.0,
              "scores": {}, "ranking": []}
    if not matched:
        return result

    counts = {}
    for t in query_tokens:
        counts[t] = counts.get(t, 0) + 1
    q_weighted = {t: 1.0 + math.log10(c) for t, c in counts.items()}
    q_tfidf = {t: q_weighted[t] * stats["idf"].get(t, 0.0) for t in counts}
    q_len = math.sqrt(sum(w * w for w in q_tfidf.values()))
    q_norm = {t: (w / q_len if q_len else 0.0) for t, w in q_tfidf.items()}

    # Cosine similarity against the normalized document vectors.
    scores = {doc: sum(q_norm[t] * stats["normalized"].get((t, doc), 0.0)
                       for t in counts)
              for doc in matched}

    result["query_length"] = q_len
    result["query_vector"] = [(t, q_weighted[t], q_tfidf[t], q_norm[t])
                              for t in counts]
    result["scores"] = scores
    result["ranking"] = sorted(scores, key=lambda d: (-scores[d], natural_key(d)))
    return result


def run_query(pos_index, stats, doc_ids, query):
    """Run one query and print matches, query weights, scores and ranking."""
    print("\n" + "#" * 72)
    print(f"QUERY: {query}")
    print("#" * 72)

    res = evaluate_query(pos_index, stats, query)
    matched, tokens = res["matched"], res["query_tokens"]
    print(f"Mode: {res['mode']}   Query terms: {tokens}")

    print("\nMatched documents:")
    if not matched:
        print("  (none)")
    for doc in sorted(matched, key=natural_key):
        starts = matched[doc]
        if len(tokens) > 1 and res["mode"] != "Term search":
            n = res["phrase_len"]
            ranges = ", ".join(f"{p}-{p + n - 1}" for p in starts)
            print(f"  {doc:<6} start positions: {', '.join(map(str, starts)):<12} ranges: {ranges}")
        else:
            print(f"  {doc:<6} positions: {', '.join(map(str, starts))}")

    if not matched:
        return

    print(f"\nQuery vector length = {res['query_length']:.6f}")
    print(f"{'Query term':<16}{'Weighted TF':>14}{'Query TF-IDF':>16}{'Normalized weight':>20}")
    for t, w, tfidf, norm in res["query_vector"]:
        print(f"{t:<16}{fmt(w):>14}{fmt(tfidf):>16}{fmt(norm):>20}")

    print("\nSimilarity scores:")
    for doc in sorted(matched, key=natural_key):
        print(f"  {doc:<6}{res['scores'][doc]:.4f}")

    print("\nRanking (highest similarity first): " + " > ".join(res["ranking"]))

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    args = [a for a in sys.argv[1:]]
    folder = args[0] if args and not args[0].startswith("--") else "dataset"
    interactive = "--no-interactive" not in args
    cli_queries = [args[i + 1] for i, a in enumerate(args)
                   if a == "--query" and i + 1 < len(args)]

    spark = get_spark()
    pos_index, n_docs, doc_ids = build_positional_index(spark, folder)

    print(f"Loaded {n_docs} documents from '{folder}': {', '.join(doc_ids)}")

    stats = compute_statistics(spark, pos_index, n_docs)
    print_positional_index(pos_index, doc_ids)
    print_all_statistics(stats, pos_index, doc_ids, n_docs)

    # Queries: the CLI ones, or the three assigned Technology queries.
    queries = cli_queries or [
        "machine learning",
        "data science",
        "machine learning AND data science",
        "machine learning AND NOT data science",
    ]
    for q in queries:
        run_query(pos_index, stats, doc_ids, q)

    if interactive and sys.stdin.isatty():
        print("\n" + "=" * 72)
        print("Interactive mode - enter a term, phrase, or Boolean query.")
        print("Examples: machine | machine learning | cloud AND storage | "
              "machine learning AND NOT data science")
        print("Type 'exit' to quit.")
        print("=" * 72)
        while True:
            try:
                q = input("\nquery> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("exit", "quit"):
                break
            if q:
                run_query(pos_index, stats, doc_ids, q)

    spark.stop()


if __name__ == "__main__":
    main()

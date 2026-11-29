#!/usr/bin/env python3
"""
Verify the application's output against the assignment's reference values
(expected_reference.json, parsed from the official requirements PDF).

Run:  python verify_reference.py [dataset_folder]
Exits 0 when every check passes, 1 otherwise.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ir_app

TOL = 5e-5  # reference values are rounded to 4 decimals
failures = []


def check(label, got, want, tol=TOL):
    if isinstance(want, (int, float)):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    if not ok:
        failures.append(f"{label}: got {got!r}, expected {want!r}")


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    here = os.path.dirname(os.path.abspath(__file__))
    expected = json.load(open(os.path.join(here, "expected_reference.json")))

    spark = ir_app.get_spark()
    pos_index, n_docs, doc_ids = ir_app.build_positional_index(spark, folder)
    stats = ir_app.compute_statistics(spark, pos_index, n_docs)
    spark.stop()

    check("n_docs", n_docs, 10, 0)
    check("doc_ids", doc_ids, [f"d{i}" for i in range(1, 11)], 0)

    # 1. Positional index (exact)
    exp_pi = expected["positional_index"]
    check("index term set", sorted(pos_index), sorted(exp_pi), 0)
    for term, docs in exp_pi.items():
        for doc, positions in docs.items():
            got = pos_index.get(term, {}).get(doc)
            check(f"pos_index[{term}][{doc}]", got, positions, 0)

    # 2. Matrices (rounded tolerance)
    matrix_map = {
        "tf": stats["tf"],
        "weighted_tf": stats["weighted_tf"],
        "tf_idf": stats["tf_idf"],
        "normalized": stats["normalized"],
    }
    for name, got_matrix in matrix_map.items():
        for term, row in expected[name].items():
            for doc, want in row.items():
                got = got_matrix.get((term, doc), 0.0)
                check(f"{name}[{term}][{doc}]", got, want)

    # 3. DF / IDF
    for term, want in expected["df"].items():
        check(f"df[{term}]", stats["df"].get(term), want, 0)
    for term, want in expected["idf"].items():
        check(f"idf[{term}]", stats["idf"].get(term), want)

    # 4. Vector lengths
    for doc, want in expected["vector_lengths"].items():
        check(f"len[{doc}]", stats["doc_length"].get(doc), want)

    # 5. Queries: matches, scores, rankings, query vector lengths
    for query, want in expected["queries"].items():
        upper = query.upper()
        if " AND NOT " in upper:
            cut = upper.index(" AND NOT ")
            left_docs, q_tokens = ir_app.match_query(pos_index, query[:cut])
            right_docs, _ = ir_app.match_query(pos_index, query[cut + len(" AND NOT "):])
            matched = {d: p for d, p in left_docs.items() if d not in right_docs}
        elif " AND " in upper:
            cut = upper.index(" AND ")
            left_docs, lt = ir_app.match_query(pos_index, query[:cut])
            right_docs, rt = ir_app.match_query(pos_index, query[cut + len(" AND "):])
            matched = {d: left_docs[d] for d in left_docs if d in right_docs}
            q_tokens = lt + rt
        else:
            matched, q_tokens = ir_app.match_query(pos_index, query)

        if "matches" in want:  # phrase queries: exact match positions
            want_docs = {d: v["starts"] for d, v in want["matches"].items()}
            check(f"{query} matches", matched, want_docs, 0)
        else:
            check(f"{query} match docs", sorted(matched, key=ir_app.natural_key),
                  sorted(want["match_docs"], key=ir_app.natural_key), 0)

        counts = {}
        for t in q_tokens:
            counts[t] = counts.get(t, 0) + 1
        q_tfidf = {t: (1 + math.log10(c)) * stats["idf"].get(t, 0.0)
                   for t, c in counts.items()}
        q_len = math.sqrt(sum(w * w for w in q_tfidf.values()))
        check(f"{query} query length", q_len, want["query_vector_length"], 5e-7)

        q_norm = {t: w / q_len for t, w in q_tfidf.items()}
        scores = {d: sum(q_norm[t] * stats["normalized"].get((t, d), 0.0)
                         for t in counts) for d in matched}
        for doc, want_score in want["scores"].items():
            check(f"{query} score[{doc}]", scores.get(doc), want_score)
        ranking = sorted(scores, key=lambda d: (-scores[d], ir_app.natural_key(d)))
        check(f"{query} ranking", ranking, want["ranking"], 0)

    if failures:
        print(f"FAILED: {len(failures)} mismatches")
        for f in failures[:40]:
            print("  " + f)
        sys.exit(1)
    print("ALL CHECKS PASSED: positional index, TF, weighted TF, DF/IDF, "
          "TF-IDF, vector lengths, normalized TF-IDF, phrase/Boolean matches, "
          "similarity scores and rankings all match the reference.")


if __name__ == "__main__":
    main()

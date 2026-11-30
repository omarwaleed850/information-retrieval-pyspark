---
title: "Information Storage & Retrieval - Project Documentation"
subtitle: "PySpark-Based Information Retrieval Application - Technology Domain"
geometry: margin=2cm
---

**Team / Group No.:** __________ **Members:** ____________________________

**Assigned domain:** Technology - 10 documents (`d1.txt` to `d10.txt`)

**Assigned queries:** phrase `machine learning`, phrase `data science`,
`machine learning AND data science`, `machine learning AND NOT data science`

# 1. System Architecture

The application is a single-machine Apache Spark (PySpark) program with three
layers:

```
+-----------------------------+        +------------------------------+
|  Interface layer            |        |  ir_app.py  (command line)   |
|  (user input / results)     |        |  gui_app.py (browser window) |
+--------------+--------------+        +---------------+--------------+
               |                                         |
               v                                         v
+-------------------------------------------------------------+
|  Retrieval layer (driver)                                   |
|  - query parsing (term / phrase / AND / AND NOT)            |
|  - phrase matching on the positional index                  |
|  - query vector weighting and cosine-similarity ranking     |
|  - table printing (index, TF, DF/IDF, TF-IDF, normalized)   |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|  Spark layer (RDDs)                                         |
|  - wholeTextFiles: read every .txt in the dataset folder    |
|  - flatMap: token -> ((term, doc), 1-based position)        |
|  - groupByKey: positional index  term -> {doc: [positions]} |
|  - reduceByKey: document frequency per term                 |
+-------------------------------------------------------------+
```

- **Spark layer.** `SparkContext.wholeTextFiles` imports the dataset folder as
  one record per file. RDD transformations tokenize each document and build
  the positional index and the document frequencies in a distributed way.
- **Retrieval layer.** The collected index (small enough for the driver in
  this project) is used for phrase matching, Boolean set operations and
  TF-IDF weighting.
- **Interface layer.** The same functions back both the command-line
  application and the GUI; no logic is duplicated.

# 2. Algorithms and Formulas

All logarithms are base 10. `N` is the number of documents (here `N = 10`).

**Positional index.** For every term, the index stores each document it
appears in and all 1-based token positions of the term in that document:

```
term -> { document -> [position1, position2, ...] }
```

**Term Frequency (TF).** Raw TF is the number of occurrences of term `t` in
document `d` (the length of its position list). The weighted form dampens
repeated terms logarithmically:

```
TF(t, d)          = count of t in d
WeightedTF(t, d)  = 1 + log10(TF(t, d))   if TF(t, d) > 0, else 0
```

**Document Frequency (DF) and Inverse Document Frequency (IDF).**

```
DF(t)   = number of documents containing t
IDF(t)  = log10(N / DF(t))
```

**TF-IDF, vector length, normalization.**

```
TF-IDF(t, d)      = WeightedTF(t, d) * IDF(t)
Length(d)         = sqrt( sum over t of TF-IDF(t, d)^2 )
Normalized(t, d)  = TF-IDF(t, d) / Length(d)
```

**Queries.** A phrase query matches document `d` only when the phrase terms
appear contiguously: if the first term has a position `p` in `d`, the second
term must have position `p + 1`, and so on (exact, contiguous match using the
positional index). Boolean AND intersects the two match sets; AND NOT keeps
the documents matching the first operand and removes those matching the
second.

**Similarity and ranking.** Query terms are weighted with the same
`1 + log10(TF)` rule and the collection IDF, then the query vector is
normalized. The similarity between the query `q` and a matching document `d`
is the cosine similarity - the dot product of the two normalized vectors:

```
sim(q, d) = sum over t in q of NormalizedQuery(t) * Normalized(t, d)
```

Matching documents are ranked from the highest similarity to the lowest.

## Required explanations

**How positional information supports phrase queries.** Because the index
stores every token position, the program can check contiguity: `machine
learning` matches d5 at position 1 because `machine` is at position 1 and
`learning` at position 2. Without positions we could only say both terms
occur in d5, not that they form the phrase.

**Relationship between DF and IDF, and why repeated terms affect TF.** IDF
decreases as DF increases: a term in all 10 documents has `IDF = log10(1) =
0`, while a term in 1 document has `IDF = 1`. Rare terms are more
discriminating, so they weigh more. Raw TF grows with every repetition of a
term in the same document, so frequent terms count more; the weighted form
`1 + log10(TF)` keeps the growth logarithmic instead of linear (three
occurrences of `machine` in d5 give `1.4771`, not `3`).

**Purpose of TF-IDF and vector normalization.** TF-IDF balances how often a
term appears in a document (TF) against how rare it is in the collection
(IDF), so common words like `data` (IDF 0.1549) cannot dominate specific
words like `analytics` (IDF 1.0). Normalization divides each document vector
by its length so long documents with many terms do not automatically score
higher than short ones; only the direction of the vector (the mix of terms)
matters.

**How similarity scores rank documents.** The score is the cosine between
the normalized query vector and each normalized document vector. A document
whose term mix matches the query exactly scores 1.0 (d1 for `machine
learning`); the more a document's weight is spread over other terms, the
lower its score. Sorting by this score ranks the most on-topic document
first.

**AND versus AND NOT (Technology dataset).** `machine learning AND data
science` returns the intersection of the two phrase matches: only **d5**
contains both phrases. `machine learning AND NOT data science` keeps the
documents matching the first phrase and removes those matching the second:
**d1, d2, d7, d10** (d5 is excluded because it also contains `data science`).

# 3. Implementation

The project is Python 3 + PySpark, in four files:

- **`ir_app.py`** - command-line application.
  - `get_spark()` creates a local `SparkSession`.
  - `build_positional_index()` reads the folder with
    `sc.wholeTextFiles("folder/*.txt")`, tokenizes each document with the
    regular expression `[a-z0-9]+` (lowercased), then builds the index with
    RDD operations: `flatMap` emits `((term, doc), position)` with positions
    counted from 1, `groupByKey` collects the sorted position lists, and a
    second `groupByKey` assembles `term -> {doc: [positions]}`.
  - `compute_statistics()` derives raw TF from the position counts, DF with
    `reduceByKey` over distinct `(term, doc)` pairs, then IDF, weighted TF,
    TF-IDF, document vector lengths and the normalized matrix.
  - `phrase_matches()` checks contiguous offsets (`p`, `p+1`, ...) in the
    positional index. `run_query()` parses term, phrase, AND and AND NOT
    queries, prints matched documents with positions, the query weights, the
    similarity scores and the ranking.
- **`gui_app.py`** - browser interface (bonus), served locally with the
  Python standard library: dataset folder, index build button, query entry
  with term / phrase / AND / AND NOT examples, ranked results with
  highlighted matches, and tabs for the index, TF / DF / IDF and TF-IDF
  tables. It calls the same `ir_app` functions (`evaluate_query` returns the
  structured result that the command line also prints).
- **`verify_reference.py`** - rebuilds the index and compares every number
  (positional index, all matrices, DF/IDF, vector lengths, query matches,
  scores and rankings) against `expected_reference.json`, the reference
  values from the assignment document.
- **`dataset/`** - the ten Technology documents `d1.txt` ... `d10.txt`.

Nothing is hardcoded to the dataset: file names, document count and contents
all come from the imported folder, so the application processes any folder of
`.txt` documents (dataset-flexibility bonus).

# 4. Execution Instructions

Requirements: Python 3.8 or newer, a Java 8/11/17 JDK on the PATH
(`java -version` must work), then:

```bash
pip install -r requirements.txt
```

**Command line (from the project folder):**

```bash
python ir_app.py dataset
```

The application loads the documents, builds the positional index with Spark,
prints all tables, and runs the four assigned queries with their similarity
scores and rankings. In a terminal it then accepts further queries
interactively (`exit` to quit). Variants:

```bash
python ir_app.py dataset --no-interactive
python ir_app.py dataset --query "cloud AND storage"
python ir_app.py path\to\another\dataset
```

Query forms: `machine` (term), `machine learning` (phrase),
`machine learning AND data science`, `machine learning AND NOT data science`.

**GUI (bonus):**

```bash
python gui_app.py
```

Choose the dataset folder, click **Build positional index**, type a query
or use an example button, click **Search**. The page opens in the browser.

**Verification:**

```bash
python verify_reference.py dataset
```

prints `ALL CHECKS PASSED` when the outputs match the reference calculations.

# 5. Sample Outputs

Full output of `python ir_app.py dataset` is in `sample_output.txt`; the
following are the actual program outputs on the Technology dataset. Every
value matches the assignment's reference calculations (checked by
`verify_reference.py`).

## 5.1 Positional index (actual program output)

```
analysis             d3: 5
analytics            d8: 5
and                  d5: 8
applications         d10: 7
artificial           d4: 1; d7: 1
cloud                d6: 1; d9: 1, 3
computing            d6: 2; d8: 8; d9: 2
data                 d2: 4; d3: 1; d5: 6; d6: 4; d8: 1, 4; d9: 6; d10: 9
explores             d8: 3
improve              d10: 4
improves             d2: 3
intelligence         d4: 2; d7: 2
learning             d1: 2; d2: 2; d5: 2, 10; d7: 5; d10: 2, 6
machine              d1: 1; d2: 1; d5: 1, 3, 9; d7: 4; d10: 1, 5
models               d5: 4; d7: 6; d10: 3
powers               d4: 3
processing           d2: 5
research             d8: 7; d10: 8
science              d3: 2; d5: 7; d8: 2
smart                d4: 4
storage              d6: 5; d9: 4
support              d3: 4; d5: 5
supports             d6: 3; d9: 5
systems              d4: 5; d8: 9; d9: 7; d10: 10
through              d8: 6
tools                d3: 3
uses                 d7: 3
```

## 5.2 DF and IDF (actual program output)

```
Term                DF   IDF = log10(10/DF)
analysis             1              1.0000
analytics            1              1.0000
and                  1              1.0000
applications         1              1.0000
artificial           2              0.6990
cloud                2              0.6990
computing            3              0.5229
data                 7              0.1549
explores             1              1.0000
improve              1              1.0000
improves             1              1.0000
intelligence         2              0.6990
learning             5              0.3010
machine              5              0.3010
models               3              0.5229
powers               1              1.0000
processing           1              1.0000
research             2              0.6990
science              3              0.5229
smart                1              1.0000
storage              2              0.6990
support              2              0.6990
supports             2              0.6990
systems              4              0.3979
through              1              1.0000
tools                1              1.0000
uses                 1              1.0000
```

## 5.3 Document vector lengths (actual program output)

```
d1          0.4257
d2          1.4850
d3          1.6691
d4          1.7707
d5          1.5526
d6          1.3278
d7          1.5594
d8          2.0577
d9          1.5033
d10         1.8031
```

## 5.4 Phrase query `machine learning` (actual program output)

```
Matched documents:
  d1     start positions: 1            ranges: 1-2
  d2     start positions: 1            ranges: 1-2
  d5     start positions: 1, 9         ranges: 1-2, 9-10
  d7     start positions: 4            ranges: 4-5
  d10    start positions: 1, 5         ranges: 1-2, 5-6

Query vector length = 0.425721
Query term         Weighted TF    Query TF-IDF   Normalized weight
machine                 1.0000          0.3010              0.7071
learning                1.0000          0.3010              0.7071

Similarity scores:
  d1    1.0000
  d2    0.2867
  d5    0.3809
  d7    0.2730
  d10   0.3072

Ranking (highest similarity first): d1 > d5 > d10 > d2 > d7
```

## 5.5 Phrase query `data science` (actual program output)

```
Matched documents:
  d3     start positions: 1            ranges: 1-2
  d5     start positions: 6            ranges: 6-7
  d8     start positions: 1            ranges: 1-2

Query vector length = 0.545341
Query term         Weighted TF    Query TF-IDF   Normalized weight
data                    1.0000          0.1549              0.2840
science                 1.0000          0.5229              0.9588

Similarity scores:
  d3    0.3267
  d5    0.3513
  d8    0.2715

Ranking (highest similarity first): d5 > d3 > d8
```

## 5.6 Boolean query `machine learning AND data science`

```
Matched documents: d5
Query vector length = 0.691834
machine   1.0000   0.3010   0.4351     learning  1.0000   0.3010   0.4351
data      1.0000   0.1549   0.2239     science   1.0000   0.5229   0.7558
Similarity scores: d5  0.5113
Ranking (highest similarity first): d5
```

## 5.7 Boolean query `machine learning AND NOT data science`

```
Matched documents: d1, d2, d7, d10   (d5 excluded - it also matches "data science")
Query vector length = 0.425721   (query terms: machine, learning)
Similarity scores: d1 1.0000   d2 0.2867   d7 0.2730   d10 0.3072
Ranking (highest similarity first): d1 > d10 > d2 > d7
```

The TF, weighted TF, TF-IDF and normalized TF-IDF matrices printed by the
application match the reference calculations cell by cell; they are omitted
here only for page width and appear in full in `sample_output.txt`.

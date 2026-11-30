# PySpark Information Retrieval - Technology Domain

Information Storage & Retrieval course project. A PySpark application that
builds a **positional index** from a folder of text documents, computes
**TF / DF / IDF / TF-IDF / normalized TF-IDF**, and answers **term, phrase and
Boolean (AND, AND NOT) queries** with cosine-similarity ranking.

Assigned domain: **Technology** (10 documents, `dataset/d1.txt` to `d10.txt`).
Assigned queries: phrase `machine learning`, phrase `data science`,
`machine learning AND data science`, `machine learning AND NOT data science`.

## Files

| File | Purpose |
|---|---|
| `ir_app.py` | Main command-line application (Spark index + statistics + queries) |
| `gui_app.py` | Graphical interface in the browser (bonus feature) |
| `verify_reference.py` | Checks every output against the assignment's reference values |
| `expected_reference.json` | Reference values parsed from the assignment PDF |
| `dataset/` | The 10 Technology documents (`d1.txt` ... `d10.txt`) |
| `sample_output.txt` | Full output of one run on the Technology dataset |
| `Documentation.pdf` | Print-ready hard-copy documentation |
| `requirements.txt` | Python dependency |

## Requirements

- Python 3.8+
- Java 8, 11 or 17 (needed by Spark)
- `pip install -r requirements.txt`

On Windows, install a JDK (for example
[Microsoft OpenJDK](https://learn.microsoft.com/java/openjdk/download) or
[Eclipse Temurin](https://adoptium.net/)) and make sure `java -version`
works in CMD before running. If several JDKs are installed, point the app
at Java 17 for the current CMD window:

```bat
set "JAVA_HOME=C:\Program Files\Eclipse Adoptium\jdk-17.0.21.10002-hotspot"
set "PATH=%JAVA_HOME%\bin;%PATH%"
```

(Adjust the folder name to the installed JDK version.)

No Hadoop, winutils.exe, hadoop.dll, HADOOP_HOME or SPARK_LOCAL_* setup is
needed, on any operating system: the app reads the dataset files with plain
Python and pins the Spark driver to localhost, so it also works on PCs whose
name contains characters Spark rejects (such as an underscore). It also sets
`PYSPARK_PYTHON` and `PYSPARK_DRIVER_PYTHON` to the interpreter running the
app, so Spark workers use the active virtual environment on Windows. The
`winutils.exe not found` / `native-hadoop library` warnings that may appear
on Windows are harmless and can be ignored.

## Running (command line)

```bash
python ir_app.py dataset
```

This loads every `.txt` file in the folder, builds the positional index with
Spark, prints the index, the TF / weighted TF / DF / IDF / TF-IDF / vector
length / normalized TF-IDF tables, then runs the four assigned queries with
similarity scores and rankings. When run in a terminal it then opens an
interactive loop for your own queries.

Useful variants:

```bash
python ir_app.py dataset --no-interactive          # stop after assigned queries
python ir_app.py dataset --query "cloud AND storage"   # run a custom query
python ir_app.py path\to\other\folder              # any folder of .txt files
```

Query forms:

- `machine` - term search
- `machine learning` - phrase search (exact, contiguous, uses the positional index)
- `machine learning AND data science` - Boolean intersection
- `machine learning AND NOT data science` - first phrase minus the second

## Running (GUI, bonus)

```bash
python gui_app.py
```

This opens the interface in your browser (no extra install, it uses Python's
built-in web server). Steps: enter the dataset folder, click **Build
positional index**, then type a query or click one of the example buttons
(term, phrase, AND, AND NOT) and click **Search**. Tabs show the ranked
results with highlighted matches, the positional index, the TF / DF / IDF
tables, TF-IDF and the documents. Stop it with Ctrl+C in CMD. Options:
`python gui_app.py dataset --port 8765 --no-browser`.

## Checking correctness

```bash
python verify_reference.py dataset
```

Compares the positional index, all matrices, DF/IDF, vector lengths, phrase
and Boolean matches, similarity scores and rankings against the reference
values from the assignment document. Prints `ALL CHECKS PASSED` when the
implementation matches.

## How it works (summary)

1. **Dataset import** - every `.txt` file in the chosen folder is read as
   one record per document (plain Python file reads, handed to Spark with
   `parallelize`, so no Hadoop native libraries are required on Windows).
2. **Positional index** - documents are tokenized (lowercase alphanumeric);
   a Spark RDD maps every token to `(term, doc, position)` with 1-based
   positions, then groups them into `term -> {doc: [positions]}`.
3. **Statistics** - raw TF comes from the position counts, DF from a
   `reduceByKey` over distinct `(term, doc)` pairs, then
   `IDF = log10(N / DF)`, `weighted TF = 1 + log10(TF)`,
   `TF-IDF = weighted TF x IDF`, document vector lengths, and normalized
   TF-IDF (each weight divided by its document's vector length).
4. **Queries** - phrase matches are found by checking that each phrase term
   appears at offset `+1` from the previous term's positions in the same
   document. Boolean AND intersects two match sets; AND NOT subtracts the
   second set from the first.
5. **Ranking** - the query is weighted with the same `1 + log10(TF)` rule and
   the collection IDF, normalized, and scored against each matching
   document's normalized vector (cosine similarity). Documents are listed
   from highest to lowest similarity.

Full details, formulas and sample outputs are in `Documentation.pdf`.

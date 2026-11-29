#!/usr/bin/env python3
"""
Graphical interface for the PySpark IR application (bonus feature).

Lets the user pick a dataset folder, build the positional index with Spark,
enter term / phrase / Boolean queries, and view the results, index and
statistics tables. The heavy work runs in ir_app.py; this window only
collects input and shows output.

Run:  python gui_app.py
"""
import io
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from contextlib import redirect_stdout

import ir_app


class IRGui(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PySpark Information Retrieval - Positional Index")
        self.geometry("980x700")

        self.spark = None
        self.pos_index = None
        self.stats = None
        self.doc_ids = []
        self.n_docs = 0

        top = ttk.Frame(self)
        top.pack(fill=tk.X, padx=8, pady=6)

        ttk.Label(top, text="Dataset folder:").pack(side=tk.LEFT)
        self.folder_var = tk.StringVar(value="dataset")
        ttk.Entry(top, textvariable=self.folder_var, width=40).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Browse...", command=self.browse).pack(side=tk.LEFT)
        ttk.Button(top, text="Build index", command=self.build).pack(side=tk.LEFT, padx=8)

        query = ttk.Frame(self)
        query.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(query, text="Query:").pack(side=tk.LEFT)
        self.query_var = tk.StringVar(value="machine learning AND data science")
        entry = ttk.Entry(query, textvariable=self.query_var, width=60)
        entry.pack(side=tk.LEFT, padx=4)
        entry.bind("<Return>", lambda _e: self.run_query())
        ttk.Button(query, text="Search", command=self.run_query).pack(side=tk.LEFT)
        ttk.Label(query, text="  (term | phrase | A AND B | A AND NOT B)").pack(side=tk.LEFT)

        self.output = tk.Text(self, wrap=tk.NONE, font=("Courier New", 10))
        self.output.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        yscroll = ttk.Scrollbar(self.output, command=self.output.yview)
        self.output.configure(yscrollcommand=yscroll.set)

        self.status = tk.StringVar(value="Choose a dataset folder and click 'Build index'.")
        ttk.Label(self, textvariable=self.status, anchor=tk.W).pack(fill=tk.X, padx=8, pady=4)

    def browse(self):
        folder = filedialog.askdirectory()
        if folder:
            self.folder_var.set(folder)

    def log(self, text):
        self.output.insert(tk.END, text)
        self.output.see(tk.END)

    def clear(self):
        self.output.delete("1.0", tk.END)

    def build(self):
        folder = self.folder_var.get().strip() or "dataset"
        self.status.set("Building positional index with Spark...")
        self.clear()

        def work():
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    if self.spark is None:
                        self.spark = ir_app.get_spark()
                    self.pos_index, self.n_docs, self.doc_ids = \
                        ir_app.build_positional_index(self.spark, folder)
                    self.stats = ir_app.compute_statistics(
                        self.spark, self.pos_index, self.n_docs)
                    print(f"Loaded {self.n_docs} documents from '{folder}': "
                          f"{', '.join(self.doc_ids)}")
                    ir_app.print_positional_index(self.pos_index, self.doc_ids)
                    ir_app.print_all_statistics(
                        self.stats, self.pos_index, self.doc_ids, self.n_docs)
                self.after(0, lambda: self._built(buf.getvalue()))
            except Exception as exc:  # show any Spark/IO problem in the window
                self.after(0, lambda: self.status.set(f"Error: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _built(self, text):
        self.log(text)
        self.status.set("Index ready. Enter a query and click Search.")

    def run_query(self):
        if self.stats is None:
            self.status.set("Build the index first.")
            return
        q = self.query_var.get().strip()
        if not q:
            return
        buf = io.StringIO()
        with redirect_stdout(buf):
            ir_app.run_query(self.pos_index, self.stats, self.doc_ids, q)
        self.log("\n" + buf.getvalue())
        self.status.set("Query finished.")

    def destroy(self):
        if self.spark is not None:
            self.spark.stop()
        super().destroy()


if __name__ == "__main__":
    IRGui().mainloop()

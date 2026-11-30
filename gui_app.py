#!/usr/bin/env python3
"""
Graphical interface for the PySpark IR application.

Starts a small local web server and opens the interface in your browser.
Uses only the Python standard library besides PySpark, so nothing extra has
to be installed. All the work is done by ir_app.py:

    1. Build the positional index of a dataset folder (Spark).
    2. Search with term, phrase, A AND B and A AND NOT B queries.
    3. Inspect the index, TF / DF / IDF / TF-IDF tables and the documents.

Run:  python gui_app.py [dataset_folder] [--port 8765] [--no-browser]
"""
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ir_app

LOCK = threading.Lock()
STATE = {"spark": None, "folder": None, "pos_index": None, "stats": None,
         "doc_ids": [], "n_docs": 0, "texts": {}}

EXAMPLES = [
    ("Term", "machine"),
    ("Phrase", "machine learning"),
    ("Phrase", "data science"),
    ("AND", "machine learning AND data science"),
    ("AND NOT", "machine learning AND NOT data science"),
]


def build(folder):
    """Build the positional index and statistics for a folder."""
    if not os.path.isdir(folder):
        raise ValueError(f"Folder not found: {os.path.abspath(folder)}")
    if STATE["spark"] is None:
        STATE["spark"] = ir_app.get_spark()
    spark = STATE["spark"]
    try:
        pos_index, n_docs, doc_ids = ir_app.build_positional_index(spark, folder)
    except SystemExit as exc:  # ir_app exits when the folder has no .txt files
        raise ValueError(str(exc))
    STATE.update(folder=folder, pos_index=pos_index, n_docs=n_docs,
                 doc_ids=doc_ids,
                 stats=ir_app.compute_statistics(spark, pos_index, n_docs))
    texts = {}
    for doc in doc_ids:
        with open(os.path.join(folder, doc + ".txt"), encoding="utf-8",
                  errors="replace") as f:
            texts[doc] = ir_app.tokenize(f.read())
    STATE["texts"] = texts
    return overview()


def overview():
    s, st = STATE, STATE["stats"]
    terms = sorted(s["pos_index"])
    docs = s["doc_ids"]

    def matrix(key):
        return [[ir_app.fmt(st[key].get((t, d), 0)) for d in docs] for t in terms]

    return {
        "folder": s["folder"], "n_docs": s["n_docs"], "docs": docs,
        "terms": terms,
        "index": [{"term": t, "postings": {d: s["pos_index"][t][d]
                                           for d in docs if d in s["pos_index"][t]}}
                  for t in terms],
        "df": [[t, st["df"][t], ir_app.fmt(st["idf"][t])] for t in terms],
        "doc_length": [[d, ir_app.fmt(st["doc_length"].get(d, 0))] for d in docs],
        "tf": matrix("tf"), "weighted_tf": matrix("weighted_tf"),
        "tf_idf": matrix("tf_idf"), "normalized": matrix("normalized"),
        "documents": [{"id": d, "words": len(s["texts"][d])} for d in docs],
    }


def search(query):
    res = ir_app.evaluate_query(STATE["pos_index"], STATE["stats"], query)
    n = res["phrase_len"] or 1
    rows = []
    for doc in res["ranking"]:
        starts = sorted(res["matched"][doc])
        words = STATE["texts"][doc]
        marks = set()
        for p in starts:
            marks.update(range(p, p + n))
        rows.append({
            "doc": doc, "score": round(res["scores"][doc], 4),
            "positions": starts,
            "ranges": [f"{p}-{p + n - 1}" if n > 1 else str(p) for p in starts],
            "words": [[w, i + 1 in marks] for i, w in enumerate(words)],
        })
    return {
        "query": res["query"], "mode": res["mode"], "terms": res["query_tokens"],
        "query_length": round(res["query_length"], 6),
        "query_vector": [[t, ir_app.fmt(w), ir_app.fmt(x), ir_app.fmt(nw)]
                         for t, w, x, nw in res["query_vector"]],
        "results": rows,
        "ranking": res["ranking"],
    }


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>PySpark Information Retrieval</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.45 Segoe UI,Arial,sans-serif;background:#f3f5f9;color:#1d2433}
header{background:#1f3a68;color:#fff;padding:14px 24px}header h1{margin:0;font-size:20px}header p{margin:2px 0 0;opacity:.8;font-size:13px}
main{max-width:1150px;margin:16px auto;padding:0 16px}
.card{background:#fff;border-radius:8px;box-shadow:0 1px 3px #0002;padding:14px 16px;margin-bottom:14px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
input[type=text]{flex:1;min-width:200px;padding:8px 10px;border:1px solid #b9c2d3;border-radius:6px;font-size:14px}
button{padding:8px 14px;border:0;border-radius:6px;background:#2a5bd7;color:#fff;font-size:14px;cursor:pointer}
button:disabled{background:#9aa7c4;cursor:default}
button.ex{background:#e8edf8;color:#1f3a68;padding:5px 10px;font-size:13px}
button.ex b{color:#2a5bd7;margin-right:4px}
label{font-weight:600;min-width:90px}
#status{font-size:13px;color:#4a5875;margin-top:8px}#status.err{color:#b3261e}
.tabs{display:flex;gap:2px;border-bottom:2px solid #d5dcea;margin-bottom:12px;flex-wrap:wrap}
.tab{padding:8px 14px;background:none;color:#4a5875;border-radius:6px 6px 0 0}
.tab.on{background:#2a5bd7;color:#fff}
table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #d5dcea;padding:4px 9px;text-align:right}
th{background:#eef2fa;position:sticky;top:0}td:first-child,th:first-child{text-align:left;font-weight:600}
.scroll{max-height:460px;overflow:auto}
.pill{display:inline-block;background:#e8edf8;color:#1f3a68;border-radius:10px;padding:1px 9px;margin:0 4px 0 0;font-size:12px}
.pill.mode{background:#2a5bd7;color:#fff}
mark{background:#ffe066;padding:0 1px;border-radius:2px}
.res{border:1px solid #d5dcea;border-radius:6px;padding:10px;margin:8px 0}
.res h3{margin:0 0 4px;font-size:15px}.score{float:right;font-weight:700;color:#1b7a3a}
.words{color:#39445c;margin-top:4px}.rank{font-size:16px;font-weight:600;margin:8px 0}
.hint{color:#6a7792;font-size:12.5px}
</style></head><body>
<header><h1>PySpark Information Retrieval</h1><p>Positional index &middot; term, phrase and Boolean (AND, AND NOT) search &middot; cosine-similarity ranking</p></header>
<main>
<div class="card">
 <div class="row"><label>1. Dataset</label><input type="text" id="folder" value="__FOLDER__"><button id="buildBtn" onclick="build()">Build positional index</button></div>
 <div id="status">Enter the dataset folder and click "Build positional index".</div>
</div>
<div class="card">
 <div class="row"><label>2. Query</label><input type="text" id="q" value="machine learning AND data science" onkeydown="if(event.key=='Enter')go()"><button id="goBtn" onclick="go()" disabled>Search</button></div>
 <div class="row" style="margin-top:8px"><span class="hint">Try:</span>__EXAMPLES__</div>
 <div class="hint" style="margin-top:6px">Term: <code>machine</code> &nbsp; Phrase: <code>machine learning</code> &nbsp; Boolean: <code>A AND B</code>, <code>A AND NOT B</code> (A and B can be a term or a phrase)</div>
</div>
<div class="card">
 <div class="tabs" id="tabs"></div>
 <div id="view">Build the index to begin.</div>
</div>
</main>
<script>
const TABS=["Search results","Positional index","TF / DF / IDF","TF-IDF","Documents"];
let tab=0,OV=null,SR=null;
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function status(t,err){$('status').textContent=t;$('status').className=err?'err':''}
async function api(path,body){const r=await fetch(path,{method:'POST',body:JSON.stringify(body)});const j=await r.json();if(!r.ok)throw new Error(j.error||'Request failed');return j}
async function build(){
 $('buildBtn').disabled=true;status('Building positional index with Spark (this can take a few seconds)...');
 try{OV=await api('/api/build',{folder:$('folder').value.trim()});SR=null;$('goBtn').disabled=false;
  status('Index ready: '+OV.n_docs+' documents ('+OV.docs.join(', ')+'), '+OV.terms.length+' distinct terms.');go()}
 catch(e){status('Error: '+e.message,true)}
 $('buildBtn').disabled=false}
async function go(){
 if(!OV)return;const q=$('q').value.trim();if(!q)return;
 try{SR=await api('/api/search',{query:q});tab=0;render();status('Query finished: '+SR.mode+', '+SR.results.length+' matching document(s).')}
 catch(e){status('Error: '+e.message,true)}}
function ex(q){$('q').value=q;go()}
function setTab(i){tab=i;render()}
function matrix(title,docs,terms,rows){
 let h='<h3>'+title+'</h3><div class="scroll"><table><tr><th>Term</th>'+docs.map(d=>'<th>'+d+'</th>').join('')+'</tr>';
 terms.forEach((t,i)=>{h+='<tr><td>'+esc(t)+'</td>'+rows[i].map(v=>'<td>'+v+'</td>').join('')+'</tr>'});return h+'</table></div>'}
function render(){
 $('tabs').innerHTML=TABS.map((t,i)=>'<button class="tab'+(i==tab?' on':'')+'" onclick="setTab('+i+')">'+t+'</button>').join('');
 const v=$('view');if(!OV){v.textContent='Build the index to begin.';return}
 if(tab==0){
  if(!SR){v.textContent='Enter a query and click Search.';return}
  let h='<div><span class="pill mode">'+SR.mode+'</span>'+SR.terms.map(t=>'<span class="pill">'+esc(t)+'</span>').join('')+'</div>';
  if(!SR.results.length){v.innerHTML=h+'<p>No document matches this query.</p>';return}
  h+='<div class="rank">Ranking: '+SR.ranking.join(' &gt; ')+'</div>';
  SR.results.forEach(r=>{h+='<div class="res"><span class="score">similarity '+r.score.toFixed(4)+'</span><h3>'+r.doc+'</h3><div class="hint">Match positions: '+r.ranges.join(', ')+'</div><div class="words">'+
   r.words.map(w=>w[1]?'<mark>'+esc(w[0])+'</mark>':esc(w[0])).join(' ')+'</div></div>'});
  h+='<h3>Query vector (length '+SR.query_length+')</h3><table><tr><th>Query term</th><th>Weighted TF</th><th>Query TF-IDF</th><th>Normalized weight</th></tr>'+
   SR.query_vector.map(r=>'<tr><td>'+esc(r[0])+'</td><td>'+r[1]+'</td><td>'+r[2]+'</td><td>'+r[3]+'</td></tr>').join('')+'</table>';
  v.innerHTML=h}
 else if(tab==1){
  v.innerHTML='<h3>Positional index (term &rarr; document: 1-based positions)</h3><div class="scroll"><table><tr><th>Term</th><th>Postings</th></tr>'+
   OV.index.map(e=>'<tr><td>'+esc(e.term)+'</td><td style="text-align:left">'+Object.entries(e.postings).map(([d,p])=>d+': '+p.join(', ')).join(' &nbsp;|&nbsp; ')+'</td></tr>').join('')+'</table></div>'}
 else if(tab==2){
  v.innerHTML=matrix('Term frequency (raw counts)',OV.docs,OV.terms,OV.tf)+matrix('Weighted TF = 1 + log10(TF)',OV.docs,OV.terms,OV.weighted_tf)+
   '<h3>Document frequency and IDF</h3><div class="scroll"><table><tr><th>Term</th><th>DF</th><th>IDF</th></tr>'+OV.df.map(r=>'<tr><td>'+esc(r[0])+'</td><td>'+r[1]+'</td><td>'+r[2]+'</td></tr>').join('')+'</table></div>'}
 else if(tab==3){
  v.innerHTML=matrix('TF-IDF',OV.docs,OV.terms,OV.tf_idf)+'<h3>Document vector lengths</h3><table><tr><th>Document</th><th>Length</th></tr>'+
   OV.doc_length.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td></tr>').join('')+'</table>'+matrix('Normalized TF-IDF',OV.docs,OV.terms,OV.normalized)}
 else{v.innerHTML='<h3>Documents in '+esc(OV.folder)+'</h3><table><tr><th>Document</th><th>Words</th></tr>'+OV.documents.map(d=>'<tr><td>'+d.id+'</td><td>'+d.words+'</td></tr>').join('')+'</table>'}
}
render();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        examples = "".join(
            f'<button class="ex" onclick="ex(this.dataset.q)" data-q="{q}"><b>{kind}</b>{q}</button>'
            for kind, q in EXAMPLES)
        page = PAGE.replace("__FOLDER__", self.server.default_folder) \
                   .replace("__EXAMPLES__", examples)
        self._send(200, page, "text/html")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            with LOCK:
                if self.path == "/api/build":
                    out = build(body.get("folder") or self.server.default_folder)
                elif self.path == "/api/search":
                    if STATE["stats"] is None:
                        raise ValueError("Build the index first.")
                    out = search(body.get("query", ""))
                else:
                    return self._send(404, json.dumps({"error": "not found"}))
            self._send(200, json.dumps(out))
        except Exception as exc:  # report any Spark / IO problem in the page
            self._send(400, json.dumps({"error": str(exc)}))

    def log_message(self, *_args):
        pass


def main():
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1]) if "--port" in args else 8765
    folders = [a for i, a in enumerate(args)
               if not a.startswith("--") and (i == 0 or args[i - 1] != "--port")]
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.default_folder = folders[0] if folders else "dataset"
    url = f"http://127.0.0.1:{port}/"
    print(f"IR interface running at {url}  (press Ctrl+C to stop)")
    if "--no-browser" not in args:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if STATE["spark"] is not None:
            STATE["spark"].stop()


if __name__ == "__main__":
    main()

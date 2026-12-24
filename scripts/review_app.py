"""Local page for judging 200 cases where the extractor and H&M's catalogue disagree.

Each choice is saved at once to data/attributes/review_200.csv, so the review can be done in several sittings.

Usage: python scripts/review_app.py            then open http://127.0.0.1:8600
       python scripts/review_app.py --summary  writes results/attribute_review.json
"""
import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mfr.attributes.schema import OUT  # noqa: E402
from mfr.config import save_result  # noqa: E402
from mfr.data.images import ImagePack  # noqa: E402

CSV = OUT / "review_200.csv"
CHOICES = {"catalogue": "Catalogue is right", "model": "Model is right", "both": "Both are fair", "neither": "Neither"}
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Label review</title>
<style>:root{color-scheme:light dark}body{font:17px/1.5 system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem;display:flex;gap:2rem;flex-wrap:wrap}
img{height:26rem;background:#fff}button{font:inherit;display:block;width:100%;margin:.4rem 0;padding:.5rem 1rem;text-align:left}b{font-size:1.15em}</style>
<div><img id="i" alt="Product photo"></div><div style="flex:1;min-width:18rem"><p id="n"></p><p id="q"></p><div id="c"></div>
<p>Keys 1 to 4 choose. Backspace goes back.</p></div><script>
let k=0,rows=[];const C=__CHOICES__;const $=i=>document.getElementById(i);
async function load(){rows=await(await fetch("rows")).json();k=rows.findIndex(r=>!r.verdict);if(k<0)k=rows.length;show()}
function line(l,v){const p=document.createElement("p"),b=document.createElement("b");p.append(l+": ");b.textContent=v;p.append(b);return p}
function show(){$("n").textContent=`${Math.min(k+1,rows.length)} of ${rows.length}`;if(k>=rows.length){$("q").textContent="All done. Now run: python scripts/review_app.py --summary";$("c").replaceChildren();return}
const r=rows[k];$("i").src="photo/"+r.article_id;$("q").replaceChildren(line("Field",r.field.replace("_"," ")),line("Catalogue",r.catalogue),line("Model",r.model));
$("c").replaceChildren(...Object.entries(C).map(([v,t],i)=>{const b=document.createElement("button");b.textContent=`${i+1}. ${t}`;b.onclick=()=>pick(v);return b}))}
async function pick(v){const r=await fetch(`verdict/${k}/${v}`,{method:"POST"});if(r.ok){rows[k].verdict=v;k++;show()}}
onkeydown=e=>{const v=Object.keys(C)[e.key-1];if(v&&k<rows.length)pick(v);if(e.key=="Backspace"&&k>0){k--;show()}};load()</script></html>"""


def read() -> pl.DataFrame:
    return pl.read_csv(CSV, schema_overrides={"verdict": pl.String, "note": pl.String}).with_columns(
        pl.col("verdict", "note").fill_null(""))


def summary() -> None:
    d = read().filter(pl.col("verdict") != "")
    out = {"reviewed": d.height, "overall": dict(d["verdict"].value_counts().iter_rows()),
           "by_field": {f[0]: dict(g["verdict"].value_counts().iter_rows()) for f, g in d.group_by("field")}}
    print(save_result("attribute_review", out).read_text())


def serve() -> None:
    import json

    import uvicorn
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.responses import HTMLResponse

    app, photos = FastAPI(), ImagePack()
    app.get("/", response_class=HTMLResponse)(lambda: PAGE.replace("__CHOICES__", json.dumps(CHOICES)))
    app.get("/rows")(lambda: read().to_dicts())

    @app.get("/photo/{article_id}")
    def photo(article_id: int):
        return Response(photos.raw(article_id), media_type="image/jpeg")

    @app.post("/verdict/{row}/{verdict}")
    def verdict(row: int, verdict: str):
        d = read()
        if verdict not in CHOICES or not 0 <= row < d.height:
            raise HTTPException(422)
        v = d["verdict"].to_list()
        v[row] = verdict
        tmp = CSV.with_suffix(".tmp")
        d.with_columns(pl.Series("verdict", v)).write_csv(tmp)
        tmp.replace(CSV)

    uvicorn.run(app, host="127.0.0.1", port=8600, log_level="warning")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--summary", action="store_true")
    summary() if p.parse_args().summary else serve()

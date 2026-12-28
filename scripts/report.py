"""Build results/TABLES.md from the JSON files in results/. Nothing is typed by hand: a missing run shows as "not run".

Usage: python scripts/report.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def get(name: str) -> dict | None:
    f = R / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def ci(m: dict | None, scale: float = 1, d: int = 4) -> str:
    if not m:
        return "not run"
    return f"{m['mean'] * scale:.{d}f} [{m['lo'] * scale:.{d}f}, {m['hi'] * scale:.{d}f}]"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]])


RETRIEVAL = [("full", "Full model"), ("no_image", "Without images"), ("no_text", "Without text"),
             ("no_meta", "Without catalogue fields"), ("no_history", "Without purchase history"),
             ("no_id", "Without product IDs"), ("no_logq", "Without popularity correction"),
             ("no_id_dropout", "Without random ID dropout"),
             ("no_catalogue", "No text, no catalogue fields"), ("extracted", "No text, attributes read from photos")]
RANKING = [("baseline", "LightGBM, heuristic candidates"), ("tower_gbm", "Same LightGBM features, two-tower + own products"),
           ("tower_sim", "plus image, text and tower similarity"), ("full", "plus sequence transformer (full ranker)"),
           ("tower_only", "Full ranker without guaranteed own products")]


def retrieval() -> str:
    rows = []
    for key, label in RETRIEVAL:
        m = (get(f"retrieval_{key}_test") or {}).get("metrics", {})
        rows.append([label, *(ci(m.get(k)) for k in ("recall100", "recall500", "new_item_recall100", "new_item_recall500"))])
    return table(["Retrieval, final week", "Recall@100", "Recall@500", "New items recall@100", "New items recall@500"], rows)


def ranking() -> str:
    rows, base = [], get("ranking_baseline_test") or {}
    for key, label in (("popular", "Most popular last week"), ("repurchase", "Repurchase, then popular")):
        m = base.get(key, {})
        cat = m.get("catalog", {})
        rows.append([label, ci(m.get("map12"), d=5), ci(m.get("ndcg12"), d=5), f"{cat['coverage']:.1%}" if cat else "not run"])
    alone = (get("ranking_paired") or {}).get("test", {}).get("alone", {})
    for key, label in (("two_tower_order", "Two-tower score alone"), ("sequence_order", "Sequence transformer alone")):
        m = alone.get(key, {})
        rows.append([label, ci(m.get("map12"), d=5), ci(m.get("ndcg12"), d=5), ""])
    for key, label in RANKING:
        m = (get(f"ranking_{key}_test") or {}).get("metrics", {})
        cat = m.get("catalog", {})
        rows.append([label, ci(m.get("map12"), d=5), ci(m.get("ndcg12"), d=5), f"{cat['coverage']:.1%}" if cat else "not run"])
    return table(["Ranking, final week", "MAP@12", "NDCG@12", "Catalogue shown"], rows)


RERANKERS = [("none", "No reranker"), ("zeroshot", "Language model, not tuned"), ("lora", "Tuned (QLoRA), shown the ranker's order"),
             ("lora_hidden", "Tuned (QLoRA), ranker's order hidden"),
             ("student", "Small model distilled from the first tuned model"),
             ("student_hidden", "Small model distilled from the second (order hidden)"), ("student_labels_only", "Same small model, purchases only")]


def reranking() -> str:
    d = get("reranker_comparison") or {}
    everyone, rows = d.get("all_test_customers", {}), []
    for key, label in RERANKERS:
        v = d.get("versions", {}).get(key)
        if not v:
            rows.append([label] + ["not run"] * 6)
            continue
        full = everyone.get(f"{key} - none", {}).get("map12")
        rows.append([label, ci(v["map12"]), ci(v.get("alone", v)["map12"]), f"{v['blend_weight']:.1f}",
                     ci(full["lift"], 100, 1) + "%" if full else "", f"{v['latency_ms']['p95']:,.1f}", f"${v['usd_per_1k_requests']:.4f}"])
    head = [f"Reranker, {d.get('versions', {}).get('none', {}).get('customers', 0):,} test customers", "MAP@12", "MAP@12 without the ranker's score",
            "Weight chosen on validation", "MAP@12 change, all test customers", "p95 ms, one request", "Cost per 1,000 requests"]
    return (table(head, rows) + f"\n\nCost assumes a cloud GPU at ${d.get('gpu_usd_per_hour_assumed', 0)} per hour, fully used. "
            "Latency was measured on the 4 GB laptop GPU.")


EXTRACTORS = [("zeroshot", "Vision-language model, not tuned"), ("tuned", "Vision-language model, tuned (LoRA)"),
              ("clip_zeroshot", "CLIP, not tuned"), ("clip_linear_probe", "Linear classifier on CLIP photo vectors")]


def attributes() -> str:
    d, rows = get("attributes") or {}, []
    for key, label in EXTRACTORS:
        m = d.get("models", {}).get(key)
        if not m:
            rows.append([label] + ["not run"] * 5)
            continue
        rows.append([label, *(ci(m["fields"][f]["accuracy"], d=3) for f in ("color", "pattern", "garment_type")),
                     f"{m['mean_macro_f1']:.3f}", f"{m['invalid_rate_free']:.1%}" if "invalid_rate_free" in m else ""])
    return table([f"Attributes from photos, {d.get('test_photos', 0):,} test photos", "Colour accuracy", "Pattern accuracy",
                  "Garment type accuracy", "Mean macro F1", "Invalid JSON without the schema"], rows)


def review() -> str:
    d = get("attribute_review")
    if not d:
        return "Hand review of disagreements with the catalogue: not run."
    names = (("model", "The model"), ("catalogue", "The catalogue"), ("both", "Both are fair"), ("neither", "Neither"))
    groups = [d["by_field"][f] for f in ("color", "pattern", "garment_type")] + [d["overall"]]
    return table([f"Hand review, {d['reviewed']} disagreements: who was right?", "Colour", "Pattern", "Garment type", "All"],
                 [[label, *(str(g.get(key, 0)) for g in groups)] for key, label in names])


def kernel() -> str:
    d = get("topk_kernel") or {}
    eng = d.get("engines", {})
    rows = [[n] + [f"{eng[e][n]['qps']:,.0f} ({eng[e][n]['memory_mb']:,.0f} MB)" if e in eng else "not run" for e in ("torch", "faiss", "cuda")]
            for n in eng.get("cuda", {})] or [["not run"] * 4]
    return table(["Exact top-500 search, customers per batch", "PyTorch, customers/s (GPU memory)", "FAISS", "This project's CUDA kernel"], rows)


def serving() -> str:
    rows = []
    for name, label in (("load_test", "as served"), ("load_test_rerank", "with the reranker forced on")):
        d = get(name)
        if not d:
            rows.append([label] + ["not run"] * 4)
            continue
        rows += [[label, str(r["concurrency"]), f"{r['requests_per_s']:.1f}", f"{r['p50_ms']:.0f}", f"{r['p95_ms']:.0f}"] for r in d["runs"]]
    return (table(["API", "Requests in flight", "Requests/s", "p50 ms", "p95 ms"], rows)
            + "\n\nTarget, set before testing: p95 at or below 100 ms at 20 requests per second.")


def weekly() -> str:
    d = get("weekly_retrain") or {}
    rows = [[w["week"], f"{w['metrics']['overall_champion']:.4f}", f"{w['metrics']['overall_challenger']:.4f}",
             f"{w['metrics']['new_products_champion']:.4f}", f"{w['metrics']['new_products_challenger']:.4f}",
             "promoted" if w["promoted"] else "kept the old model: " + "; ".join(w["reasons"])] for w in d.get("weeks", [])]
    return table(["Week starting", "Recall@100, current model", "Recall@100, retrained", "New items, current", "New items, retrained", "Decision"],
                 rows or [["not run"] * 6])


def main() -> None:
    text = ("Square brackets are 95% confidence intervals from resampling customers. "
            "New items had fewer than 5 purchases before the test week.\n\n" + retrieval() + "\n\n" + ranking() + "\n\n" + reranking() + "\n\n" + "\n\n".join(f() for f in (attributes, review, kernel, serving, weekly)) + "\n")
    (R / "TABLES.md").write_text(text, encoding="utf8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()

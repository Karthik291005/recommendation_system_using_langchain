"""Command-line entry point.

    python main.py build                                   # run the LCEL pipeline (cached afterwards)
    python main.py search --name "shen"                    # find researcher ids
    python main.py recommend --author "Xuemin Shen" -k 10
    python main.py recommend-new --name "Jane Doe" --interests "federated learning, edge computing"
    python main.py explain --author "A" --other "B"        # why would these two work together?
    python main.py topic --query "graph neural networks"   # semantic researcher / paper retrieval (RAG: also for
                                                           # words that are not in the dataset)
    python main.py evaluate --cutoff 2021                  # temporal-split evaluation
    python main.py graph                                   # print the LCEL graph as Mermaid

Optional LLM features (need a LangChain chat model, e.g. `pip install langchain-anthropic` + ANTHROPIC_API_KEY):
    --llm                       LLM-polished explanations (prompt | llm | parser, template fallback)
    --model "openai:gpt-4o"     any `init_chat_model` string (default: $COLLAB_LLM or config)
"""
import argparse
import json
import logging
import os

import pandas as pd

from collab_lc import CollabPipeline, Config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "search", "recommend", "recommend-new", "explain",
                                        "topic", "evaluate", "graph"])
    ap.add_argument("--data", default=None, help="path to the dataset CSV")
    ap.add_argument("--author", help="researcher name or OpenAlex id (A...)")
    ap.add_argument("--other", help="second researcher (explain)")
    ap.add_argument("--name", help="text to search for in researcher names / name of a new researcher")
    ap.add_argument("--interests", help="domains / keywords / abstracts of a researcher NOT in the dataset")
    ap.add_argument("--interests-file", help="text file with abstracts or keywords")
    ap.add_argument("--query", help="free text for `topic`")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--cutoff", type=int, default=None, help="only use papers <= this year")
    ap.add_argument("--backend", choices=["tfidf_lsa", "huggingface"], default=None)
    ap.add_argument("--sample", type=int, default=None, help="dev shortcut: random subset of N papers")
    ap.add_argument("--llm", action="store_true", help="LLM-polished explanations")
    ap.add_argument("--model", default=None, help="chat model, e.g. anthropic:claude-sonnet-5-5")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = Config(cutoff_year=a.cutoff if a.command != "evaluate" else None, sample_papers=a.sample)
    if a.data:
        cfg.data_path = a.data
    if a.backend:
        cfg.embedding_backend = a.backend
    if a.model:
        cfg.llm_model = a.model
        os.environ["COLLAB_LLM"] = a.model
    cfg.use_llm_explanations = a.llm

    if a.command == "evaluate":
        from evaluation import run_evaluation
        run_evaluation(cfg, cutoff=a.cutoff or 2021)
        return

    pipe = CollabPipeline(cfg)
    if a.command == "graph":
        print(pipe.build_graph().get_graph().draw_mermaid())
        return

    pipe.build(use_cache=not a.no_cache)
    pd.set_option("display.width", 220, "display.max_colwidth", 50)

    if a.command == "build":
        print(json.dumps(pipe.state["data_summary"], indent=2))
        print("Stage timings (s):", pipe.timings)

    elif a.command == "search":
        print(pipe.search_authors(a.name or a.author or "").to_string(index=False))

    elif a.command == "topic":
        q = a.query or a.interests or ""
        hits = pipe.find_researchers_by_topic(q, a.k)
        rag = pipe.last_rag_info
        if rag and rag["coverage"] != "direct":
            print(f"[RAG | coverage: {rag['coverage']}] {rag['note']}\n")
        if not hits:
            print("No related research area found.")
            return
        print("Researchers:")
        print(pd.DataFrame(hits).to_string(index=False))
        print("\nPapers:")
        pipe.paper_retriever.k = min(a.k, 8)
        for d in pipe.paper_retriever.invoke(q):
            print(f"  [{d.metadata['year']}] {d.metadata['title']}  ({d.metadata['venue']})")

    elif a.command == "recommend-new":
        text = a.interests or (open(a.interests_file, encoding="utf-8").read() if a.interests_file else "")
        if not a.name or not text:
            ap.error("--name and --interests (or --interests-file) are required")
        rec = pipe.recommend_new(a.name, text, k=a.k)
        info = pipe.last_cold_info
        print(json.dumps({k: v for k, v in info.items() if k not in ("facts", "rag")}, indent=2))
        rag = info.get("rag")
        if rag and rag["coverage"] != "direct":
            print(f"\n[RAG | coverage: {rag['coverage']}] {rag['note']}")
            if rag["expansion_terms"]:
                print("  mapped to dataset terms:", ", ".join(rag["expansion_terms"]))
            for p in rag["retrieved"][:3]:
                print(f"  grounded by: {p['title']} ({p['year']})")
            print()
        if info["name_in_dataset"]:
            print(f"NOTE: '{a.name}' already exists in the dataset; they were excluded from the results. "
                  f"Use `recommend --author` to use their real publication history.")
        if rec.empty:
            print(info.get("message") or "No candidates found.")
            return
        print(rec[["rank", "name", "affiliation", "score", "relative_weight", "semantic_sim",
                   "trend_alignment", "feasibility"]].round(3).to_string(index=False))
        print()
        for _, r in rec.iterrows():
            print(f"#{int(r['rank'])} {r['explanation']}\n")
        os.makedirs(cfg.out_dir, exist_ok=True)
        slug = "".join(ch if ch.isalnum() else "_" for ch in a.name.lower())
        rec.to_csv(os.path.join(cfg.out_dir, f"coldstart_{slug}.csv"), index=False)

    elif a.command == "recommend":
        if not a.author:
            ap.error("--author is required")
        print(json.dumps(pipe.profile(a.author), indent=2, default=str))
        rec = pipe.recommend(a.author, k=a.k)
        print(rec[["rank", "name", "affiliation", "score", "semantic_sim", "network_proximity",
                   "trend_alignment", "complementarity", "feasibility"]].round(3).to_string(index=False))
        print()
        for _, r in rec.iterrows():
            print(f"#{int(r['rank'])} {r['explanation']}\n")
        os.makedirs(cfg.out_dir, exist_ok=True)
        aid = rec["query_author_id"].iat[0]
        rec.to_csv(os.path.join(cfg.out_dir, f"recommendations_{aid}.csv"), index=False)
        with open(os.path.join(cfg.out_dir, f"explanations_{aid}.json"), "w", encoding="utf-8") as f:
            json.dump(pipe.last_facts, f, indent=2, ensure_ascii=False, default=str)

    elif a.command == "explain":
        if not (a.author and a.other):
            ap.error("--author and --other are required")
        out = pipe.explain_pair(a.author, a.other)
        print(out["explanation"])
        print(json.dumps(out["facts"], indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

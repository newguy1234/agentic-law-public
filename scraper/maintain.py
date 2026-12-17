"""Corpus maintenance: drop off-topic papers and (re)tag papers.

    .venv\\Scripts\\python.exe -m scraper.maintain clean --db submission/papers.db
    .venv\\Scripts\\python.exe -m scraper.maintain tag   --db data/prompt_corpus.db
"""

import argparse
import sys

from build_corpus import ACCEL, AI, DONES, FUSION, LLM, P
from submission.paperdb import PaperDB, _unz
from submission.tagging import Tagger

# Vocabulary a paper's title+abstract must contain, by topic (prefix before "/").
TOPIC_VOCAB = {
    "ifmif-dones": FUSION + ACCEL,
    "peft": LLM + ["parameter-efficient", "parameter efficient", "lora", "low-rank adaptation", "adapter", "peft"],
    "prompting": LLM + P,
    "knowledge-graph": LLM + ["knowledge graph"],
    "knowledge-fusion": LLM + ["knowledge fusion", "knowledge editing", "model merging"],
    "fuzzy": LLM + ["fuzzy", "uncertainty quantification"],
    "rag": LLM + ["retrieval", "question answering"],
    "domain-qa": LLM + ["question answering"],
    "llm-eval": LLM,
}
DEFAULT_VOCAB = LLM


def clean(db: PaperDB, dry_run: bool = False) -> int:
    drop = []
    for source, topic, title, abs_z in db.conn.execute("SELECT source, topic, title, abstract_z FROM papers"):
        topic = topic or ""
        if topic.startswith("oa/"):  # OpenAlex topics: oa/<area>
            area = topic.split("/", 1)[1]
            vocab = AI if area.startswith("ai-") else DONES if area != "diagnostics" else ACCEL + ["beam"]
        else:
            vocab = TOPIC_VOCAB.get(topic.split("/")[0], DEFAULT_VOCAB)
        if not any(term in f"{title} {_unz(abs_z)}".lower() for term in vocab):
            drop.append((source, title))
    for source, title in drop:
        print(f"  drop: {title[:90]}")
        if not dry_run:
            db.delete_paper(source)
    if drop and not dry_run:
        db.vacuum()
    return len(drop)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["clean", "tag", "retag", "terms"])
    parser.add_argument("--db", default="submission/papers.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    db = PaperDB(args.db)
    if args.action == "terms":
        from submission.terms import mine_terms
        print(f"mined {mine_terms(db)} term relations into {args.db}")
        return
    if args.action == "clean":
        print(f"{'would drop' if args.dry_run else 'dropped'} {clean(db, args.dry_run)} off-topic papers -> {db.stats()}")
    else:
        n = Tagger(db).tag_all(only_missing=args.action == "tag")
        print(f"tagged {n} papers in {args.db}")


if __name__ == "__main__":
    main()

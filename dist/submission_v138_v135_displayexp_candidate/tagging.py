"""Offline paper tagging: topic tags from a domain taxonomy plus extracted keyphrases.

Runs with only the bundled MiniLM embedding model (no LLM, no network), so it is cheap enough to
tag the challenge's corpus_dir at evaluation time as well as the shipped knowledge base.
  * topic tags  - the taxonomy entries whose description is closest to the paper's mean vector
  * keyphrases  - KeyBERT-style: candidate n-grams / acronyms from the title and opening text,
                  ranked by similarity to the paper and diversified with maximal marginal relevance
Tags form the top level of the coarse-to-fine (RAPTOR-lite) hierarchy: tag -> paper -> chunk.
"""

import re
from collections import Counter

import numpy as np

TAXONOMY = {
    # ---- IFMIF-DONES / fusion neutron sources ----
    "ifmif-dones": "IFMIF-DONES fusion materials irradiation facility neutron source in Granada, IFMIF/EVEDA project",
    "accelerator": "high-intensity deuteron linear accelerator, RFQ, superconducting linac, injector, LIPAc prototype",
    "beam-dynamics": "beam dynamics, space charge, emittance, halo, beam losses, beam transport and diagnostics",
    "lithium-target": "liquid lithium target loop, lithium jet, free surface flow, target backplate, purification",
    "neutronics": "neutronics calculations, neutron flux, spectra, Monte Carlo transport, MCNP, shielding, activation",
    "materials-irradiation": "irradiation of structural materials, radiation damage, dpa, helium production, steels",
    "test-modules": "test cell, high flux test module, specimens, irradiation modules and complementary experiments",
    "fusion-reactor": "DEMO fusion power plant, tokamak, breeding blanket, plasma facing components, ITER",
    "nuclear-data": "nuclear cross sections, nuclear data libraries, deuteron-lithium reactions, validation",
    "isotope-production": "medical radioisotope production with neutrons or deuterons",
    "rf-systems": "radio-frequency power systems, cavities, cryomodules, superconducting resonators",
    "facility-engineering": "facility design, safety, remote handling, buildings, cooling, engineering integration",
    # ---- AI research ----
    "llm": "large language models, transformers, pretraining, scaling",
    "peft": "parameter-efficient fine-tuning, LoRA, adapters, prefix tuning, prompt tuning",
    "prompting": "prompt engineering, prompt design, in-context learning, few-shot prompting",
    "prompt-optimization": "automatic prompt optimization, evolutionary or genetic prompt search, LLM as optimizer",
    "reasoning": "chain-of-thought reasoning, self-consistency, multi-step reasoning, verification",
    "rag": "retrieval-augmented generation, dense retrieval, BM25, reranking, retrieval for question answering",
    "search-agents": "agentic search, tool use, ReAct agents, reinforcement learning for search and retrieval",
    "knowledge-graph": "knowledge graphs, graph retrieval, entity linking, GraphRAG",
    "knowledge-editing": "knowledge editing, knowledge fusion, model merging, continual learning",
    "uncertainty": "fuzzy logic, fuzzy modelling, uncertainty quantification, calibration, confidence",
    "hallucination": "hallucination, factuality, faithfulness, grounding of generated answers",
    "evaluation": "benchmarks, evaluation metrics, LLM-as-a-judge, question answering datasets",
    "efficiency": "quantization, model compression, efficient inference, small language models",
    "domain-adaptation": "domain adaptation and domain-specific LLMs for science and engineering",
}

STOPWORDS = set("""a an the and or of for in on to with by from at as is are was were be been being this that these
those it its we our their which using use used based via into than then also such can may new study paper results
approach method methods model models analysis data two one three both between within over under more most high low
show shows shown first second et al fig figure table section""".split())

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-]+|\d+(?:\.\d+)?")


def _candidates(title: str, text: str, max_n: int = 3) -> list[str]:
    words = _TOKEN.findall(f"{title}. {title}. {text}")
    counts = Counter()
    for n in range(1, max_n + 1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if gram[0].lower() in STOPWORDS or gram[-1].lower() in STOPWORDS or any(w.isdigit() for w in gram):
                continue
            if n == 1 and (len(gram[0]) < 4 and not gram[0].isupper()):
                continue
            counts[" ".join(gram)] += 1
    title_words = {w.lower() for w in _TOKEN.findall(title)}
    cands = [c for c, k in counts.items()
             if k >= 2 or all(w.lower() in title_words for w in c.split())]
    return sorted(cands, key=lambda c: -counts[c])[:150]


def _acronyms(text: str) -> list[str]:
    counts = Counter(re.findall(r"\b[A-Z][A-Z0-9\-]{1,9}\b", text))
    return [a for a, k in counts.most_common(8) if k >= 3 and not a.isdigit() and len(a) >= 3]


def _mmr(doc_vec, cand_vecs, cands, k=6, diversity=0.5):
    sims = cand_vecs @ doc_vec
    chosen = [int(np.argmax(sims))]
    while len(chosen) < min(k, len(cands)):
        redundancy = (cand_vecs @ cand_vecs[chosen].T).max(axis=1)
        mmr = (1 - diversity) * sims - diversity * redundancy
        mmr[chosen] = -np.inf
        chosen.append(int(np.argmax(mmr)))
    return [cands[i] for i in chosen]


class Tagger:
    def __init__(self, db):
        self.db = db
        self.tag_names = list(TAXONOMY)
        self.tag_vecs = db.embed([f"{k}: {v}" for k, v in TAXONOMY.items()])

    def tags_for(self, paper_id: int, doc_vec: np.ndarray, title: str, text: str) -> list[str]:
        sims = self.tag_vecs @ doc_vec
        order = np.argsort(-sims)
        topics = [self.tag_names[i] for i in order[:4] if sims[i] >= max(0.3, sims[order[0]] - 0.06)]
        # the facility tag is reserved for papers that actually name the facility or its prototypes
        if not re.search(r"ifmif|dones|lipac|eveda", f"{title} {text}", re.IGNORECASE):
            topics = [t for t in topics if t != "ifmif-dones"]
        elif "ifmif-dones" not in topics:
            topics.insert(0, "ifmif-dones")
        topics = topics[:3]
        cands = _candidates(title, text)
        keyphrases = _mmr(doc_vec, self.db.embed(cands), cands) if cands else []
        keyphrases = [k.lower() for k in keyphrases]
        acronyms = [a for a in _acronyms(text) if a.lower() not in keyphrases][:4]
        return list(dict.fromkeys(topics + keyphrases + acronyms))

    def tag_paper(self, paper_id: int) -> list[str]:
        """Compute a paper's tags and save them in the DB (committed immediately)."""
        import zlib
        vec = self.db.paper_vector(paper_id)
        if vec is None:
            return []
        title = self.db.conn.execute("SELECT title FROM papers WHERE id = ?", (paper_id,)).fetchone()[0] or ""
        rows = self.db.conn.execute(
            "SELECT text_z FROM chunks WHERE paper_id = ? AND kind = 'text' ORDER BY position LIMIT 4", (paper_id,))
        text = " ".join(zlib.decompress(r[0]).decode("utf-8") for r in rows)
        tags = self.tags_for(paper_id, vec, title, text)
        self.db.set_tags(paper_id, tags)
        return tags

    def tag_all(self, only_missing: bool = True, verbose: bool = False) -> int:
        """Tag every (untagged) paper in the DB and save the tags. Returns how many papers were tagged."""
        where = "WHERE tags IS NULL OR tags = ''" if only_missing else ""
        papers = self.db.conn.execute(f"SELECT id, title FROM papers {where}").fetchall()
        for n, (pid, title) in enumerate(papers, 1):
            tags = self.tag_paper(pid)
            if verbose or n % 50 == 0:
                print(f"  [{n}/{len(papers)}] {(title or '')[:60]!r}: {', '.join(tags)}")
        return len(papers)

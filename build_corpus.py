"""Build the compressed paper DB for the IEEE-CIS Domain-Specific QA challenge.

Searches arXiv for both challenge domains, downloads each paper into memory, vectorises it
into submission/papers.db and discards the download. No PDFs are written to disk.

    .venv\\Scripts\\python.exe build_corpus.py               # build / resume
    .venv\\Scripts\\python.exe build_corpus.py --max-mb 300  # change the size cap
"""

import argparse
import sys
from pathlib import Path

from scraper.arxiv import search
from scraper.db import DEFAULT_DB_PATH, EMBEDDING_MODEL, LOCAL_MODEL_DIR, PaperDB
from scraper.pipeline import _claude_client, ingest_paper

# (topic, arXiv search_query, max results, required terms).
# arXiv's API mis-parses parenthesised OR groups, so queries are simple ANDs. A paper is only kept if
# its title/abstract contains at least one required term, which filters out loose keyword matches.
# Broad on purpose: QA questions can hit any sub-area of either domain.
# Specific phrases only: bare "fusion" also matches group theory / category theory papers, and bare
# "transformer" or "fine-tun" also matches computer-vision papers.
FUSION = ["ifmif", "dones", "lipac", "eveda", "fusion reactor", "fusion power", "fusion energy", "fusion material",
          "fusion neutron", "fusion plasma", "fusion facilit", "fusion device", "fusion technolog", "tokamak",
          "stellarator", "deuteron", "neutron source", "neutron irradiation", "irradiation damage", "breeding blanket",
          "fusion demonstration", "liquid lithium", "neutron transport", "plasma-facing", "plasma facing"]
ACCEL = ["linac", "accelerator", "rfq", "deuteron", "proton beam", "beam dynamics", "spallation", "cyclotron"]
LLM = ["language model", "llm", "large language", "retrieval-augmented", "retrieval augmented", "chatgpt", "gpt-"]
QUERIES = [
    # ---- Domain 1: IFMIF-DONES and the fusion materials / neutron-source context ----
    ("ifmif-dones", 'all:IFMIF', 100, ["ifmif"]),
    ("ifmif-dones", 'all:DONES AND all:fusion', 60, ["dones"]),
    ("ifmif-dones", 'all:DONES AND all:neutron', 60, ["dones"]),
    ("ifmif-dones", 'all:LIPAc', 30, ["lipac", "ifmif"]),
    ("ifmif-dones", 'all:EVEDA', 30, ["eveda", "ifmif"]),
    ("ifmif-dones", 'all:"fusion materials" AND all:irradiation', 60, FUSION),
    ("ifmif-dones", 'all:"fusion neutron source"', 40, FUSION),
    ("ifmif-dones", 'all:"lithium target" AND all:neutron', 40, ["lithium"]),
    ("ifmif-dones", 'all:"liquid lithium" AND all:fusion', 30, ["lithium"]),
    ("ifmif-dones", 'all:deuteron AND all:linac', 40, ["deuteron"]),
    ("ifmif-dones", 'all:"radio frequency quadrupole" AND all:deuteron', 25, ["deuteron", "rfq"]),
    ("ifmif-dones", 'all:"superconducting linac" AND all:"high power"', 25, ACCEL),
    ("ifmif-dones", 'all:DEMO AND all:fusion AND all:materials', 40, FUSION),
    ("ifmif-dones", 'all:"displacements per atom" AND all:fusion', 30, FUSION),
    ("ifmif-dones", 'all:"helium production" AND all:neutron AND all:materials', 25, FUSION + ACCEL),
    ("ifmif-dones", 'all:"beam dynamics" AND all:"space charge" AND all:linac', 30, ACCEL),
    ("ifmif-dones", 'all:"accelerator-driven" AND all:"neutron source"', 30, FUSION + ACCEL),
    ("ifmif-dones", 'all:neutronics AND all:fusion', 30, FUSION),
    ("ifmif-dones", 'all:"high flux test module"', 20, ["test module", "ifmif", "dones"]),
    ("ifmif-dones", 'all:"beam loss" AND all:"high intensity" AND all:linac', 25, ACCEL),
    ("ifmif-dones", 'all:"radiation damage" AND all:fusion AND all:steel', 30, FUSION),
    # ---- Domain 2: AI research literature and the challenge's research directions ----
    ("peft", 'all:"parameter-efficient fine-tuning"', 60, LLM),
    ("peft", 'ti:LoRA AND all:"language model"', 40, LLM),
    ("peft", 'ti:"low-rank adaptation"', 30, LLM),
    ("peft", 'all:adapter AND all:"fine-tuning" AND all:"language model"', 30, LLM),
    ("peft", 'all:"prefix tuning"', 20, LLM),
    ("peft", 'all:"prompt tuning" AND all:"language model"', 20, LLM),
    ("peft", 'all:"instruction tuning" AND all:"small language model"', 25, LLM),
    ("prompting", 'all:"prompt engineering" AND all:"language model"', 50, LLM),
    ("prompting", 'all:"chain-of-thought" AND all:prompting', 40, LLM),
    ("prompting", 'all:"in-context learning" AND all:"large language model"', 30, LLM),
    ("knowledge-graph", 'all:"knowledge graph" AND all:"large language model"', 60, LLM),
    ("knowledge-graph", 'all:GraphRAG', 30, LLM + ["graph"]),
    ("knowledge-graph", 'all:"knowledge graph" AND all:"question answering" AND all:"language model"', 30, LLM),
    ("knowledge-fusion", 'all:"knowledge fusion" AND all:"language model"', 50, LLM),
    ("knowledge-fusion", 'all:"knowledge editing" AND all:"language model"', 30, LLM),
    ("knowledge-fusion", 'all:"continual learning" AND all:"large language model"', 30, LLM),
    ("fuzzy", 'all:fuzzy AND all:"language model"', 50, ["fuzzy"]),
    ("fuzzy", 'all:"uncertainty quantification" AND all:"large language model"', 40, LLM),
    ("fuzzy", 'all:"fuzzy logic" AND all:"knowledge representation"', 25, ["fuzzy"]),
    ("rag", 'all:"retrieval-augmented generation" AND all:"domain-specific"', 60, LLM),
    ("rag", 'all:"retrieval-augmented generation" AND all:scientific', 40, LLM),
    ("rag", 'all:"dense retrieval" AND all:"question answering"', 30, LLM),
    ("rag", 'all:BM25 AND all:"dense retrieval"', 25, LLM),
    ("rag", 'all:reranking AND all:"retrieval-augmented"', 25, LLM),
    ("domain-qa", 'all:"domain-specific question answering"', 40, LLM),
    ("domain-qa", 'all:"domain adaptation" AND all:"large language model"', 40, LLM),
    ("domain-qa", 'all:"scientific question answering"', 30, LLM),
    ("domain-qa", 'all:hallucination AND all:"large language model" AND all:factual', 30, LLM),
    ("domain-qa", 'all:"small language model" AND all:"question answering"', 30, LLM),
    ("llm-eval", 'all:"LLM-as-a-judge"', 20, LLM),
    ("llm-eval", 'all:quantization AND all:"large language model" AND all:inference', 25, LLM),
]


# Separate corpus the prompt optimiser reads: how to build / optimise prompts (not shipped; may exceed 1 GB).
P = ["prompt", "instruction"]
PROMPT_QUERIES = [(f"prompting/{name}", query, limit, req) for name, query, limit, req in [
    ("auto-opt", 'all:"automatic prompt optimization"', 100, P),
    ("auto-opt", 'all:"prompt optimization" AND all:"large language model"', 100, P),
    ("auto-opt", 'all:"automatic prompt engineer"', 40, P),
    ("auto-opt", 'all:"discrete prompt" AND all:optimization', 40, P),
    ("auto-opt", 'all:"instruction induction"', 30, P),
    ("evolutionary", 'all:evolutionary AND all:prompt AND all:"language model"', 80, P),
    ("evolutionary", 'all:"genetic algorithm" AND all:prompt', 60, P),
    ("evolutionary", 'all:EvoPrompt', 30, P),
    ("evolutionary", 'all:Promptbreeder', 20, P),
    ("evolutionary", 'all:"hyper-heuristic" AND all:"language model"', 40, ["heuristic", "llm", "language model"]),
    ("evolutionary", 'all:"LLM" AND all:"evolutionary computation"', 50, ["llm", "language model"]),
    ("optimizer-llm", 'all:"large language models as optimizers"', 30, ["optimi"]),
    ("optimizer-llm", 'all:"textual gradients"', 30, ["gradient", "prompt"]),
    ("optimizer-llm", 'all:DSPy', 30, ["prompt", "pipeline", "language model"]),
    ("optimizer-llm", 'all:"reflective prompt evolution"', 20, P),
    ("optimizer-llm", 'all:"meta-prompting"', 30, P),
    ("techniques", 'all:"prompt engineering" AND all:survey', 60, P),
    ("techniques", 'all:"chain-of-thought" AND all:prompting', 60, P),
    ("techniques", 'all:"self-consistency" AND all:reasoning', 30, ["language model", "llm", "reasoning"]),
    ("techniques", 'all:"self-refine" AND all:"language model"', 30, ["language model", "llm"]),
    ("techniques", 'all:"chain-of-verification"', 20, ["verification"]),
    ("techniques", 'all:"few-shot" AND all:"prompt" AND all:"example selection"', 30, P),
    ("techniques", 'all:"prompt compression"', 40, P),
    ("techniques", 'all:"system prompt" AND all:"language model"', 40, P),
    ("techniques", 'all:"prompt sensitivity" AND all:"language model"', 30, P),
    ("small-models", 'all:"small language models" AND all:prompting', 50, P),
    ("small-models", 'all:"instruction following" AND all:"small language model"', 30, P),
    ("tools-rag", 'all:ReAct AND all:"reasoning and acting"', 20, ["tool", "act", "reason"]),
    ("tools-rag", 'all:"tool learning" AND all:"large language model"', 40, ["tool"]),
    ("tools-rag", 'all:"function calling" AND all:"language model"', 30, ["tool", "function"]),
    ("tools-rag", 'all:"retrieval-augmented generation" AND all:prompt', 50, P),
    ("tools-rag", 'all:"query rewriting" AND all:retrieval', 30, ["query", "retriev"]),
    ("tools-rag", 'all:"context compression" AND all:"retrieval-augmented"', 30, ["context", "retriev"]),
    # partial-corpus / hierarchical / adaptive retrieval (RAPTOR, GraphRAG, Adaptive-RAG, Self-RAG, Agentic RAG)
    ("retrieval-design", 'ti:RAPTOR AND all:retrieval', 10, ["retriev"]),
    ("retrieval-design", 'all:"tree-organized retrieval" OR all:"hierarchical retrieval"', 30, ["retriev"]),
    ("retrieval-design", 'all:GraphRAG OR all:"graph-based retrieval-augmented"', 30, ["retriev", "graph"]),
    ("retrieval-design", 'all:"Adaptive-RAG" OR all:"adaptive retrieval"', 30, ["retriev"]),
    ("retrieval-design", 'all:"Self-RAG" OR all:"self-reflective retrieval"', 20, ["retriev"]),
    ("retrieval-design", 'all:"agentic retrieval-augmented generation"', 30, ["retriev", "agent"]),
    ("retrieval-design", 'all:"query routing" AND all:"language model"', 20, ["rout", "retriev"]),
    ("retrieval-design", 'all:REALM AND all:"retrieval-augmented language model"', 10, ["retriev"]),
    # RL-trained search agents (Search-R1, R1-Searcher, ReSearch, ZeroSearch, DeepResearcher, DCI ...)
    ("search-agents", 'all:"search agent" AND all:"reinforcement learning"', 50, ["search", "retriev"]),
    ("search-agents", 'all:Search-R1 OR all:R1-Searcher', 20, ["search"]),
    ("search-agents", 'all:"reinforcement learning" AND all:"retrieval-augmented" AND all:reasoning', 40, ["retriev", "search"]),
    ("search-agents", 'all:"deep research" AND all:agent AND all:"reinforcement learning"', 30, ["search", "research"]),
    ("search-agents", 'all:"agentic search"', 30, ["search"]),
    ("search-agents", 'all:"direct corpus interaction"', 10, ["corpus", "search"]),
    ("search-agents", 'all:"query reformulation" AND all:"reinforcement learning"', 20, ["query", "retriev"]),
]]

# Open-access full texts from the venues the challenge corpus draws on (JACoW, EUROfusion, IOP, MDPI,
# Frontiers, Springer/Elsevier/IEEE open copies, ACL, NeurIPS, JMLR, ...), found through OpenAlex.
# Facility-wide and field-wide topics: coverage of the domains, not of particular questions.
DONES = FUSION + ACCEL + ["lithium", "beam", "neutron", "irradiation"]
AI = LLM + ["learning", "neural", "explanation", "fuzzy", "transformer", "classification", "federated",
            "zero-shot", "generative", "reinforcement", "banach", "contrastive"]
OPENALEX_QUERIES = [(f"oa/{name}", query, limit, req) for name, query, limit, req in [
    ("ifmif-dones", "IFMIF-DONES", 120, DONES),
    ("ifmif-dones", "IFMIF-DONES lithium loop", 60, DONES),
    ("ifmif-dones", "IFMIF lithium target purification impurity control cold trap hot trap", 40, DONES),
    ("ifmif-dones", "IFMIF-DONES tritium beryllium-7 activation inventory", 40, DONES),
    ("ifmif-dones", "IFMIF-DONES heat removal system heat exchanger", 30, DONES),
    ("ifmif-dones", "IFMIF-DONES remote handling maintenance", 30, DONES),
    ("ifmif-dones", "IFMIF-DONES safety radiation protection dose rate", 40, DONES),
    ("ifmif-dones", "IFMIF-DONES buildings plant layout design", 30, DONES),
    ("ifmif-dones", "IFMIF-DONES test cell high flux test module", 40, DONES),
    ("ifmif-dones", "IFMIF-DONES neutronics shielding", 40, DONES),
    ("ifmif-dones", "IFMIF-DONES accelerator systems", 50, DONES),
    ("ifmif-dones", "IFMIF EVEDA engineering validation", 50, DONES),
    ("lipac", "LIPAc linear IFMIF prototype accelerator", 80, DONES),
    ("lipac", "LIPAc RFQ commissioning", 40, DONES),
    ("lipac", "LIPAc superconducting linac cryomodule", 40, DONES),
    ("lipac", "LIPAc beam diagnostics", 50, DONES),
    ("diagnostics", "optical transition radiation beam profile monitor hadron", 30, ACCEL + ["beam"]),
    ("diagnostics", "scintillation screen beam imaging high intensity", 30, ACCEL + ["beam"]),
    ("diagnostics", "beam induced fluorescence profile monitor", 30, ACCEL + ["beam"]),
    ("diagnostics", "interceptive non-interceptive beam diagnostics linac", 30, ACCEL + ["beam"]),
    ("fusion-materials", "fusion materials irradiation facility neutron source", 50, DONES),
    ("fusion-materials", "liquid lithium loop corrosion purification fusion", 30, DONES),
    ("fusion-materials", "EUROfusion early neutron source", 30, DONES),
    ("ai-xai", "evaluation metrics local linear explanations explainable AI", 40, AI),
    ("ai-xai", "counterfactual explanations immutable features", 40, AI),
    ("ai-fcm", "fuzzy cognitive maps", 60, AI),
    ("ai-fcm", "fuzzy cognitive maps convergence state space dynamics", 30, AI),
    ("ai-fcm", "fuzzy cognitive maps classification", 30, AI),
    ("ai-gpais", "general purpose artificial intelligence systems", 30, AI),
    ("ai-fl", "Byzantine robust aggregation federated learning", 50, AI),
    ("ai-ts", "positional encoding transformers time series forecasting", 40, AI),
    ("ai-search", "generative retrieval e-commerce search semantic ID tokenization", 30, AI),
    ("ai-zsl", "zero-shot learning generative diffusion visual semantic", 30, AI),
    ("ai-chess", "transformer chess search neuro-symbolic", 20, AI),
    ("ai-fairness", "text-to-image generative AI gender racial bias professions", 30, AI),
    ("ai-ssm", "selective state space models Mamba", 30, AI),
    ("ai-ssl", "contrastive self-supervised visual representation learning augmentation", 30, AI),
    ("ai-math", "lush spaces numerical index Banach spaces", 20, AI + ["space", "operator"]),
    ("ai-granada", "Andalusian research institute data science computational intelligence deep learning", 40, AI),
]]

# Expansion (x2 knowledge base): sub-areas NOT already covered above, so new papers widen coverage instead
# of repeating it; the near-duplicate filter (--dup-cos) additionally rejects close variants of kept papers.
EXPAND_QUERIES = [(f"x/{name}", query, limit, req) for name, query, limit, req in [
    # ---- fusion neutron sources, accelerators, materials, plant engineering ----
    ("dones", "IFMIF-DONES project status construction Granada", 60, DONES),
    ("dones", "IFMIF-DONES target system backplate bayonet", 40, DONES),
    ("dones", "IFMIF-DONES medium flux and complementary experiments", 40, DONES),
    ("dones", "IFMIF-DONES radioisotope production medical applications", 40, DONES),
    ("dones", "IFMIF-DONES control system instrumentation", 40, DONES),
    ("dones", "IFMIF-DONES licensing nuclear safety analysis", 40, DONES),
    ("dones", "IFMIF beam-target interaction footprint", 40, DONES),
    ("lithium", "lithium free surface flow stability jet experiment", 50, DONES),
    ("lithium", "liquid metal MHD fusion blanket", 50, DONES),
    ("lithium", "lithium loop nitrogen hydrogen impurity removal", 40, DONES),
    ("materials", "reduced activation ferritic martensitic steel EUROFER irradiation", 60, DONES),
    ("materials", "small specimen test technique fusion materials", 40, DONES),
    ("materials", "tungsten plasma facing materials neutron irradiation", 50, DONES),
    ("materials", "helium embrittlement transmutation fusion structural materials", 40, DONES),
    ("materials", "primary knock-on atom spectrum displacement cascade", 40, DONES),
    ("neutronics", "McDeLicious Monte Carlo neutron source d-Li", 30, DONES),
    ("neutronics", "nuclear data deuteron induced reactions activation cross sections", 50, DONES),
    ("neutronics", "shielding design fusion facility activation dose", 40, DONES),
    ("accel", "high power proton linac beam halo emittance growth", 50, ACCEL + ["beam"]),
    ("accel", "half-wave resonator superconducting cavity low beta", 40, ACCEL + ["beam", "cavity"]),
    ("accel", "RF power system solid state amplifier accelerator", 40, ACCEL + ["rf", "beam"]),
    ("accel", "beam position monitor bunch length measurement linac", 40, ACCEL + ["beam"]),
    ("accel", "machine protection system beam loss monitor", 40, ACCEL + ["beam"]),
    ("accel", "European Spallation Source linac commissioning", 40, ACCEL + ["beam"]),
    ("accel", "SPIRAL2 MYRRHA high intensity linac", 40, ACCEL + ["beam"]),
    ("fusion", "DEMO fusion power plant design EUROfusion", 50, DONES),
    ("fusion", "ITER test blanket module tritium breeding", 50, DONES),
    ("fusion", "fusion prototypic neutron source Fusion Prototypic Neutron Source FPNS", 30, DONES),
    ("fusion", "remote maintenance hot cell fusion facility", 40, DONES),
    ("fusion", "tritium handling permeation fusion", 40, DONES),
    # ---- AI research: areas adjacent to the challenge's AI papers, broader than the first build ----
    ("ai", "retrieval augmented generation evaluation benchmark faithfulness", 60, AI),
    ("ai", "long context language models lost in the middle", 40, AI),
    ("ai", "query expansion hypothetical document embeddings retrieval", 40, AI),
    ("ai", "embedding models sentence retrieval contrastive training", 50, AI),
    ("ai", "mixture of experts language models routing", 50, AI),
    ("ai", "reasoning models reinforcement learning verifiable rewards", 50, AI),
    ("ai", "language model agents tool use planning benchmark", 50, AI),
    ("ai", "multimodal large language models vision language", 50, AI),
    ("ai", "graph neural networks message passing expressivity", 50, AI),
    ("ai", "diffusion models image generation guidance", 50, AI),
    ("ai", "vision transformer self-attention image classification", 50, AI),
    ("ai", "time series foundation models forecasting", 40, AI),
    ("ai", "anomaly detection deep learning industrial", 40, AI),
    ("ai", "federated learning privacy differential", 50, AI),
    ("ai", "adversarial robustness attacks defenses neural networks", 50, AI),
    ("ai", "interpretability attribution saliency feature importance", 50, AI),
    ("ai", "fairness bias machine learning evaluation", 40, AI),
    ("ai", "continual learning catastrophic forgetting", 40, AI),
    ("ai", "few-shot meta-learning", 40, AI),
    ("ai", "neuro-symbolic reasoning knowledge representation", 40, AI),
    ("ai", "fuzzy systems evolving fuzzy neural networks", 40, AI),
    ("ai", "evolutionary multi-objective optimization algorithms", 50, AI + ["evolution", "optimi"]),
    ("ai", "Bayesian optimization hyperparameter tuning", 40, AI + ["bayesian", "optimi"]),
    ("ai", "recommender systems sequential recommendation", 40, AI),
    ("ai", "speech recognition self-supervised audio", 40, AI),
    ("ai", "model compression knowledge distillation pruning", 50, AI),
    ("ai", "efficient inference speculative decoding KV cache", 40, AI),
    ("ai", "data augmentation synthetic data generation LLM", 40, AI),
    ("ai", "scientific machine learning physics-informed neural networks", 40, AI + ["physics"]),
    ("ai", "machine learning for fusion plasma control disruption prediction", 40, AI + DONES),
]]

# breadth across particle-accelerator physics (gaps measured in the KB: beam dynamics 32, ion sources 26, magnets /
# transport 39, remote handling 17, colliders 27, ML for accelerators 2 papers); near-duplicates still filtered
ACCEL_BREADTH_QUERIES = [(f"x/{name}", query, limit, req) for name, query, limit, req in [
    ("accel-dyn", "space charge beam dynamics high intensity linac simulation", 50, ACCEL + ["beam"]),
    ("accel-dyn", "beam halo formation mismatch particle core model", 40, ACCEL + ["beam"]),
    ("accel-dyn", "emittance growth equipartition intrabeam scattering", 40, ACCEL + ["beam"]),
    ("accel-src", "ECR ion source deuteron proton high current", 40, ACCEL + ["ion source", "beam"]),
    ("accel-src", "low energy beam transport space charge compensation LEBT", 40, ACCEL + ["beam"]),
    ("accel-src", "radio frequency quadrupole design beam test RFQ", 50, ACCEL + ["rfq", "beam"]),
    ("accel-src", "medium energy beam transport chopper MEBT", 30, ACCEL + ["beam"]),
    ("accel-mag", "superconducting magnets accelerator quadrupole design", 40, ACCEL + ["magnet"]),
    ("accel-mag", "high energy beam transport line beam expander target footprint", 40, ACCEL + ["beam"]),
    ("accel-mag", "beam optics lattice design transfer line", 40, ACCEL + ["beam", "optics"]),
    ("accel-diag", "beam profile monitor optical transition radiation scintillator", 40, ACCEL + ["beam", "profile"]),
    ("accel-diag", "beam current transformer non-interceptive diagnostics", 40, ACCEL + ["beam"]),
    ("accel-diag", "beam loss monitoring ionization chamber high power accelerator", 40, ACCEL + ["beam", "loss"]),
    ("accel-ops", "accelerator remote handling maintenance activated components", 40, ACCEL + ["remote", "maintenance"]),
    ("accel-ops", "accelerator reliability availability fault tolerance", 40, ACCEL + ["reliab", "availab"]),
    ("accel-ops", "accelerator driven system subcritical reactor", 40, ACCEL + ["beam", "reactor"]),
    ("collider", "hadron collider luminosity beam-beam effects LHC", 40, ["collider", "lhc", "luminosity", "beam"]),
    ("collider", "future circular collider FCC design", 40, ["collider", "fcc", "beam"]),
    ("collider", "electron positron collider beam dynamics", 30, ["collider", "beam"]),
    ("accel-ml", "machine learning particle accelerator tuning control", 50, ["accelerat", "beam", "linac"]),
    ("accel-ml", "Bayesian optimization accelerator beam tuning", 40, ["accelerat", "beam"]),
    ("accel-ml", "reinforcement learning accelerator control", 40, ["accelerat", "beam"]),
    ("accel-ml", "virtual diagnostics neural network beam prediction", 40, ["accelerat", "beam", "diagnostic"]),
    ("accel-ml", "anomaly detection accelerator faults machine learning", 40, ["accelerat", "beam", "fault"]),
    ("accel-ml", "surrogate model beam dynamics neural network", 40, ["accelerat", "beam"]),
]]

PROFILES = {
    "accel": {"queries": ACCEL_BREADTH_QUERIES, "db": DEFAULT_DB_PATH, "max_mb": 470, "backend": "openalex"},
    "expand": {"queries": EXPAND_QUERIES, "db": DEFAULT_DB_PATH, "max_mb": 430, "backend": "openalex"},
    "openalex": {"queries": OPENALEX_QUERIES, "db": DEFAULT_DB_PATH, "max_mb": 400, "backend": "openalex"},
    "challenge": {"queries": QUERIES, "db": DEFAULT_DB_PATH, "max_mb": 300},
    "prompting": {"queries": PROMPT_QUERIES,
                  "db": DEFAULT_DB_PATH.parent.parent / "data" / "prompt_corpus.db", "max_mb": 3000},
}


def relevant(paper: dict, required: list[str]) -> bool:
    haystack = f"{paper['title']} {paper['abstract']}".lower()
    return any(term in haystack for term in required)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="challenge")
    parser.add_argument("--max-mb", type=float, help="stop adding papers past this DB size")
    parser.add_argument("--db")
    parser.add_argument("--dup-cos", type=float, default=0.90,
                        help="skip candidates this similar (title+abstract cosine) to a paper already kept")
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    args.db = args.db or str(profile["db"])
    args.max_mb = args.max_mb or profile["max_mb"]

    db = PaperDB(args.db)
    client = _claude_client()
    print("Figure -> Mermaid:", "on (Claude)" if client else "off (no ANTHROPIC_API_KEY)")

    # Bundle the embedding model so the submission can run offline.
    if not LOCAL_MODEL_DIR.exists():
        db.model.save(str(LOCAL_MODEL_DIR))
        print(f"Saved embedding model to {LOCAL_MODEL_DIR}")

    seen = {row["source"] for row in db.list_papers()}
    # Crash-proof resume: the paper being ingested is recorded first; if the process dies on it
    # (e.g. a native crash inside the PDF parser) it goes on a skip list so a restart moves past it.
    marker = Path(args.db).with_suffix(".ingesting")
    skip_file = Path(args.db).with_suffix(".skip")
    if marker.exists():
        bad = marker.read_text(encoding="utf-8").strip()
        print(f"Previous run died while ingesting {bad}; skipping it from now on.")
        with skip_file.open("a", encoding="utf-8") as f:
            f.write(bad + "\n")
        marker.unlink()
    if skip_file.exists():
        seen |= {line.strip() for line in skip_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    import re as _re

    def norm_title(t):
        return _re.sub(r"[^a-z0-9]", "", (t or "").lower())[:120]

    titles = {norm_title(r["title"]) for r in db.list_papers()}  # same paper via arXiv and OpenAlex

    # Near-duplicate filter: a candidate whose title+abstract embedding is too close to any paper already
    # in the DB (or accepted earlier in this run) is a repeat experiment / minor variant / same work at
    # another venue, and is skipped before download. Keeps the knowledge base diverse.
    import numpy as _np
    from submission.paperdb import _unz
    ref_texts = [f"{r['title']}. {_unz(r['abstract_z'])}"[:2000]
                 for r in db.conn.execute("SELECT title, abstract_z FROM papers")]
    ref = db.embed(ref_texts) if ref_texts else _np.zeros((0, db.model.get_embedding_dimension()), dtype=_np.float32)
    print(f"near-duplicate filter: {len(ref_texts)} reference papers, cosine >= {args.dup_cos} is a repeat")

    def distinct(batch):
        nonlocal ref
        keep = []
        if not batch:
            return keep
        vecs = db.embed([f"{p['title']}. {p.get('abstract', '')}"[:2000] for p in batch])
        for p, v in zip(batch, vecs):
            sim = float((ref @ v).max()) if len(ref) else 0.0
            if sim >= args.dup_cos:
                print(f"    near-duplicate ({sim:.2f}) skipped: {p['title'][:90]}")
                continue
            keep.append(p)
            ref = _np.vstack([ref, v[None, :]])
        return keep
    if profile.get("backend") == "openalex":
        from scraper.openalex import search as backend_search
    else:
        backend_search = search
    for topic, query, limit, required in profile["queries"]:
        # Every stored paper is full text (no abstract-only entries); over-fetch so that papers
        # without usable full text can be replaced by the next relevant result.
        try:
            results = backend_search(query, min(limit * 2, 200 if profile.get("backend") == "openalex" else 1000))
        except Exception as e:
            print(f"\n== {topic}: search failed ({e})")
            continue
        hits = [r for r in results if relevant(r, required)]
        new = [r for r in hits if r["source"] not in seen and norm_title(r["title"]) not in titles]
        n_new = len(new)
        new = distinct(new[: limit * 2])
        print(f"\n== {topic}: {query}  ->  {len(results)} results, {len(hits)} relevant, {n_new} new, {len(new)} distinct")
        added = 0
        # Download/parse up to 4 papers ahead in worker threads; embedding and DB writes stay here.
        from concurrent.futures import ThreadPoolExecutor
        from scraper.pipeline import fetch_paper
        pool = ThreadPoolExecutor(max_workers=4)
        futures = {p["source"]: pool.submit(fetch_paper, p["source"], p["title"], p.get("fetch_urls"), client is not None)
                   for p in new[: limit + 8]}
        for paper in new:
            if added >= limit:
                break
            seen.add(paper["source"])
            titles.add(norm_title(paper["title"]))
            if db.stats()["size_mb"] >= args.max_mb:
                print(f"Reached {args.max_mb} MB cap, stopping.")
                return finish(db)
            marker.write_text(paper["source"], encoding="utf-8")
            try:
                fut = futures.get(paper["source"])
                prefetched = fut.result() if fut else None
                ingest_paper(db, topic=topic, client=client, prefetched=prefetched, **paper)
                added += 1
            except Exception as e:
                print(f"    skipped {paper['source']}: {e}")
            marker.unlink(missing_ok=True)
        pool.shutdown(wait=False, cancel_futures=True)
    finish(db)


def finish(db: PaperDB):
    db.vacuum()
    model_mb = sum(f.stat().st_size for f in LOCAL_MODEL_DIR.rglob("*") if f.is_file()) / 1e6
    print(f"\nDone: {db.stats()} + embedding model {model_mb:.0f} MB")


if __name__ == "__main__":
    main()

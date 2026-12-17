"""Genetic hyper-heuristic over retrieval policies, with per-requirement-class selection.

Each question gets a class from features known at run time: domain (keyword router, as in V68) crossed with the
answer form predicted by the requirements database (numeric, yes/no, mechanism, other). A genome holds one policy
(hh_policy.SPACE) per class. Fitness is domain-balanced mean context coverage of required facts (hh_policy.coverage)
on training questions; policies are memoised per class, so a genome costs only the classes it changed.

Validity checks, reported for every run:
  - repeated 5-fold split by question: the evolved per-class genome, the best single policy evolved the same way
    with one class, and the packaged policy, all scored on held-out questions (per-instance selection only counts
    if it beats the single best policy out of sample);
  - the packaged policy's coverage is the control every number is compared with.

    python optimizer/hh_search.py --features results/hh/features --out results/hh/search
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy as hp
from requirements import load_predictor

_DOMAIN = re.compile(
    r"\b(ifmif|dones|eveda|lipac|fusion (?:reactor|material|neutron|power|device|energy|facilit)\w*|nuclear fusion|"
    r"neutron\w*|deuteron\w*|lithium|li loop|li target|tritium|be-?7|7be|beryllium|irradiation|accelerator\w*|beam\w*|"
    r"linac|rfq|cyclotron|plasma|wakefield|synchrotron|undulator|klystron|cavity|cavities|magnet\w*|quadrupole|dipole|"
    r"emittance|luminosity|radiation (?:dose|shielding)|shielding|activation (?:product|calculation|analys)\w*|dpa|"
    r"heat exchanger|cold trap|hot trap|test cell|target assembly|remote handling|scintillat\w*|transition radiation|"
    r"otr|dosimetry|isotope|half-?life|decay constant)\b", re.I)


def question_class(question, predictor):
    s = predictor.scores(question)
    domain = 'D' if _DOMAIN.search(question) else 'A'
    if max(s['value_unit'], s['calculation']) >= 0.35 or s['number'] >= 0.6:
        form = 'numeric'
    elif s['yes_no'] >= 0.3:
        form = 'yesno'
    elif s['mechanism'] >= 0.4:
        form = 'mechanism'
    else:
        form = 'other'
    return f'{domain}/{form}'


def random_policy(rng):
    return {k: rng.choice(v) for k, v in hp.SPACE.items()}


def mutate(policy, rng, rate):
    out = dict(policy)
    for k, values in hp.SPACE.items():
        if rng.random() < rate:
            out[k] = rng.choice(values)
    return out


def freeze(policy):
    return tuple(sorted(policy.items()))


class Problem:
    def __init__(self, records, classes, single):
        self.records = records
        self.classes = classes
        self.single = single
        self.cache = {}
        self.labels = sorted({classes[r['id']] for r in records}) if not single else ['all']

    def cls(self, record):
        return 'all' if self.single else self.classes[record['id']]

    def score_question(self, record, policy):
        key = (record['id'], freeze(policy))
        if key not in self.cache:
            texts, used = hp.select(record, policy)
            self.cache[key] = hp.coverage(texts, record['_numbers'], record['_terms'])
        return self.cache[key]

    def fitness(self, genome, subset):
        by_domain = {}
        for r in subset:
            by_domain.setdefault(r['domain'], []).append(self.score_question(r, genome[self.cls(r)]))
        return sum(sum(v) / len(v) for v in by_domain.values()) / len(by_domain)


def evolve(problem, train, rng, generations, population, log):
    seed = {c: dict(hp.PACKAGED) for c in problem.labels}
    pop = [seed] + [{c: random_policy(rng) if rng.random() < 0.5 else mutate(hp.PACKAGED, rng, 0.3) for c in problem.labels}
                    for _ in range(population - 1)]
    rate = 1.0 / len(hp.SPACE)
    best, best_fit = None, -1
    for g in range(generations):
        fits = [problem.fitness(ind, train) for ind in pop]
        order = sorted(range(len(pop)), key=lambda i: -fits[i])
        if fits[order[0]] > best_fit:
            best, best_fit = pop[order[0]], fits[order[0]]
        if log and (g % 10 == 0 or g == generations - 1):
            log(f'  gen {g}: best {fits[order[0]]:.4f} mean {sum(fits)/len(fits):.4f}')
        elite = [pop[i] for i in order[:2]]

        def tournament():
            picks = rng.sample(range(len(pop)), 3)
            return pop[max(picks, key=lambda i: fits[i])]
        children = []
        while len(children) < population - len(elite):
            a, b = tournament(), tournament()
            child = {}
            for c in problem.labels:   # crossover at class level, then at heuristic level
                if rng.random() < 0.5:
                    child[c] = dict(a[c] if rng.random() < 0.5 else b[c])
                else:
                    child[c] = {k: (a[c][k] if rng.random() < 0.5 else b[c][k]) for k in hp.SPACE}
                child[c] = mutate(child[c], rng, rate)
            children.append(child)
        pop = elite + children
    return best, best_fit


def load(features):
    records = []
    for path in sorted(Path(features).glob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            records.append(json.load(handle))
    df = Counter()
    for r in records:
        df.update(set(hp._WORD.findall(r['reference'].lower())))
    predictor = load_predictor()
    classes = {}
    for r in records:
        r['_numbers'], r['_terms'] = hp.targets(r, df, len(records))
        classes[r['id']] = question_class(r['question'], predictor)
    return records, classes


def run_fold(job):
    features, repeat, fold, folds, generations, population = job
    records, classes = load(features)
    rng = random.Random(1000 + repeat)
    ids = [r['id'] for r in records]
    rng.shuffle(ids)
    fold_of = {qid: i % folds for i, qid in enumerate(ids)}
    train = [r for r in records if fold_of[r['id']] != fold]
    test = [r for r in records if fold_of[r['id']] == fold]
    row = dict(repeat=repeat, fold=fold)
    for name, single in (('per_class', False), ('single', True)):
        problem = Problem(records, classes, single)
        genome, train_fit = evolve(problem, train, random.Random(rng.random()), generations, population, None)
        row[name] = dict(train=train_fit, test=problem.fitness(genome, test), genome=genome)
    packaged = Problem(records, classes, True)
    row['packaged'] = dict(test=packaged.fitness({'all': dict(hp.PACKAGED)}, test),
                           train=packaged.fitness({'all': dict(hp.PACKAGED)}, train))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--generations', type=int, default=60)
    ap.add_argument('--population', type=int, default=40)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--workers', type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records, classes = load(args.features)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)
    log(f'{len(records)} questions; classes {dict(Counter(classes.values()))}; domains {dict(Counter(r["domain"] for r in records))}')
    started = time.monotonic()
    jobs = [(str(args.features), repeat, fold, args.folds, args.generations, args.population)
            for repeat in range(args.repeats) for fold in range(args.folds)]
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        results = []
        for row in pool.map(run_fold, jobs):
            results.append(row)
            log(f"repeat {row['repeat']} fold {row['fold']}: held-out coverage packaged {row['packaged']['test']:.4f} | "
                f"single {row['single']['test']:.4f} | per-class {row['per_class']['test']:.4f} ({time.monotonic()-started:.0f}s)")
    mean = lambda name: sum(r[name]['test'] for r in results) / len(results)
    wins = lambda a, b: sum(r[a]['test'] > r[b]['test'] for r in results)
    summary = dict(questions=len(records), folds=len(results),
                   held_out=dict(packaged=mean('packaged'), single=mean('single'), per_class=mean('per_class')),
                   folds_single_beats_packaged=wins('single', 'packaged'), folds_per_class_beats_single=wins('per_class', 'single'),
                   classes=dict(Counter(classes.values())))
    # Final genomes on all questions, for inspection and packaging.
    for name, single in (('per_class', False), ('single', True)):
        problem = Problem(records, classes, single)
        genome, fit = evolve(problem, records, random.Random(7), args.generations, args.population, None)
        summary[f'final_{name}'] = dict(fitness=fit, genome=genome)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.out / 'folds.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    (args.out / 'classes.json').write_text(json.dumps(classes, indent=1), encoding='utf-8')
    (args.out / 'log.txt').write_text('\n'.join(log_lines), encoding='utf-8')
    log(json.dumps({k: summary[k] for k in ('held_out', 'folds_single_beats_packaged', 'folds_per_class_beats_single')}, indent=1))


if __name__ == '__main__':
    main()

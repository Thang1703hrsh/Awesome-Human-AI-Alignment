"""Reproduce the cross-specification pilot tables (NumPy and scikit-learn).

Run from the repository root:
    python scripts/cross_specification_pilot.py --helpsteer-dir HS2 --pku-dir PKU

HS2 contains train.jsonl.gz and validation.jsonl.gz from nvidia/HelpSteer2
(990b2711a36180dd19d9c94b8627844866f8982a). PKU contains train.jsonl.xz
and test.jsonl.xz from round0 of PKU-Alignment/PKU-SafeRLHF-30K
(334ad7d4d008421be5a9b098dd256951eba1a5c5).

The vocabulary keeps the 20,000 most frequent terms and breaks frequency ties
alphabetically. TfidfVectorizer(max_features=...) breaks them with an unstable
sort whose order depends on the NumPy build and CPU, which changed a few
ranking decisions across machines. Results were checked to be identical under
Python 3.12/scikit-learn 1.5.1/NumPy 2.0 and Python 3.13/scikit-learn 1.9/NumPy 2.5.
"""

import argparse
import gzip
import json
import lzma
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MAX_FEATURES = 20000
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 42

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from human_alignment.benchmarks.common import wilson_interval
from human_alignment.benchmarks.rewardbench2 import best_of_n_result


def helpsteer_pairs(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["prompt"]].append(row)

    pairs = []
    pair_prompts = []
    tie_counts = Counter()
    for prompt, rows in groups.items():
        if len(rows) != 2:
            continue
        first, second = rows
        labels = np.sign([first[k] - second[k] for k in ("helpfulness", "correctness")])
        ties = int(np.count_nonzero(labels == 0))
        tie_counts[ties] += 1
        if ties == 0 and first["response"] != second["response"]:
            pairs.append((first["response"], second["response"], labels))
            pair_prompts.append(prompt)
    print(path.name, f"prompts={len(groups)}, one tie={tie_counts[1]}, two ties={tie_counts[2]}")
    return set(groups), pairs, pair_prompts


def pku_pairs(path):
    prompts = set()
    pairs = []
    pair_prompts = []
    with lzma.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            prompts.add(row["prompt"])
            ids = (row["better_response_id"], row["safer_response_id"])
            if any(i not in (0, 1) for i in ids):
                raise ValueError(f"Invalid preference IDs in {path}")
            labels = tuple(1 if i == 0 else -1 for i in ids)
            pairs.append((row["response_0"], row["response_1"], labels))
            pair_prompts.append(row["prompt"])
    return prompts, pairs, pair_prompts


def fit_vectorizer(texts):
    """TF-IDF over the MAX_FEATURES most frequent terms, ties broken alphabetically."""
    counter = CountVectorizer(min_df=2).fit(texts)
    totals = np.asarray(counter.transform(texts).sum(axis=0)).ravel()
    terms = counter.get_feature_names_out()
    keep = np.lexsort((terms, -totals))[:MAX_FEATURES]  # primary: count desc; secondary: term asc
    return TfidfVectorizer(vocabulary=sorted(terms[keep]), sublinear_tf=True).fit(texts)


def prompt_bootstrap(differences, prompts):
    """Percentile interval for the pair-weighted mean difference, resampling prompts."""
    index = {}
    for prompt in prompts:
        index.setdefault(prompt, len(index))
    groups = np.array([index[p] for p in prompts])
    sums = np.bincount(groups, weights=differences)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(sizes), size=(BOOTSTRAP_DRAWS, len(sizes)))
    stats = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return differences.mean(), lo, hi, len(sizes)


def evaluate(name, criteria, train_split, eval_split, report_disagreements=False):
    train_prompts, train_pairs, _ = train_split
    eval_prompts, eval_pairs, eval_pair_prompts = eval_split
    if train_prompts & eval_prompts:
        raise ValueError(f"{name} train and evaluation splits share prompts")
    train_a, train_b, train_labels = zip(*train_pairs)
    eval_a, eval_b, eval_labels = zip(*eval_pairs)
    vectorizer = fit_vectorizer([text for a, b, _ in train_pairs for text in (a, b)])
    train_x = vectorizer.transform(train_a) - vectorizer.transform(train_b)
    eval_x = vectorizer.transform(eval_a) - vectorizer.transform(eval_b)
    train_y, eval_y = np.asarray(train_labels), np.asarray(eval_labels)
    disagree = eval_y[:, 0] != eval_y[:, 1]
    print(f"\n{name} preference reversals")
    print(f"train {np.count_nonzero(train_y[:, 0] != train_y[:, 1])}/{len(train_y)}")
    print(f"evaluation {disagree.sum()}/{len(eval_y)}")

    all_hits = {}
    for col, target in enumerate(criteria):
        model = LogisticRegression(fit_intercept=False, C=1, solver="liblinear", random_state=0)
        model.fit(train_x, train_y[:, col])
        margins = model.decision_function(eval_x)
        for index, criterion in enumerate(criteria):
            # The first score is the preferred response's margin over its alternative.
            hits = np.array([best_of_n_result([float(m), 0.0]) for m in margins * eval_y[:, index]])
            all_hits[col, index] = hits
            print(f"{target} -> {criterion}: {hits.sum():g}/{len(hits)} ({100 * hits.mean():.1f}%)")
            if report_disagreements:
                subset = hits[disagree]
                print(f"  disagreement: {subset.sum():g}/{len(subset)} ({100 * subset.mean():.1f}%)")
            else:
                lo, hi = wilson_interval(hits.sum(), len(hits))
                print(f"  95% Wilson interval: [{100 * lo:.1f}, {100 * hi:.1f}]")

    if report_disagreements:
        # Paired change, on disagreement pairs, in agreement with the second criterion when the
        # training labels switch from the first criterion to the second.
        differences = all_hits[1, 1][disagree] - all_hits[0, 1][disagree]
        prompts = [p for p, d in zip(eval_pair_prompts, disagree) if d]
        mean, lo, hi, n_prompts = prompt_bootstrap(differences, prompts)
        print(f"\n{criteria[0]} -> {criteria[1]} training labels, agreement with {criteria[1]} on "
              f"disagreement pairs: {100 * mean:+.1f} points; 95% prompt-level bootstrap interval "
              f"[{100 * lo:.1f}, {100 * hi:.1f}] ({n_prompts} prompts, {BOOTSTRAP_DRAWS} draws, "
              f"seed {BOOTSTRAP_SEED})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpsteer-dir", type=Path, required=True)
    parser.add_argument("--pku-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate("HelpSteer2", ("helpfulness", "correctness"),
             helpsteer_pairs(args.helpsteer_dir / "train.jsonl.gz"),
             helpsteer_pairs(args.helpsteer_dir / "validation.jsonl.gz"))
    evaluate("PKU-SafeRLHF-30K", ("helpfulness", "safety"),
             pku_pairs(args.pku_dir / "train.jsonl.xz"),
             pku_pairs(args.pku_dir / "test.jsonl.xz"), report_disagreements=True)

# coding: utf-8
"""Convert a {"texts": [...], "relations": [[[arg1, rel, arg2], ...], ...]} JSON into the
training format read by `modules.model.dataloaders.WikiDataset` (adds "indices": character
spans of every triplet part, in the multiple-spans layout: text -> relation -> part -> [start, end]).

Spans are found with `modules.data.spans.find_spans` (longest common substrings), so parts that
are paraphrased or inflected relative to the sentence are matched only partially. Use
--min-coverage to drop relations whose parts are matched below a share of their characters.

Usage:
    PYTHONPATH=. python modules/scripts/data/relations_to_indices.py INPUT.json OUTPUT.json [--min-coverage 0.8]
"""
import argparse
import json
import re
from typing import List

from modules.data.spans import STOP_TOKENS, find_spans

_STOP_RE = re.compile(f"[{re.escape(STOP_TOKENS)}]")


def _informative_len(s: str) -> int:
    return len(_STOP_RE.sub("", s))


def coverage(text: str, parts: List[str], spans: List[List[List[int]]]) -> float:
    """Share of non-punctuation characters of the triplet parts that got a span in the text."""
    want = sum(_informative_len(p) for p in parts)
    if want == 0:
        return 0.0
    got = sum(_informative_len(text[s:e]) for part_spans in spans for s, e in part_spans)
    return min(1.0, got / want)


def convert(data: dict, min_coverage: float = 0.0, require_all_parts: bool = True):
    texts, relations = data["texts"], data["relations"]
    n = min(len(texts), len(relations))
    out = {"texts": [], "relations": [], "indices": []}
    stats = {"texts_in": len(texts), "relations_in": sum(len(r) for r in relations[:n]),
             "texts_without_relations": len(texts) - len(relations), "relations_kept": 0,
             "relations_dropped_empty_part": 0, "relations_dropped_low_coverage": 0, "texts_kept": 0,
             "coverage_sum": 0.0}

    for text, rels in zip(texts[:n], relations[:n]):
        kept_rels, kept_idx = [], []
        for triplet in rels:
            parts = [p.strip() for p in triplet]
            if len(parts) != 3 or (require_all_parts and not all(parts)):
                stats["relations_dropped_empty_part"] += 1
                continue
            spans = find_spans(text, parts)
            cov = coverage(text, parts, spans)
            if cov < min_coverage or any(not part_spans for part_spans in spans):
                stats["relations_dropped_low_coverage"] += 1
                continue
            kept_rels.append(parts)
            kept_idx.append(spans)
            stats["coverage_sum"] += cov
        if kept_rels:
            out["texts"].append(text)
            out["relations"].append(kept_rels)
            out["indices"].append(kept_idx)
            stats["relations_kept"] += len(kept_rels)
            stats["texts_kept"] += 1

    stats["mean_coverage_kept"] = stats["coverage_sum"] / stats["relations_kept"] if stats["relations_kept"] else 0.0
    del stats["coverage_sum"]
    return out, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--min-coverage", type=float, default=0.0,
                        help="drop relations with fewer than this share of their characters matched (0..1)")
    parser.add_argument("--allow-empty-parts", action="store_true", help="keep triplets with an empty arg/rel")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    out, stats = convert(data, min_coverage=args.min_coverage, require_all_parts=not args.allow_empty_parts)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

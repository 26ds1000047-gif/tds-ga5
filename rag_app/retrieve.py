"""Hybrid retrieval over the 50 passages: lexical (BM25 + idf coverage + entity boost) fused with dense cosine."""
import math
from dataclasses import dataclass

from . import config, text
from .kb_data import PASSAGES

try:
    from . import kb_vectors
except Exception:  # pragma: no cover
    kb_vectors = None


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


@dataclass
class Hit:
    idx: int
    score: float      # final fused relevance in [0, 1]
    lexical: float    # [0, 1]
    dense: float      # raw cosine, or -1 when no dense signal
    coverage: float   # idf-weighted share of the question's terms found in the passage


class Index:
    def __init__(self, passages=PASSAGES, vectors=None):
        self.passages = passages
        self.n = len(passages)
        self.doc_tokens = [text.index_tokens(p) for p in passages]
        self.doc_sets = [set(t) for t in self.doc_tokens]
        self.vocab = set().union(*self.doc_sets)
        self.df = {}
        for s in self.doc_sets:
            for t in s:
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(len(t) for t in self.doc_tokens) / self.n
        # distinctive words of each passage's first sentence (its subject): Raft, AdamW, InnoDB, QUIC, TLS 1.3 ...
        self.title_terms = []
        for p in passages:
            first = text.sentences(p)[0]
            self.title_terms.append({t for t in text.content_terms(first) if self.df.get(t, 0) <= 2 and len(t) >= 3 or (any(c.isdigit() for c in t) and self.df.get(t, 0) <= 2)})
        vecs = vectors if vectors is not None else (list(kb_vectors.VECTORS) if kb_vectors else [])
        self.model = getattr(kb_vectors, "MODEL", "") if kb_vectors else ""
        self.dimensions = getattr(kb_vectors, "DIMENSIONS", 0) if kb_vectors else 0
        self.send_dimensions = bool(getattr(kb_vectors, "SEND_DIMENSIONS", False)) if kb_vectors else False
        self.vectors = [_norm(v) for v in vecs] if len(vecs) == self.n else []

    # ---- helpers ---------------------------------------------------------------------------------
    def idf(self, t: str) -> float:
        df = self.df.get(t, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def query_terms(self, question: str) -> list:
        return text.expand_aliases(question, self.vocab)

    def _weight(self, t: str) -> float:
        # terms the KB has never seen are real "unknown entity" signals, but not as strong as a rare known term
        return self.idf(t)

    def groups(self, question: str) -> list:
        """[(weight, [alternative token-sets])]: an abbreviation matches if the passage has it OR its spelled-out form."""
        out, seen = [], set()
        for t in text.content_terms(question):
            if t in seen:
                continue
            seen.add(t)
            alts = [{t}]
            if t in text.ALIASES:
                exp = set(text.content_terms(text.ALIASES[t]))
                if exp and exp != {t}:
                    alts.append(exp)
            w = max([self._weight(x) for a in alts for x in a] or [0.0]) if len(alts) > 1 else self._weight(t)
            if len(alts) > 1 and t in self.vocab and not any(a <= self.doc_sets_union() for a in alts[1:]):
                w = self._weight(t)
            out.append((w, alts))
        return out

    def doc_sets_union(self):
        return self.vocab

    def group_coverage(self, groups: list, sets: list) -> float:
        """Weighted share of groups matched by the UNION of the given doc token sets."""
        tot = sum(w for w, _ in groups)
        if tot <= 0:
            return 0.0
        u = set().union(*sets)
        return sum(w for w, alts in groups if any(a <= u for a in alts)) / tot

    def coverage(self, terms: list, i: int, groups=None) -> float:
        if groups is not None:
            return self.group_coverage(groups, [self.doc_sets[i]])
        tot = sum(self._weight(t) for t in terms)
        if tot <= 0:
            return 0.0
        got = sum(self._weight(t) for t in terms if t in self.doc_sets[i])
        return got / tot

    def bm25(self, terms: list, i: int, k1=1.5, b=0.75) -> float:
        toks = self.doc_tokens[i]
        dl = len(toks)
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if f:
                s += self.idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return s

    def dense_scores(self, qvec):
        if not self.vectors or not qvec or len(qvec) != len(self.vectors[0]):
            return None
        q = _norm(qvec)
        return [sum(a * b for a, b in zip(q, v)) for v in self.vectors]

    # ---- ranking ---------------------------------------------------------------------------------
    def rank(self, question: str, qvec=None) -> list:
        terms = self.query_terms(question)
        groups = self.groups(question)
        # "entity" words: terms the KB uses in at most two passages (Raft, AdamW, InnoDB, QUIC, 1.3 ...)
        ent = {t for t in terms if 0 < self.df.get(t, 0) <= 2}
        raw = [self.bm25(terms, i) for i in range(self.n)]
        mx = max(raw) or 1.0
        cos = self.dense_scores(qvec)
        hits = []
        for i in range(self.n):
            cov = self.coverage(terms, i, groups)
            boost = 0.3 * (len(ent & self.doc_sets[i]) / len(ent)) if ent else 0.0
            lex = min(1.0, 0.6 * cov + 0.4 * raw[i] / mx + boost)
            if cos is not None:
                d = min(1.0, max(0.0, (cos[i] - config.DENSE_LO) / (config.DENSE_HI - config.DENSE_LO)))
                score = 0.5 * lex + 0.5 * d
                c = cos[i]
            else:
                score, c = lex, -1.0
            hits.append(Hit(i, round(min(1.0, max(0.0, score)), 4), lex, c, cov))
        hits.sort(key=lambda h: (-h.score, h.idx))
        return hits


_INDEX = None


def get_index() -> Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = Index()
    return _INDEX

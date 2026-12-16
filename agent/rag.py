"""Tiny retrieval (RAG) over the markdown files in data/docs.

Documents are split into chunks at each '## ' heading. Search uses TF-IDF
cosine similarity. Every result carries a citation (file + section), which the
agents must show next to any fact taken from the documents.
"""
import math
import re
from collections import Counter
from pathlib import Path

DOCS_DIR = Path(__file__).parent.parent / "data" / "docs"
KINDS = {"product_docs": "product", "price_list": "pricing",
         "discount_policy": "policy", "competitors": "competitors"}
STOP = set("the a an and or of to in on for with do does you your is are was be can it this that what how "
           "when there we our i my me us if at by from as have has will would could should not no".split())


SUFFIXES = ("ations", "ation", "ings", "ing", "ions", "ion", "ies", "ed", "es", "s", "e")


def stem(word: str) -> str:
    """Very small stemmer: integrate/integration -> integrat, supports/supported -> support."""
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def tokens(text: str) -> list[str]:
    """Lowercase words without stop words, lightly stemmed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOP and len(w) > 1]


class Chunk:
    def __init__(self, source: str, section: str, text: str, kind: str, account_id: str | None):
        self.source, self.section, self.text = source, section, text
        self.kind, self.account_id = kind, account_id
        self.tokens = tokens(section + " " + text)

    @property
    def citation(self) -> str:
        return f"{self.source} > {self.section}"


class Retriever:
    def __init__(self, docs_dir: Path = DOCS_DIR):
        self.docs_dir = docs_dir
        self.chunks: list[Chunk] = []
        for path in sorted(docs_dir.rglob("*.md")):
            if path.parent.name == "past_deals":
                kind, account_id = "past_deal", path.stem
            else:
                kind, account_id = KINDS.get(path.stem, "other"), None
            self.chunks += self._split(path, kind, account_id)
        df = Counter(t for c in self.chunks for t in set(c.tokens))
        n = len(self.chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

    @staticmethod
    def _split(path: Path, kind: str, account_id: str | None) -> list[Chunk]:
        out, section, buf = [], None, []
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                if section and buf:
                    out.append(Chunk(path.name, section, " ".join(buf).strip(), kind, account_id))
                section, buf = line[3:].strip(), []
            elif section and line.strip():
                buf.append(line.strip().lstrip("- ").strip())
        if section and buf:
            out.append(Chunk(path.name, section, " ".join(buf).strip(), kind, account_id))
        return out

    def _vec(self, toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        return {t: c * self.idf.get(t, 1.0) for t, c in tf.items()}

    @staticmethod
    def _cos(a: dict, b: dict) -> float:
        dot = sum(v * b.get(t, 0) for t, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, kinds: list[str] | None = None, account_id: str | None = None,
               k: int = 3) -> list[dict]:
        q = tokens(query)
        qv = self._vec(q)
        results = []
        for c in self.chunks:
            if kinds and c.kind not in kinds:
                continue
            if c.kind == "past_deal" and c.account_id != account_id:
                continue
            score = self._cos(qv, self._vec(c.tokens))
            # coverage = share of the question's words that the chunk really contains
            cov = len(set(q) & set(c.tokens)) / len(set(q)) if q else 0
            if score > 0:
                results.append({"score": round(score, 3), "coverage": round(cov, 2),
                                "citation": c.citation, "source": c.source, "section": c.section,
                                "text": c.text, "kind": c.kind})
        return sorted(results, key=lambda r: -r["score"])[:k]

    def competitors(self) -> list[str]:
        """Competitor names = the '- Name' lines of competitors.md."""
        path = self.docs_dir / "competitors.md"
        if not path.exists():
            return []
        return [ln[2:].strip() for ln in path.read_text().splitlines() if ln.startswith("- ")]

"""Shared Top-10 retrieval and evidence-assisted Top-3 reranking for experiment 4."""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import csv
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab_support import RELATIONS, read_jsonl

BGE_MODEL = "BAAI/bge-m3"
BGE_DIMENSION = 1024
BGE_INPUT_LENGTH = 1024
CANDIDATE_LIMIT = 10
CONTEXT_LIMIT = 3
TRIPLE_FIELDS = ("head", "relation", "tail", "doc_id", "para_id", "evidence", "verification")
HAN_OR_WORD = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


@dataclass(frozen=True)
class VerifiedTriple:
    head: str
    relation: str
    tail: str
    doc_id: str
    para_id: str
    evidence: str
    verification: str

    @property
    def key(self):
        return self.doc_id, self.para_id


@dataclass(frozen=True)
class RankedParagraph:
    doc_id: str
    para_id: str
    text: str
    similarity: float
    score: float
    hits: tuple[VerifiedTriple, ...]
    rank: int
    baseline_rank: int


@dataclass(frozen=True)
class Comparison:
    candidates: tuple[RankedParagraph, ...]
    baseline: tuple[RankedParagraph, ...]
    enhanced: tuple[RankedParagraph, ...]
    matched_entities: tuple[str, ...]
    fallback: bool


def _read_evidence(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8-sig") as source:
            rows = json.load(source)
        if not isinstance(rows, list):
            raise ValueError(f"{path} 的实验 3 JSON 导出应为数组。")
        return rows
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not set(TRIPLE_FIELDS).issubset(reader.fieldnames or ()):
                raise ValueError(f"{path} 的实验 3 CSV 导出缺少必填列。")
            return list(reader)
    raise ValueError("实验 3 导出文件应为 .json、.jsonl 或 .csv。")


def load_verified(path, paragraphs):
    """Return validated, deduplicated records and an audit of rejected rows."""
    rows = [] if path is None else _read_evidence(path)
    triples, seen, rejected = [], set(), Counter()
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(field), str) and row[field].strip() for field in TRIPLE_FIELDS
        ):
            rejected["malformed_row"] += 1
            continue
        triple = VerifiedTriple(*(row[field] for field in TRIPLE_FIELDS))
        if triple.verification != "已核验":
            rejected["unverified"] += 1
        elif triple.relation not in RELATIONS:
            rejected["unsupported_relation"] += 1
        elif triple.key not in paragraphs:
            rejected["missing_paragraph"] += 1
        elif triple.evidence not in paragraphs[triple.key]:
            rejected["evidence_not_in_paragraph"] += 1
        elif triple.head not in triple.evidence or triple.tail not in triple.evidence:
            rejected["entities_not_in_evidence"] += 1
        elif triple in seen:
            rejected["duplicate"] += 1
        else:
            triples.append(triple)
            seen.add(triple)
    return tuple(triples), {
        "total": len(rows), "approved": len(triples), "rejected": sum(rejected.values()),
        "reasons": dict(rejected),
    }


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _entity_pattern(entity):
    normalized = _normalize(entity.strip())
    # ASCII boundaries prevent EGFR matching EGFR2. Chinese names stay matchable in a sentence.
    left = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", normalized) else ""
    right = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", normalized) else ""
    return re.compile(left + re.escape(normalized) + right)


def _terms(text):
    tokens = Counter()
    for word in HAN_OR_WORD.findall(_normalize(text)):
        if word.isascii():
            tokens[word] += 1
        else:
            tokens.update(word)
            tokens.update(word[index:index + 2] for index in range(len(word) - 1))
    return tokens


class _OfflineSearch:
    """A deterministic TF-IDF cosine baseline for practicing the full workflow offline."""

    model_name = "offline-tfidf"

    def __init__(self, texts):
        documents = [_terms(text) for text in texts]
        document_frequency = Counter(term for document in documents for term in document)
        self._idf = {
            term: 1 + math.log((1 + len(texts)) / (1 + count))
            for term, count in document_frequency.items()
        }
        self._vectors = [self._vector(terms) for terms in documents]

    def _vector(self, terms):
        weighted = {
            term: (1 + math.log(count)) * self._idf.get(term, 1)
            for term, count in terms.items()
        }
        norm = math.sqrt(math.fsum(value * value for value in weighted.values()))
        return {term: value / norm for term, value in weighted.items()}

    def search(self, query, limit):
        vector = self._vector(_terms(query))
        scores = [
            (index, math.fsum(weight * document.get(token, 0) for token, weight in vector.items()))
            for index, document in enumerate(self._vectors)
        ]
        return sorted(scores, key=lambda item: (-item[1], item[0]))[:limit]

    def close(self):
        pass


class _BGEEmbedder:
    model_name = BGE_MODEL
    dimension = BGE_DIMENSION

    def __init__(self, device):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as error:
            raise RuntimeError("Milvus 模式需要安装 FlagEmbedding 和模型依赖。") from error
        self._model = BGEM3FlagModel(BGE_MODEL, devices=device, use_fp16=False)
        self.signature = (self.model_name, self.dimension, BGE_INPUT_LENGTH, version("FlagEmbedding"))

    def encode(self, texts):
        vectors = self._model.encode(
            texts, batch_size=16, max_length=BGE_INPUT_LENGTH, return_dense=True,
            return_sparse=False, return_colbert_vecs=False,
        )["dense_vecs"].tolist()
        if len(vectors) != len(texts) or any(
            len(vector) != self.dimension or not all(math.isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise RuntimeError(f"BGE-m3 应为每项返回 {self.dimension} 维有限数值向量。")
        return vectors


class _MilvusSearch:
    """An isolated or content-addressed local FLAT index with explicit cosine scoring."""

    def __init__(self, items, embedder, path=None):
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as error:
            raise RuntimeError('Milvus 模式需要安装 pymilvus 和 milvus-lite。') from error
        self.model_name = embedder.model_name
        self._embedder = embedder
        self._client = None
        self._temporary = TemporaryDirectory(prefix="exp04-milvus-") if path is None else None
        try:
            path = (Path(self._temporary.name) / "index.db") if path is None else Path(path).expanduser()
            if path.suffix.lower() != ".db":
                raise ValueError("Milvus Lite 数据库需要本地 .db 路径。")
            path.parent.mkdir(parents=True, exist_ok=True)
            self._client = MilvusClient(uri=str(path.resolve()))
            signature = json.dumps([embedder.signature, items], ensure_ascii=False, separators=(",", ":"))
            self._collection = "exp04_cosine_" + sha256(signature.encode("utf-8")).hexdigest()
            self._size = len(items)

            if not self._client.has_collection(self._collection):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field("id", DataType.INT64, is_primary=True)
                schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=embedder.dimension)
                index = self._client.prepare_index_params()
                index.add_index("embedding", index_type="FLAT", metric_type="COSINE")
                self._client.create_collection(self._collection, schema=schema, index_params=index)
            count = self._row_count()
            if count < self._size:
                # Stable IDs make retries safe after a partially populated index.
                for start in range(0, self._size, 64):
                    texts = [text for _, text in items[start:start + 64]]
                    vectors = embedder.encode(texts)
                    self._client.upsert(self._collection, [
                        {"id": start + offset, "embedding": vector} for offset, vector in enumerate(vectors)
                    ])
                self._client.flush(self._collection)
            if self._row_count() != self._size:
                raise RuntimeError("本地 Milvus 索引段落数与语料不一致，请另选数据库路径。")
            self._client.load_collection(self._collection)
        except Exception:
            self.close()
            raise

    def _row_count(self):
        return int(self._client.get_collection_stats(self._collection)["row_count"])

    def search(self, query, limit):
        hits = self._client.search(
            self._collection, data=self._embedder.encode([query]), anns_field="embedding",
            search_params={"metric_type": "COSINE", "params": {}},
            consistency_level="Strong", limit=min(limit, self._size),
        )[0]
        scores = [(int(hit["id"]), float(hit["distance"])) for hit in hits]
        if len({i for i, _ in scores}) != min(limit, self._size) or any(
            not 0 <= index < self._size or not math.isfinite(score) for index, score in scores
        ):
            raise RuntimeError("Milvus 返回的候选索引或相似度不完整。")
        return sorted(scores, key=lambda item: (-item[1], item[0]))

    def close(self):
        try:
            if self._client is not None:
                self._client.close()
                self._client = None
        finally:
            if self._temporary is not None:
                self._temporary.cleanup()
                self._temporary = None


class RAGEngine:
    """Compare A and B on one retrieval call, with exact fallback on no evidence hit."""

    candidate_limit = CANDIDATE_LIMIT
    context_limit = CONTEXT_LIMIT

    def __init__(self, paragraphs, evidence_path=None, *, backend="offline",
                 milvus_path=None, boost=0.25, device="cpu"):
        if not paragraphs:
            raise ValueError("语料需要至少一个段落。")
        if not math.isfinite(boost) or boost < 0:
            raise ValueError("知识加分必须为有限的非负数。")
        if backend not in ("offline", "milvus"):
            raise ValueError("检索模式必须为 offline 或 milvus。")
        self.backend = backend
        self.boost = boost
        self._items = tuple(sorted(paragraphs.items()))
        records, self.evidence_report = load_verified(evidence_path, paragraphs)
        self._entity_patterns = {}
        self._records_by_key = {}
        for record in records:
            self._records_by_key.setdefault(record.key, []).append(record)
            for name in (record.head, record.tail):
                if name not in self._entity_patterns:
                    self._entity_patterns[name] = _entity_pattern(name)
        if backend == "offline":
            self._search = _OfflineSearch([text for _, text in self._items])
        else:
            self._search = _MilvusSearch(self._items, _BGEEmbedder(device), milvus_path)
        self.model_name = self._search.model_name
        self._closed = False

    def compare(self, query):
        if self._closed:
            raise RuntimeError("检索引擎已关闭。")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("请输入一个非空问题。")
        query = query.strip()
        order = self._search.search(query, self.candidate_limit)
        normalized_query = _normalize(query)
        matched = {
            name for name, pattern in self._entity_patterns.items() if pattern.search(normalized_query)
        }

        baseline_candidates, candidates = [], []
        for rank, (index, similarity) in enumerate(order, 1):
            (doc_id, para_id), text = self._items[index]
            row = RankedParagraph(doc_id, para_id, text, similarity, similarity, (), rank, rank)
            baseline_candidates.append(row)
            hits = tuple(
                record for record in self._records_by_key.get((doc_id, para_id), ())
                if record.head in matched or record.tail in matched
            )
            # Fixed per-paragraph bonus prevents duplicated evidence from changing the experiment.
            candidates.append(replace(row, score=similarity + (self.boost if hits else 0), hits=hits))

        baseline = tuple(baseline_candidates[:self.context_limit])
        fallback = not (self.boost and any(row.hits for row in candidates))
        enhanced = baseline if fallback else tuple(
            replace(row, rank=rank) for rank, row in enumerate(
                sorted(candidates, key=lambda row: (-row.score, row.baseline_rank))[:self.context_limit], 1
            )
        )
        return Comparison(tuple(candidates), baseline, enhanced, tuple(sorted(matched)), fallback)

    def close(self):
        if not self._closed:
            self._closed = True
            self._search.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

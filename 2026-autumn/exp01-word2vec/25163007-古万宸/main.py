"""实验一　词向量表示与相似度分析

python main.py 仅使用标准库，从报告所用的原始统计量复算指标。
完整实验需另备项目数据与依赖。请在项目的工作副本中运行，以免覆盖原结果。
在含 data/train_sample.csv 和 splits/ 的 exp01 目录下运行 PYTHONHASHSEED=42 python main.py --run。
依赖 gensim、numpy、pandas、matplotlib 和 scikit-learn。输出目录为 outputs/。
"""
import sys


def check_summary():
    # 原始余弦值来自两次 CBOW 训练的 word_pairs.csv。
    pairs = [
        ('good – great', 0.9012, 0.7962),
        ('good – bad', 0.9227, 0.8422),
        ('phone – battery', 0.9477, 0.9261),
        ('expensive – cheap', 0.8928, 0.9445),
        ('screen – battery', 0.9041, 0.8439),
    ]
    print("词对 / 窗口 2 / 窗口 5 / 差值")
    for pair, small, large in pairs:
        print(f"{pair:20s} {small:.4f}  {large:.4f}  {large-small:+.4f}")


if __name__ == "__main__":
    if not sys.argv[1:]:
        check_summary()
        print(__doc__)
        sys.exit(0)
    if sys.argv[1] != "--run":
        sys.exit(__doc__)
    del sys.argv[1]


# 以下为原实验的核心实现。
if __name__ == "__main__":
    """Shared CSV and preprocessing contract for experiments 1 and 2 (stdlib only)."""
    import csv
    import hashlib
    import html
    import json
    import re
    import unicodedata
    from dataclasses import dataclass
    from pathlib import Path

    PREPROCESSING = {
        "version": 1, "language": "English", "unicode": "NFKC",
        "lowercase": True, "html_unescape": True, "remove_html_tags": True,
        "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+", "remove_stopwords": False,
        "combine": "title + space + text",
    }


    def tokenize(text):
        text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
        return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


    @dataclass(frozen=True)
    class Review:
        label: int  # Amazon CSV: 1=negative, 2=positive. Lab 2 maps these to 0/1.
        title: str
        text: str

        def tokens(self):
            return tokenize(self.title + " " + self.text)

        def key(self):
            # Compare model-visible text, irrespective of sentiment label.
            return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


    def read_reviews(path):
        """Read headerless Amazon CSV or label/polarity,title,text/content header."""
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            first = True
            for row in reader:
                if not row or not any(s.strip() for s in row):
                    continue
                fields = [s.strip().lower() for s in row]
                if first and fields in (["label", "title", "text"],
                                        ["polarity", "title", "text"],
                                        ["label", "title", "content"]):
                    first = False
                    continue
                first = False
                if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                    raise ValueError(f"{path}: CSV line {reader.line_num}: expected label 1/2,title,text")
                review = Review(int(row[0]), row[1].strip(), row[2].strip())
                if not review.tokens():
                    raise ValueError(f"{path}: CSV line {reader.line_num}: empty English text")
                yield review


    def write_reviews(path, rows):
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "title", "text"])
            writer.writerows((r.label, r.title, r.text) for r in rows)


    def sha256(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()


    def write_json(path, value):
        Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


    def exclusion_keys(paths):
        return {row.key() for path in paths for row in read_reviews(path)}


    def require_training_file(path):
        if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
            raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


    def write_table(path, fields, rows):
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


    import os, sys, time, json, re, logging, platform, random
    from collections import Counter
    from pathlib import Path
    import numpy as np, pandas as pd
    import gensim
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE


    SEED = 42
    # gensim 的初始化依赖进程级字符串哈希，必须在启动内核前设置 PYTHONHASHSEED 才能逐位复现
    assert os.environ.get("PYTHONHASHSEED") == str(SEED), "请用 PYTHONHASHSEED=42 启动 Python"
    random.seed(SEED); np.random.seed(SEED)

    TRAIN_CSV = Path("data/train_sample.csv")
    EXCLUDE = [Path("splits/dev.csv"), Path("splits/test.csv")]
    OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
    logging.basicConfig(filename=OUT / "training.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)

    CONTROLLED = dict(vector_size=128, epochs=10, min_count=2, sg=0, seed=SEED, workers=1,
                      shrink_windows=False, alpha=0.025, min_alpha=0.0001, negative=5, hs=0, sample=1e-3)
    WINDOWS = [2, 5]
    pd.set_option("display.width", 200)
    print("python", platform.python_version(), "| gensim", gensim.__version__, "| numpy", np.__version__,
          "| PYTHONHASHSEED", os.environ["PYTHONHASHSEED"])
    print(CONTROLLED)

    # 基础停用词表（不含否定词）
    STOPWORDS = frozenset('''
    a an the and or but if then so as of at by for with about into onto from to in on over under
    up down out off than too very s t can will just should would could i me my myself we our ours
    you your yours he him his she her hers it its itself they them their theirs what which who whom
    this that these those am is are was were be been being have has had having do does did doing
    there here when where why how all any both each few more most other some such only own same
    '''.split())
    NEGATIONS = {"not", "no", "never", "nor"}
    assert not (STOPWORDS & NEGATIONS)

    def preprocess(text):
        return [w for w in tokenize(text) if w not in STOPWORDS]

    print(preprocess("This phone is NOT good — the battery <b>doesn't</b> last & it's very hot!"))

    rows = list(read_reviews(TRAIN_CSV))
    keys = [r.key() for r in rows]
    excluded = exclusion_keys(EXCLUDE)
    overlap = len(set(keys) & excluded)
    dupes = len(keys) - len(set(keys))
    assert overlap == 0 and dupes == 0, "训练集与 dev/test 重叠或存在重复，禁止训练"

    raw_tokens = [r.tokens() for r in rows]
    corpus = [preprocess(r.title + " " + r.text) for r in rows]
    counts = Counter(w for s in corpus for w in s)
    vocab_kept = {w for w, c in counts.items() if c >= CONTROLLED["min_count"]}

    corpus_stats = {
        "训练评论数": len(rows),
        "标签分布(1=负,2=正)": dict(sorted(Counter(r.label for r in rows).items())),
        "与dev/test重叠条数": overlap, "重复条数": dupes,
        "原始Token数(去标点后)": sum(map(len, raw_tokens)),
        "去停用词后有效Token数": sum(map(len, corpus)),
        "不同词数(过滤前)": len(counts),
        f"词表大小(min_count≥{CONTROLLED['min_count']})": len(vocab_kept),
        "被过滤的低频词数": len(counts) - len(vocab_kept),
        "保留词覆盖的Token比例": round(sum(counts[w] for w in vocab_kept) / sum(counts.values()), 4),
        "训练集SHA256": sha256(TRAIN_CSV)[:16] + "…",
    }
    pd.Series(corpus_stats, name="value").to_frame()

    class EpochLoss(CallbackAny2Vec):
        def __init__(self): self.prev, self.losses = 0.0, []
        def on_epoch_end(self, model):
            cum = model.get_latest_training_loss()
            self.losses.append(cum - self.prev); self.prev = cum

    def train(window):
        cb = EpochLoss()
        model = Word2Vec(window=window, **{k: v for k, v in CONTROLLED.items() if k != "epochs"})
        t0 = time.perf_counter()
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count, epochs=CONTROLLED["epochs"],
                    compute_loss=True, callbacks=[cb])
        return model, time.perf_counter() - t0, cb.losses

    models, comparison, loss_curves = {}, [], {}
    for w in WINDOWS:
        logging.info("==== training window=%d ====", w)
        m, secs, losses = train(w)
        models[w], loss_curves[w] = m, losses
        comparison.append({"model": f"{'A' if w == 2 else 'B'} (window={w})", "window": w,
                           "algorithm": "CBOW", "vector_size": m.vector_size, "epochs": m.epochs,
                           "vocab_size": len(m.wv), "train_seconds": round(secs, 3),
                           "loss_epoch1": round(losses[0]), "loss_epoch10": round(losses[-1]),
                           "loss_drop_%": round(100 * (1 - losses[-1] / losses[0]), 1)})
        print(f"window={w}: vocab={len(m.wv)}, {secs:.2f}s, per-epoch loss:", [round(x) for x in losses])

    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(OUT / "comparison.csv", index=False)
    comparison_df

    fig, ax = plt.subplots(figsize=(7, 4))
    for w in WINDOWS:
        ax.plot(range(1, 11), loss_curves[w], marker="o", label=f"window={w}")
    ax.set_xlabel("epoch"); ax.set_ylabel("training loss (per epoch)"); ax.set_title("Convergence (CBOW)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "loss_curve.png", dpi=150); plt.close()
    print("注意：window=5 每个中心词的上下文更多，单轮损失量级不同；损失大小不能直接比较语义质量，只看各自是否趋于平稳。")

    # 可复现性核验：用相同参数重新训练 window=5，向量应逐位一致
    m_check, _, _ = train(5)
    print("重复训练 window=5 向量逐位一致：", np.array_equal(m_check.wv.vectors, models[5].wv.vectors))
    del m_check

    # 计时稳健性：首次训练包含 Cython/BLAS 预热，单次耗时不可靠 → 交替重复 3 次取中位数
    times = {w: [] for w in WINDOWS}
    for rep in range(3):
        for w in WINDOWS:
            times[w].append(train(w)[1])
    comparison_df["first_run_s"] = comparison_df.pop("train_seconds")
    comparison_df["median_of_3_s"] = [round(float(np.median(times[w])), 3) for w in WINDOWS]
    comparison_df["all_reruns_s"] = [str([round(t, 2) for t in times[w]]) for w in WINDOWS]
    comparison_df.to_csv(OUT / "comparison.csv", index=False)
    comparison_df

    PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"), ("expensive", "cheap"), ("screen", "battery")]

    def cos(u, v): return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    pair_rows = []
    for a, b in PAIRS:
        row = {"word pair": f"{a} – {b}", "freq": f"{counts[a]} / {counts[b]}"}
        for w in WINDOWS:
            wv = models[w].wv
            if a in wv and b in wv:
                s = float(wv.similarity(a, b))
                assert abs(s - cos(wv[a], wv[b])) < 1e-5     # 与手写公式一致
                row[f"window={w}"] = round(s, 4)
            else:
                row[f"window={w}"] = "OOV"
        pair_rows.append(row)
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df["Δ(5−2)"] = [round(r["window=5"] - r["window=2"], 4) if "OOV" not in (r["window=2"], r["window=5"]) else "" for r in pair_rows]
    pairs_df.to_csv(OUT / "word_pairs.csv", index=False)
    pairs_df

    GIVEN = ["good", "bad", "great", "phone", "battery"]
    MINE = ["book", "movie", "love", "price", "boring"]
    QUERIES = GIVEN + MINE
    print({q: counts[q] for q in QUERIES})

    nb_rows, side = [], []
    for q in QUERIES:
        tops = {}
        for w in WINDOWS:
            if q not in models[w].wv:
                tops[w] = []; nb_rows.append({"window": w, "query": q, "rank": "", "neighbor": "OOV", "similarity": ""}); continue
            tops[w] = models[w].wv.most_similar(q, topn=5)
            nb_rows += [{"window": w, "query": q, "rank": i, "neighbor": n, "similarity": round(s, 4)}
                        for i, (n, s) in enumerate(tops[w], 1)]
        s2, s5 = {n for n, _ in tops[2]}, {n for n, _ in tops[5]}
        side.append({"query": q, "group": "指定" if q in GIVEN else "自选",
                     "window=2 Top-5": ", ".join(f"{n}({s:.2f})" for n, s in tops[2]),
                     "window=5 Top-5": ", ".join(f"{n}({s:.2f})" for n, s in tops[5]),
                     "共同近邻": len(s2 & s5)})
    pd.DataFrame(nb_rows).to_csv(OUT / "neighbors.csv", index=False)
    neighbors_df = pd.DataFrame(side)
    neighbors_df.to_csv(OUT / "neighbors_side_by_side.csv", index=False)
    with pd.option_context("display.max_colwidth", None):
        print(neighbors_df.to_string(index=False))

    HANDOFF = OUT / "window_5"; HANDOFF.mkdir(exist_ok=True)
    m5 = models[5]
    words = ["<PAD>", "<UNK>"] + m5.wv.index_to_key
    E = np.zeros((len(words), m5.vector_size), dtype=np.float32)
    E[1] = np.random.default_rng(SEED).normal(0, 0.05, m5.vector_size)
    E[2:] = m5.wv.vectors
    np.save(HANDOFF / "embedding.npy", E, allow_pickle=False)
    write_json(HANDOFF / "vocab.json", {"pad_id": 0, "unk_id": 1, "vector_size": m5.vector_size,
               "id_to_token": words, "token_to_id": {w: i for i, w in enumerate(words)}})
    write_json(HANDOFF / "preprocessing.json", {**PREPROCESSING, "remove_stopwords": True,
               "stopwords": sorted(STOPWORDS), "kept_negations": sorted(NEGATIONS),
               "usage": "tokens = [w for w in lab_common.tokenize(title + ' ' + text) if w not in stopwords]"})
    m5.save(str(HANDOFF / "word2vec.model")); m5.wv.save(str(HANDOFF / "vectors.kv"))
    models[2].wv.save(str(OUT / "window_2_vectors.kv"))
    write_json(OUT / "run_manifest.json", {"train_csv": str(TRAIN_CSV), "train_sha256": sha256(TRAIN_CSV),
               "exclusion_files": {p.name: sha256(p) for p in EXCLUDE}, "overlap": overlap,
               "controlled": CONTROLLED, "windows": WINDOWS, "python": platform.python_version(),
               "gensim": gensim.__version__, "numpy": np.__version__, "pythonhashseed": os.environ["PYTHONHASHSEED"],
               "corpus_stats": {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in corpus_stats.items()}})
    for p in sorted(HANDOFF.iterdir()): print(f"{p.name:<20} {p.stat().st_size/1024:8.1f} KB")

    # 交接自检：模拟实验 2 的加载方式，验证矩阵与词表逐行对应
    from gensim.models import KeyedVectors
    E2 = np.load(HANDOFF / "embedding.npy", allow_pickle=False)
    V = json.load(open(HANDOFF / "vocab.json", encoding="utf-8"))
    P = json.load(open(HANDOFF / "preprocessing.json", encoding="utf-8"))
    kv = KeyedVectors.load(str(HANDOFF / "vectors.kv"))
    assert E2.shape == (len(V["id_to_token"]), V["vector_size"]) and E2.dtype == np.float32
    assert not E2[0].any()
    assert all(np.array_equal(E2[V["token_to_id"][w]], kv[w]) for w in kv.index_to_key)
    sw = set(P["stopwords"])
    ids = [V["token_to_id"].get(t, V["unk_id"]) for t in tokenize("This is NOT a good phone, the battery died") if t not in sw]
    print("embedding:", E2.shape, E2.dtype, "| 示例 ids:", ids, "→", [V["id_to_token"][i] for i in ids])
    print("交接文件自检通过 ✓")

import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
import scipy.sparse as sp
from indicnlp.tokenize import indic_tokenize
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.preprocessing import normalize

import translit

HERE = os.path.dirname(os.path.abspath(__file__))
K = 10
NMF_K = 12
SEED = 0
MIN_DF = 5
TRANSLIT_MAX_RANK = 10
TRANSLIT_MAX_RANKSUM = 150
N_TOP_WORDS = 20
WORD_MIN_DF = 20
RELEVANCE_LAMBDA = 0.4

def load_stopwords(path):
    sw = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.lower().strip()
            if w:
                sw.add(w)
    return sw


def load_docs(path):
    ids, texts, langs = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ids.append(d["id"])
            texts.append((d["title"].strip() + " " + d["text"].strip())
                         .replace("\n", " ").replace("\r", " "))
            langs.append("hi" if d["language"] == "Hindi" else "en")
    return ids, texts, langs


def tokenize(text, lang, stopwords):
    out = []
    for raw in indic_tokenize.trivial_tokenize(text, lang=lang):
        t = raw.lower().strip()
        if len(t) >= 3 and t not in stopwords and any(c.isalpha() for c in t):
            out.append(t)
    return out


def is_devanagari(w):
    return any("ऀ" <= ch <= "ॿ" for ch in w)


def load_lexicon(path):
    lex = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2 or " " in parts[0].strip():
                continue
            hi, en = parts[0].strip(), parts[1].strip().lower().split()
            if hi and en:
                lex.setdefault(hi, [])
                lex[hi].extend(e for e in en if e not in lex[hi])
    return lex

def concept_counts(tokens, lang, mapping):
    """Bag of English concepts for one document (Hindi tokens are translated;
    Latin tokens inside Hindi documents are kept as-is)."""
    c = Counter()
    if lang == "en":
        c.update(tokens)
        return c
    for t in tokens:
        tgt = mapping.get(t)
        if tgt is not None:
            w = 1.0 / len(tgt)
            for e in tgt:
                c[e] += w
        elif t.isascii():
            c[t] += 1.0
    return c


class ConceptSpace:
    """Shared concept vocabulary + per-language IDF / scaling."""

    def fit(self, counts, langs):
        langs = np.asarray(langs)
        dfs = {L: Counter() for L in ("en", "hi")}
        for c, L in zip(counts, langs):
            dfs[L].update(c.keys())
        vocab = sorted(w for w in dfs["en"]
                       if dfs["en"][w] >= MIN_DF and dfs["hi"].get(w, 0) >= MIN_DF)
        self.vocab = vocab
        self.index = {w: i for i, w in enumerate(vocab)}
        self.idf = {}
        for L in ("en", "hi"):
            n = int((langs == L).sum())
            df = np.array([dfs[L][w] for w in vocab], dtype=np.float64)
            self.idf[L] = np.log((1.0 + n) / (1.0 + df)) + 1.0
        X = self._raw(counts, langs)
        self.scale = {}
        for L in ("en", "hi"):
            m = np.asarray(X[langs == L].mean(axis=0)).ravel()
            self.scale[L] = m
        target = np.sqrt(self.scale["en"] * self.scale["hi"])
        for L in ("en", "hi"):
            s = np.zeros_like(target)
            nz = self.scale[L] > 0
            s[nz] = target[nz] / self.scale[L][nz]
            self.scale[L] = s
        return self

    def _raw(self, counts, langs):
        rows, cols, vals = [], [], []
        for j, (c, L) in enumerate(zip(counts, langs)):
            idf = self.idf[L]
            for w, v in c.items():
                i = self.index.get(w)
                if i is not None:
                    rows.append(j)
                    cols.append(i)
                    vals.append((1.0 + np.log(v)) * idf[i] if v >= 1 else v * idf[i])
        X = sp.csr_matrix((vals, (rows, cols)), shape=(len(counts), len(self.vocab)),
                          dtype=np.float64)
        return normalize(X)

    def transform(self, counts, langs):
        is_hi = (np.asarray(langs) == "hi").astype(np.int64)
        X = self._raw(counts, langs)
        scale = np.vstack([self.scale["en"], self.scale["hi"]])
        row_of = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        X.data *= scale[is_hi[row_of], X.indices]
        X.eliminate_zeros()
        return normalize(X)

def word_vectors(Z, tok_lists, langs, lang):
    """Centroid (in doc space Z) of the documents containing each word."""
    sums, cnt = {}, Counter()
    for j, (tk, L) in enumerate(zip(tok_lists, langs)):
        if L != lang:
            continue
        for w in set(tk):
            cnt[w] += 1
    keep = {w for w, c in cnt.items() if c >= MIN_DF}
    widx = {w: i for i, w in enumerate(sorted(keep))}
    rows, cols = [], []
    for j, (tk, L) in enumerate(zip(tok_lists, langs)):
        if L != lang:
            continue
        for w in set(tk):
            i = widx.get(w)
            if i is not None:
                rows.append(i)
                cols.append(j)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(widx), len(tok_lists)))
    A = normalize(A, norm="l1")
    return widx, normalize(A @ Z), cnt


def expand_with_transliterations(tok_lists, langs, lexicon):
    """Add phonetic Hindi->English matches confirmed in a lexicon-only LSI space."""
    counts = [concept_counts(t, L, lexicon) for t, L in zip(tok_lists, langs)]
    space = ConceptSpace().fit(counts, langs)
    X = space.transform(counts, langs)
    Z = TruncatedSVD(n_components=100, random_state=SEED).fit_transform(X)
    langs_a = np.asarray(langs)
    for L in ("en", "hi"):
        Z[langs_a == L] -= Z[langs_a == L].mean(axis=0)
    Z = normalize(Z)
    hidx, hvec, hdf = word_vectors(Z, tok_lists, langs, "hi")
    eidx, evec, edf = word_vectors(Z, tok_lists, langs, "en")
    hi_df = {w: hdf[w] for w in hidx if is_devanagari(w)}
    en_df = {w: edf[w] for w in eidx}
    cands = sorted(translit.match_transliterations(hi_df, en_df, skip=set(lexicon)).items())
    added = {}
    for s in range(0, len(cands), 512):
        chunk = cands[s:s + 512]
        H = hvec[[hidx[h] for h, _ in chunk]]
        E = evec[[eidx[e] for _, e in chunk]]
        pair = np.sum(H * E, axis=1)
        r1 = ((H @ evec.T) > pair[:, None]).sum(axis=1) + 1
        r2 = ((E @ hvec.T) > pair[:, None]).sum(axis=1) + 1
        for (h, e), a, b in zip(chunk, r1, r2):
            if min(a, b) <= TRANSLIT_MAX_RANK and a + b <= TRANSLIT_MAX_RANKSUM:
                added[h] = [e]
    mapping = dict(lexicon)
    mapping.update(added)
    return mapping, added

class CrossLingualTopicModel:
    def fit(self, tok_lists, langs, lexicon):
        self.mapping, self.added = expand_with_transliterations(tok_lists, langs, lexicon)
        counts = [concept_counts(t, L, self.mapping) for t, L in zip(tok_lists, langs)]
        self.space = ConceptSpace().fit(counts, langs)
        X = self.space.transform(counts, langs)
        self.nmf = NMF(n_components=NMF_K, init="nndsvd", random_state=SEED, max_iter=400,
                       tol=1e-4)
        W = self.nmf.fit_transform(X)
        self.groups = merge_components(W, K)
        self.W_train = self._merge(W)
        self._topic_words(tok_lists, langs, self.W_train)
        la = np.asarray(langs)
        theta = normalize(self.W_train, norm="l1")
        self.prior = {L: theta[la == L].mean(axis=0) for L in ("en", "hi")}
        return self

    def _merge(self, W):
        return np.stack([W[:, g].sum(axis=1) for g in self.groups], axis=1)

    def doc_topics(self, tok_lists, langs):
        counts = [concept_counts(t, L, self.mapping) for t, L in zip(tok_lists, langs)]
        X = self.space.transform(counts, langs)
        W = self._merge(self.nmf.transform(X))
        for j in np.where(W.sum(axis=1) == 0)[0]:
            W[j] = 1e-9 * self.prior[langs[j]]
        return W

    def _topic_words(self, tok_lists, langs, W):
        theta = normalize(W, norm="l1")
        self.words = {}
        for L in ("en", "hi"):
            idx = [j for j, l in enumerate(langs) if l == L]
            df = Counter()
            for j in idx:
                df.update(set(tok_lists[j]))
            vocab = sorted(w for w, c in df.items() if c >= WORD_MIN_DF)
            vi = {w: i for i, w in enumerate(vocab)}
            rows, cols, vals = [], [], []
            for r, j in enumerate(idx):
                for w, v in Counter(tok_lists[j]).items():
                    i = vi.get(w)
                    if i is not None:
                        rows.append(r)
                        cols.append(i)
                        vals.append(float(v))
            X = normalize(sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), len(vocab))),
                          norm="l1")
            pwc = np.asarray(X.T @ theta[idx])
            pwc /= pwc.sum(axis=0, keepdims=True)
            pw = np.asarray(X.sum(axis=0)).ravel()
            pw /= pw.sum()
            R = (RELEVANCE_LAMBDA * np.log(pwc + 1e-12)
                 + (1 - RELEVANCE_LAMBDA) * np.log((pwc + 1e-12) / pw[:, None]))
            self.words[L] = [[vocab[i] for i in np.argsort(-R[:, c], kind="stable")[:N_TOP_WORDS]]
                             for c in range(K)]

    def topic_rows(self):
        rows = []
        for c in range(K):
            en, hi = self.words["en"][c], self.words["hi"][c]
            row = []
            for a, b in zip(en, hi):
                row.extend([a, b])
            rows.append(row[:N_TOP_WORDS])
        return rows


def merge_components(W, k):
    if W.shape[1] == k:
        return [[c] for c in range(k)]
    lab = AgglomerativeClustering(n_clusters=k, metric="cosine",
                                  linkage="average").fit(normalize(W.T)).labels_
    groups = [sorted(int(c) for c in np.where(lab == g)[0]) for g in range(k)]
    mass = [W[:, g].sum() for g in groups]
    return [groups[i] for i in np.argsort(-np.asarray(mass), kind="stable")]


def top3(W):
    return np.argsort(-W, axis=1, kind="stable")[:, :3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--stopwords_path", required=True)
    ap.add_argument("--output_folder_path", required=True)
    ap.add_argument("--lexicon_path", default=os.path.join(HERE, "lexicon_hi_en.tsv"),
                    help="Path to the Hindi–English TSV lexicon")
    args = ap.parse_args()
    os.makedirs(args.output_folder_path, exist_ok=True)

    sw = load_stopwords(args.stopwords_path)
    lexicon = load_lexicon(args.lexicon_path)

    _, tr_texts, tr_langs = load_docs(args.train_path)
    tr_toks = [tokenize(s, L, sw) for s, L in zip(tr_texts, tr_langs)]
    del tr_texts
    model = CrossLingualTopicModel().fit(tr_toks, tr_langs, lexicon)

    ids, te_texts, te_langs = load_docs(args.data_path)
    te_toks = [tokenize(s, L, sw) for s, L in zip(te_texts, te_langs)]
    W = model.doc_topics(te_toks, te_langs)

    with open(os.path.join(args.output_folder_path, "topics_C.csv"), "w",
              encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(model.topic_rows())
    t3 = top3(W)
    with open(os.path.join(args.output_folder_path, "doc_topics_C.csv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for doc_id, r in zip(ids, t3):
            w.writerow([doc_id] + [int(x) for x in r])


if __name__ == "__main__":
    main()

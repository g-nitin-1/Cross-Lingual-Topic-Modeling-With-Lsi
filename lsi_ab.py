import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
import scipy.sparse as sp
from indicnlp.tokenize import indic_tokenize
from sklearn.decomposition import TruncatedSVD

K = 20
TOP_WORDS = 20
TOP_TOPICS = 5


def load_stopwords(path):
    stopwords = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.lower().strip()
            if w:
                stopwords.add(w)
    return stopwords


def load_docs(path):
    """Return (ids, doc_texts, lang_codes) in file order."""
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
    for raw_tok in indic_tokenize.trivial_tokenize(text, lang=lang):
        t = raw_tok.lower().strip()
        if len(t) >= 3 and t not in stopwords and any(c.isalpha() for c in t):
            out.append(t)
    return out


def build_tfidf(texts, langs, stopwords):
    """Build the |V| x N column-l2-normalised TF-IDF matrix (CSR, float64)."""
    doc_counts = [Counter(tokenize(s, lc, stopwords)) for s, lc in zip(texts, langs)]

    vocab_set = set()
    for c in doc_counts:
        vocab_set.update(c)
    vocab_list = sorted(vocab_set)
    word2idx = {w: i for i, w in enumerate(vocab_list)}

    rows, cols, vals = [], [], []
    for j, c in enumerate(doc_counts):
        rows.extend(word2idx[w] for w in c)
        cols.extend([j] * len(c))
        vals.extend(c.values())
    V, N = len(vocab_list), len(texts)
    tf = sp.csr_matrix((np.asarray(vals, dtype=np.float64),
                        (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
                       shape=(V, N), dtype=np.float64)
    tf.sum_duplicates()
    tf.sort_indices()

    df = np.diff(tf.indptr).astype(np.float64)  # each (word, doc) pair stored once
    idf = np.log((1.0 + N) / (1.0 + df)) + 1.0

    W = sp.diags(idf).dot(tf).tocsc()
    norms = np.sqrt(np.asarray(W.multiply(W).sum(axis=0)).ravel())
    inv = np.zeros_like(norms)
    nz = norms > 0
    inv[nz] = 1.0 / norms[nz]
    M = W.dot(sp.diags(inv)).tocsr().astype(np.float64)
    M.sort_indices()
    return M, vocab_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--stopwords_path", required=True)
    ap.add_argument("--output_folder_path", required=True)
    args = ap.parse_args()
    os.makedirs(args.output_folder_path, exist_ok=True)

    stopwords = load_stopwords(args.stopwords_path)
    ids, texts, langs = load_docs(args.data_path)
    M, vocab_list = build_tfidf(texts, langs, stopwords)
    del texts

    # Part A
    svd = TruncatedSVD(n_components=K, random_state=42)
    U_sigma = svd.fit_transform(M)
    D = svd.singular_values_
    U = U_sigma / D
    Vt = svd.components_
    np.save(os.path.join(args.output_folder_path, "U.npy"), U.astype(np.float64))
    np.save(os.path.join(args.output_folder_path, "D.npy"), D.astype(np.float64))
    np.save(os.path.join(args.output_folder_path, "Vt.npy"), Vt.astype(np.float64))

    # Part B
    with open(os.path.join(args.output_folder_path, "top_words_B.csv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for c in range(K):
            top = np.argsort(-np.abs(U[:, c]), kind="stable")[:TOP_WORDS]
            w.writerow([vocab_list[i] for i in top])

    top_topics = np.argsort(-np.abs(Vt), axis=0, kind="stable")[:TOP_TOPICS, :]
    with open(os.path.join(args.output_folder_path, "doc_topics_B.csv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for j, doc_id in enumerate(ids):
            w.writerow([doc_id] + [int(t) for t in top_topics[:, j]])


if __name__ == "__main__":
    main()

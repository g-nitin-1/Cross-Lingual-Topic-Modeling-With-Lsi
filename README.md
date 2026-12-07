# Cross-Lingual Topic Modeling with LSI

This project finds topics in English and Hindi news from a processed XLSum corpus. The first experiment uses latent semantic indexing (LSI) to analyze a sparse term–document matrix. The second aligns Hindi and English terms in a shared concept space to find topics that span both languages.

## Code and methods

| Script | What it does |
| --- | --- |
| [`lsi_ab.py`](lsi_ab.py) | Builds a column-normalized TF-IDF matrix, fits a 20-component truncated singular value decomposition (SVD), and ranks words and document topics by loading magnitude. |
| [`lsi_c.py`](lsi_c.py) | Aligns terms with a Hindi–English lexicon and transliteration. Fits non-negative matrix factorization (NMF), merges components into ten shared topics, and assigns topics to a separate split. |
| [`translit.py`](translit.py) | Provides phonetic matching utilities for proposing Hindi–English word pairs. |

## Run the project

Install dependencies with `python -m pip install -r requirements.txt`, or use the [Conda environment file](requirements.yml). Provide the corpus and supporting files separately.

- The corpus uses UTF-8 JSONL with fields `id`, `language`, `title`, and `text`. Set `language` to `English` or `Hindi`. The tokenizer joins each title to its article body.
- The stopword file has one word per line.
- The lexicon is UTF-8 TSV with one Hindi token in the first column and one or more space-separated English equivalents in the second.

~~~bash
python lsi_ab.py --data_path data/train.jsonl --stopwords_path data/stopwords.txt \
  --output_folder_path outputs/lsi
python lsi_c.py --train_path data/train.jsonl --data_path data/test.jsonl \
  --stopwords_path data/stopwords.txt --lexicon_path data/lexicon_hi_en.tsv \
  --output_folder_path outputs/cross_lingual
~~~

`lsi_ab.py` saves `U.npy`, `D.npy`, and `Vt.npy`, plus topics and word rankings in `doc_topics_B.csv` and `top_words_B.csv`. `lsi_c.py` writes bilingual topic words to `topics_C.csv` and the top three topic IDs for each input document to `doc_topics_C.csv`. The training data needs enough documents and vocabulary for the fixed component counts. The cross-lingual model also needs examples in both languages.

## Results

All **10 topics** included both languages. Hindi articles accounted for **36% to 67%** per topic. Reported NPMI topic coherence was **0.276** for English and **0.356** for Hindi. The [project report](report.pdf) explains the evaluation and lists the topics and their top words.

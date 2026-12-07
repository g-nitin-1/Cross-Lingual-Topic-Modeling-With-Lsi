import re
_HI_CONS = {
    "क": "K", "ख": "K", "क़": "K", "ख़": "K", "ग": "G", "घ": "G", "ग़": "G", "ङ": "N",
    "च": "C", "छ": "C", "ज": "J", "झ": "J", "ज़": "Z", "ञ": "N",
    "ट": "T", "ठ": "T", "ड": "D", "ढ": "D", "ड़": "R", "ढ़": "R", "ण": "N",
    "त": "T", "थ": "T", "द": "D", "ध": "D", "न": "N",
    "प": "P", "फ": "P", "फ़": "P", "ब": "B", "भ": "B", "म": "M",
    "य": "Y", "र": "R", "ल": "L", "व": "V", "श": "S", "ष": "S", "स": "S", "ह": "",
}
_HI_VOWEL = {
    "अ": "a", "आ": "a", "ा": "a", "इ": "i", "ई": "i", "ि": "i", "ी": "i",
    "उ": "u", "ऊ": "u", "ु": "u", "ू": "u", "ए": "e", "े": "e", "ऐ": "e", "ै": "e",
    "ओ": "o", "ो": "o", "औ": "o", "ौ": "o", "ऑ": "o", "ॉ": "o", "ऋ": "r", "ृ": "r",
}
_NASAL = {"ं": "N", "ँ": "N"}
_NUKTA = "़"


def hi_key(word):
    """Consonant skeleton of a Devanagari word."""
    out = []
    i = 0
    while i < len(word):
        ch = word[i]
        if i + 1 < len(word) and word[i + 1] == _NUKTA:
            ch = ch + _NUKTA
            i += 1
        if ch in _HI_CONS:
            out.append(_HI_CONS[ch])
        elif ch in _NASAL:
            out.append("N")
        elif ch in _HI_VOWEL and _HI_VOWEL[ch] == "r":
            out.append("R")
        i += 1
    return _squash("".join(out))


_EN_RULES = [
    (r"ph", "P"), (r"gh", "G"), (r"ck", "K"), (r"ch", "C"), (r"sh", "S"), (r"th", "T"),
    (r"x", "KS"), (r"qu", "KV"), (r"q", "K"),
    (r"c(?=[eiy])", "S"), (r"c", "K"), (r"g(?=[eiy])", "J"),
    (r"wh", "V"), (r"w", "V"), (r"v", "V"), (r"f", "P"), (r"z", "Z"),
    (r"k", "K"), (r"g", "G"), (r"j", "J"), (r"t", "T"), (r"d", "D"), (r"n", "N"),
    (r"p", "P"), (r"b", "B"), (r"m", "M"), (r"r", "R"), (r"l", "L"), (r"s", "S"),
    (r"y", "Y"), (r"h", ""),
]
_EN_RE = re.compile("|".join(f"(?P<g{i}>{p})" for i, (p, _) in enumerate(_EN_RULES)))


def en_key(word):
    """Consonant skeleton of a Latin-script word (vowels dropped)."""
    out = []
    for m in _EN_RE.finditer(word.lower()):
        out.append(_EN_RULES[int(m.lastgroup[1:])][1])
    return _squash("".join(out))


def _squash(key):
    key = key.replace("Z", "S").replace("Y", "")
    return re.sub(r"(.)\1+", r"\1", key)


_HI_INITIAL_VOWELS = set("अआइईउऊएऐओऔऑऋ")


def _vowel_initial_agrees(hi_word, en_word):
    return (hi_word[0] in _HI_INITIAL_VOWELS) == (en_word[0] in "aeiou")


def match_transliterations(hi_df, en_df, min_key=3, max_ratio=20.0, skip=()):
    """Return {hindi_word: english_word} candidate pairs with equal consonant keys.

    hi_df / en_df: dict word -> document frequency (within its language).
    Among English words sharing a key, the most frequent one is taken, and only
    if it dominates the runner-up 3:1. Candidates are later verified semantically.
    """
    by_key = {}
    for w, c in en_df.items():
        if not w.isascii() or not w.isalpha():
            continue
        k = en_key(w)
        if len(k) >= min_key:
            by_key.setdefault(k, []).append((c, w))
    best = {}
    for k, lst in by_key.items():
        lst.sort(reverse=True)
        if len(lst) == 1 or lst[0][0] >= 3 * lst[1][0]:
            best[k] = lst[0]
    out = {}
    for w, c in hi_df.items():
        if w in skip:
            continue
        k = hi_key(w)
        if len(k) < min_key or k not in best:
            continue
        ce, we = best[k]
        if _vowel_initial_agrees(w, we) and max(c, ce) / max(1, min(c, ce)) <= max_ratio:
            out[w] = we
    return out

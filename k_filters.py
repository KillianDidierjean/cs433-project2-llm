import os
import hashlib

_SCORES = {}

def _get_score(document: str) -> float:
    if not _SCORES:
        path = f"{os.environ['NANOCHAT_BASE_DIR']}/scores/cp_edu.tsv"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                h, s = line.split("\t")
                _SCORES[h] = float(s)
    doc_id = hashlib.blake2b(document.encode("utf-8"), digest_size=8).hexdigest()
    return _SCORES.get(doc_id, 0.0)

def cp_edu_ge25(document, record) -> bool:
    return _get_score(document) >= 2.5

def cp_edu_ge30(document, record) -> bool:
    return _get_score(document) >= 3.0
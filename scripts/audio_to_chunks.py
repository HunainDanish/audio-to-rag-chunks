"""Audio/video -> sentence-aware overlapping chunks with embeddings (JSONL).

Usage:
  python audio_to_chunks.py ep01.mp3 ep02.mp4 --out chunks.jsonl --language ur --model large-v3
  python audio_to_chunks.py --load chunks.jsonl --query "what did they say about budgets?"
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

SENT_END = re.compile(r"[.?!۔؟]$")


def transcribe(path, model_name, language, device):
    from faster_whisper import WhisperModel

    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute)
    segments, info = model.transcribe(
        str(path),
        language=None if language == "auto" else language,
        word_timestamps=True,
        vad_filter=True,  # decode utterance-sized pieces; needed for short-clip fine-tunes
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            t = w.word.strip()
            if t:
                words.append({"w": t, "start": w.start, "end": w.end})
    return words, info.language


def sentences(words, pause_s=0.8):
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99
        if SENT_END.search(w["w"]) or gap >= pause_s:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def chunk(sents, size, overlap, max_words):
    chunks, i = [], 0
    while i < len(sents):
        cur, n, j = [], 0, i
        while j < len(sents) and (n == 0 or n + len(sents[j]) <= size):
            cur.append(sents[j])
            n += len(sents[j])
            j += 1
        # hard cap: split an oversized single sentence into pieces
        flat = [w for s in cur for w in s]
        for k in range(0, len(flat), max_words):
            piece = flat[k:k + max_words]
            chunks.append(piece)
        if j >= len(sents):
            break
        # step back whole sentences to create the overlap
        back, ov = j, 0
        while back - 1 > i and ov + len(sents[back - 1]) <= overlap:
            back -= 1
            ov += len(sents[back])
        i = back
    return chunks


def embed(texts, model_name, device):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_name, device=device)
    return m.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=True)


def merge_neighbours(rows, vecs, hi, lo):
    merged, out_rows, out_vecs = 0, [], []
    for r, v in zip(rows, vecs):
        if out_rows and out_rows[-1]["source"] == r["source"]:
            sim = float(np.dot(out_vecs[-1], v))
            if sim >= hi:
                p = out_rows[-1]
                p["start"], p["end"] = min(p["start"], r["start"]), max(p["end"], r["end"])
                p["merged_from"].append(r["id"])
                merged += 1
                continue
            if sim >= lo:
                r["review"] = True
        out_rows.append(r)
        out_vecs.append(v)
    return out_rows, out_vecs, merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--out", default="chunks.jsonl")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--chunk-words", type=int, default=120)
    ap.add_argument("--overlap-words", type=int, default=30)
    ap.add_argument("--max-words", type=int, default=180)
    ap.add_argument("--merge-threshold", type=float, default=0.92)
    ap.add_argument("--review-low", type=float, default=0.85)
    ap.add_argument("--load", help="existing chunks.jsonl to search")
    ap.add_argument("--query")
    a = ap.parse_args()

    if a.load:
        rows = [json.loads(l) for l in open(a.load, encoding="utf-8")]
        vecs = np.array([r["embedding"] for r in rows])
    else:
        rows, texts = [], []
        for path in map(Path, a.inputs):
            words, lang = transcribe(path, a.model, a.language, a.device)
            for n, piece in enumerate(chunk(sentences(words), a.chunk_words, a.overlap_words, a.max_words)):
                text = " ".join(w["w"] for w in piece)
                cid = f"{path.stem}-{n:04d}"
                rows.append({"id": cid, "source": path.name, "start": round(piece[0]["start"], 2),
                             "end": round(piece[-1]["end"], 2), "text": text, "words": len(piece),
                             "language": lang, "merged_from": [cid], "review": False})
                texts.append(text)
            print(f"{path.name}: {len(words)} words")
        vecs = embed(texts, a.embed_model, a.device)
        rows, vecs, merged = merge_neighbours(rows, list(vecs), a.merge_threshold, a.review_low)
        with open(a.out, "w", encoding="utf-8") as f:
            for r, v in zip(rows, vecs):
                f.write(json.dumps({**r, "embedding": [round(float(x), 5) for x in v]}, ensure_ascii=False) + "\n")
        flagged = sum(r["review"] for r in rows)
        print(f"{len(rows)} chunks -> {a.out} ({merged} merged, {flagged} flagged for review)")
        vecs = np.array(vecs)

    if a.query:
        q = embed([a.query], a.embed_model, a.device)[0]
        scores = vecs @ q
        for i in np.argsort(-scores)[:5]:
            r = rows[i]
            print(f"{scores[i]:.3f}  {r['source']} {r['start']:.0f}-{r['end']:.0f}s  {r['text'][:160]}")


if __name__ == "__main__":
    main()

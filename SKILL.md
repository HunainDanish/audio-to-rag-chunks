---
name: audio-to-rag-chunks
description: Turn podcasts, interviews, lectures or meeting recordings (including Urdu, Hindi and code-switched English) into timestamped, sentence-aware, overlapping chunks with embeddings, ready for a RAG or semantic-search index. Use when the user wants to transcribe audio/video and make it searchable, build a knowledge base from recordings, or chunk and embed transcripts.
---

# Audio to RAG chunks

Build a searchable knowledge base from recordings: transcribe with Whisper, split into whole sentences,
group them into overlapping chunks that keep exact start/end times, embed every chunk, and merge
near-duplicate neighbours. The output is a JSONL file the user can load into any vector store
(pgvector, Chroma, Qdrant, FAISS, SQLite).

## When to use

- "Make this podcast / lecture / meeting folder searchable"
- "Transcribe these recordings and build a RAG index"
- "Chunk this transcript for embeddings" (skip step 2 if a transcript with timestamps already exists)

## Steps

1. **Check inputs.** Confirm the audio/video files, the main language (or `auto`), and whether a GPU is
   available (`python -c "import torch;print(torch.cuda.is_available())"`). Video is fine: ffmpeg pulls the audio.
2. **Install** (once, in a virtual environment):
   `pip install faster-whisper sentence-transformers numpy`
   and make sure `ffmpeg` is on PATH.
3. **Run the pipeline** in `scripts/audio_to_chunks.py`:
   ```
   python scripts/audio_to_chunks.py INPUT [INPUT ...] --out chunks.jsonl --language ur --model large-v3
   ```
   Useful flags: `--chunk-words 120 --overlap-words 30 --max-words 180`, `--merge-threshold 0.92`,
   `--review-low 0.85`, `--embed-model BAAI/bge-m3`, `--device cpu|cuda`.
4. **Report** to the user: files processed, minutes of audio, number of chunks, merged pairs, pairs flagged
   for review, and where `chunks.jsonl` is. Show 2 to 3 sample chunks with their timestamps.
5. **Offer the next step**: loading the JSONL into their vector store, or a quick search test
   (`--query "your question"` prints the top 5 chunks with scores and timestamps).

## Model choice (measured on Urdu and Urdu-English speech)

| Model | Word accuracy, read Urdu | Notes |
|---|---|---|
| `base` | ~45% | fast baseline, CPU friendly, weak |
| `large-v3` / `large-v3-turbo` | ~79–85% | the right default; needs a GPU to be quick |
| Urdu fine-tunes of large-v3 | ~89% | **use VAD segmentation**: models fine-tuned on short clips stop after one sentence in normal 30 s decoding |

On a CPU, large-v3 runs many times slower than real time. Tell the user before starting a long job, and
suggest Colab/Kaggle GPUs for hours of audio.

## Rules that make retrieval work

- **Chunk on whole sentences, never mid-sentence.** A sentence ends at punctuation (. ? ! ۔ ؟), at a long
  pause, or at a change of speaker when speaker labels exist.
- **Overlap by whole sentences** (about 25% of the chunk) so an answer that crosses a boundary is still found.
- **Keep timestamps on every chunk** so answers can cite "12:41–13:20" and jump to the audio.
- **Never truncate long chunks for the embedder.** Split them and keep one vector per piece.
- **Same model for chunks and queries.** bge-m3 needs no query prefix; e5 models need `query: ` / `passage: `.
- **Merge near-duplicates only between neighbours.** Normal neighbouring chunks score about 0.55–0.65 cosine;
  ≥ 0.92 is a repeat and is merged (widest time span kept); 0.85–0.92 is flagged for a human.
- **Roman Urdu / Hinglish queries match poorly** against Urdu-script transcripts (≈0.39 vs ≈0.55 cosine).
  Transliterate the query to the transcript's script before embedding.
- **Code-switching:** Urdu models often write English loanwords in Urdu script. Keep that consistent and
  mention it to the user, because exact-match keyword search will miss the Latin spelling.

## Output format

One JSON object per line:
```json
{"id": "ep01-0003", "source": "ep01.mp3", "start": 742.1, "end": 801.6,
 "text": "...", "words": 118, "language": "ur", "embedding": [0.0123, ...],
 "merged_from": ["ep01-0003", "ep01-0004"], "review": false}
```

## Privacy

Everything runs locally; no audio or text leaves the machine. Do not upload a user's recordings to
third-party APIs unless they ask for it.

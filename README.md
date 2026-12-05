# Audio to RAG chunks

![cover](assets/cover.png)

Turn podcasts, interviews, lectures or meeting recordings (including Urdu, Hindi and code-switched English) into timestamped, sentence-aware, overlapping chunks with embeddings, ready for a RAG or semantic-search index. Use when the user wants to transcribe audio/video and make it searchable, build a knowledge base from recordings, or chunk and embed transcripts.

An agent skill in the open **SKILL.md** format. It works with Claude Code, Codex CLI, Cursor, Gemini CLI, VS Code Copilot and other agents that load skills.

## Install

**Claude Code** (personal skills folder):

```bash
git clone https://github.com/HunainDanish/audio-to-rag-chunks.git ~/.claude/skills/audio-to-rag-chunks
```

Windows (PowerShell):

```powershell
git clone https://github.com/HunainDanish/audio-to-rag-chunks.git "$env:USERPROFILE\.claude\skills\audio-to-rag-chunks"
```

Other agents: copy this folder into the agent's skills directory. Then just ask your agent for the task; it loads the skill when it fits.

Also on the Agensi marketplace: https://www.agensi.io/creators/hunain-danish

## What's inside

- `SKILL.md` - the instructions your agent follows
- `scripts/audio_to_chunks.py` - helper script the skill runs

## Author

Hunain Danish - Full-stack & AI engineer. [LinkedIn](https://www.linkedin.com/in/hunaindanish) · [Portfolio](https://hunain-danish.vercel.app)

## License

MIT

# A Melody for the Lady

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

- `certifies_zero_unknowns: false`
- **No automated verification or benchmarks:** This repository contains six root files (`.gitignore`, `README.md`, `playlist_dl.py`, `playlist_server.py`, `recommender.py`, `requirements.txt`) with zero unit tests, integration tests, CI workflows, or recorded run logs. End-to-end downloading, browser playback, SSE updates, embedding extraction, and recommendation ranking are not verified by repository automation.
- **No YouTube scale, rate-limit, or upstream compatibility guarantee:** Designing the scripts for a 2,000+ track playlist does not establish zero-failure completion, immunity to YouTube throttling or IP blocks, or compatibility with future `yt-dlp`, YouTube, `ytmusicapi`, or Gemini API changes.
- **Incomplete dependency specification and non-uniform path defaults:** `requirements.txt` pins no versions and lists only `yt-dlp` and `mutagen`. Audio conversion and thumbnail embedding require an external `ffmpeg` binary; `recommender.py` and optional UI routes require unlisted packages (`numpy`, `torch`, `transformers`, `librosa`, optional `diffusers` for ACE-Step VAE, `umap-learn`, `ytmusicapi`, `huggingface_hub`, optional `google-genai`). Both `playlist_dl.py` and `recommender.py` contain host-specific local path fallbacks, `playlist_dl.py` / `playlist_server.py` and `recommender.py` do not share the same default output directory unless `-o` is passed, and `--auto-embed` defaults to `--device cuda`.
- **Network and local execution boundaries:** `playlist_server.py` binds to `0.0.0.0` (default port `5050`) without authentication, exposes endpoints that invoke `yt-dlp` (`POST /api/download`) and local OS file-manager processes (`POST /api/open-folder`), and loads `.npz` archives with `np.load(..., allow_pickle=True)`, which can execute arbitrary code if pointed at an untrusted archive.
- **Unverified external dataset and missing license file:** Availability, sizes (`3.5MB`, `201MB`), and array shape `(1836, 512)` of `orwelian84/arc-music-embeddings` on Hugging Face are external to this repository and not locally verified. Although an MIT badge appears below, no `LICENSE` file is committed at HEAD `0c49669bd26beaa5692c4a6b97f3f067632f58d5`.

## What We Can Falsify

| Claim | Binary Kill Condition | Status |
|---|---|---|
| `playlist_server.py` defaults to port `5050`, binds `0.0.0.0`, and implements `206 Partial Content` / `Accept-Ranges: bytes` seeking on `/api/audio/`. | Inspecting `playlist_server.py` (`argparse`, `ThreadedServer`, audio handler) shows a different default port, bind host, or missing `206` range headers. | `not yet falsified` |
| `playlist_dl.py` defines `BATCH_SIZE = 25`, `CONCURRENT_DOWNLOADS = 4`, `MAX_RETRIES = 3` (linear `10 * attempt` s retry delay), `PAUSE_BETWEEN_TRACKS = (1, 3)` s, `PAUSE_BETWEEN_BATCHES = (8, 15)` s, and `.download_progress.json` tracking. | Inspecting `playlist_dl.py` shows constants, retry delay arithmetic, or progress filename differing from those values. | `not yet falsified` |
| `playlist_server.py` implements 7 Web Audio visualizer modes (`bars` with 48 bars; `particles` with a 32-bar bottom strip) and `/api/smart-shuffle` / `/api/search-semantic` routes. | Inspecting `playlist_server.py` fails to find `vizModes`, `barCount = 48` in `drawBars`, `barCount = 32` in `particles`, or those HTTP routes. | `not yet falsified` |
| Prior README quick-start `python3 playlist_dl.py` (with no `--url`) downloads a playlist without extra flags. | `PLAYLIST_URL` in `playlist_dl.py` is `""` with no environment-variable lookup, causing `yt-dlp` to fail when `--url` is omitted. | `falsified` |
| Prior README claims of default port `8080`, exponential retry backoff, and `2–5s` / `30–60s` pause ranges match HEAD code. | `playlist_server.py` and `playlist_dl.py` instead implement port `5050`, linear `10 * attempt` s waits, and `(1, 3)` s / `(8, 15)` s pauses. | `falsified` |
| Repository commits an MIT `LICENSE` file matching the license badge. | No `LICENSE` file exists in the repository root tree at HEAD `0c49669b`. | `falsified` |
| Installing only `requirements.txt` (`yt-dlp`, `mutagen`) without `ffmpeg` or extra ML packages is sufficient to run `recommender.py`, Opus conversion, or optional UMAP/Gemini features. | `recommender.py` unconditionally imports `numpy` (plus lazy imports of `torch`, `transformers`, `librosa`, `diffusers`, `ytmusicapi`), none of which are in `requirements.txt`, and `yt-dlp -x --audio-format opus` requires `ffmpeg`. | `falsified` |
| A live run downloads a 2,000+ track playlist without unrecovered rate-limit failures, and `orwelian84/arc-music-embeddings` loads via `hf_hub_download` with `data['clap'].shape == (1836, 512)`. | Running the downloader on a 2,000+ track playlist fails/drops tracks under throttling, or downloading/loading `embeddings.npz` fails or yields a different shape. | `untested` |

## What We Cannot Falsify

- **Interface and architecture choice:** Packaging the web UI in a single Python stdlib file (`playlist_server.py`) with embedded HTML/CSS/JS and a Winamp 2.x-inspired layout is a chosen design commitment with zero weight inside formal or empirical verdicts.
- **Codec and recommendation tooling choice:** Defaulting to Opus (`--audio-quality 0`), CLAP (`laion/larger_clap_music`), optional ACE-Step VAE similarity, and optional Gemini query rewriting (`gemini-3.1-pro-preview`) reflects chosen tooling commitments, not an empirical claim of universal optimality.
- **Declared licensing intent:** Displaying the MIT badge reflects stated author intent only and carries zero weight inside formal or empirical verdicts while no `LICENSE` file is committed.
- **Local-first workflow and editorial links:** Storing media directly in a local directory and linking external prior-art/open-question resources in the footer are chosen workflow and editorial commitments.

## Overview

A YouTube playlist downloader with a built-in Winamp-style browser audio player. Downloads audio via `yt-dlp` (`-x --audio-format opus --audio-quality 0`) with metadata, thumbnails, and English captions/subtitles, then streams local playback in a browser.

Designed for a 2,000+ song playlist with batched downloads, randomized pauses, retry loops, and JSON-backed resume tracking.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![yt-dlp](https://img.shields.io/badge/yt--dlp-powered-red)
![License](https://img.shields.io/badge/License-MIT-green) *(note: no `LICENSE` file is currently committed in the repository)*

## Features

### Downloader
- **Opus audio extraction** — invokes `yt-dlp -x --audio-format opus --audio-quality 0` (requires local `ffmpeg`)
- **Metadata & thumbnails** — embeds metadata and thumbnails (`--embed-metadata --embed-thumbnail`) and writes `.info.json`, thumbnail, and `.description` sidecars when provided upstream
- **Lyrics & subtitles** — requests English subtitles and auto-captions (`--write-subs --write-auto-subs --sub-langs en --sub-format srt/vtt/best`)
- **Batched downloads** — processes tracks in batches of 25 (`BATCH_SIZE = 25`) with randomized pauses between batches (8–15s); CLI runs up to 4 concurrent downloads per batch (`-c 4`), while the web worker runs sequentially with 1–3s pauses between tracks
- **Resume support** — tracks completed video IDs in `.download_progress.json` so subsequent runs skip finished tracks
- **Retry logic** — up to 3 total attempts (`MAX_RETRIES = 3`) with linear waits (`10 * attempt` s: 20s, 30s), skipping retries for known unavailable-video errors (plus `yt-dlp` internal `--retries 5 --fragment-retries 5`)

### Web UI
- **Track browser** — view tracks with download status (downloaded/pending/failed)
- **Search & filter** — find tracks by title and filter by status
- **Selective download** — choose specific tracks to download
- **Live progress** — real-time download progress via Server-Sent Events (`/api/progress`)
- **Optional embedding & discovery features** — smart shuffle modes (Flow, Anti-cluster, DJ, Energy trajectories), semantic vibe search, Sonic Map (`umap-learn`), and optional Gemini query optimization (`GEMINI_API_KEY` / `GOOGLE_API_KEY` + `google-genai`)

### Winamp Player
- **Classic Winamp 2.x aesthetic** — dark metallic UI, green LCD display, beveled buttons
- **Spectrum visualizer** — Web Audio API visualizer (`fftSize = 512`) with 7 modes (`bars` with 48 frequency bars, `wave`, `circular`, `particles` with a 32-bar bottom strip, `kaleidoscope`, `nebula`, `matrix`)
- **Scrolling marquee** — track title scrolls across the LCD
- **Full transport controls** — play, pause, stop, prev, next
- **Seek & volume** — seeking via HTTP Range requests (`206 Partial Content`, `Accept-Ranges: bytes`)
- **Shuffle / Repeat / Repeat One** — standard transport toggles plus Adaptive Flow mode
- **Playlist panel** — queue tracks, reorder, remove, click to jump

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` installs `yt-dlp` and `mutagen`. Install `ffmpeg` separately for Opus extraction and thumbnail embedding. Optional recommendation, embedding, UMAP, and Gemini features require additional packages not listed in `requirements.txt` (`numpy`, `torch`, `transformers`, `librosa`, `huggingface_hub`, `umap-learn`, `ytmusicapi`, `diffusers`, `google-genai`).

### Run the web UI

```bash
python3 playlist_server.py --no-browser
```

Then open [http://localhost:5050](http://localhost:5050) in your browser (pass `-p 8080` if you want port `8080`; note that the server binds to `0.0.0.0` without authentication).

### Or run headless (CLI only)

```bash
python3 playlist_dl.py --url "<YOUTUBE_PLAYLIST_URL>"
```

(`--url` is required in practice because `PLAYLIST_URL` defaults to an empty string in `playlist_dl.py`.)

## Usage

### Web server options

```
python3 playlist_server.py [options]

  -o, --output DIR      Output directory (default: auto-detected ../Main Library or WSL fallback; recommender.py defaults to ~/Music/playlist_download — pass -o explicitly)
  -p, --port PORT       Port to serve on (default: 5050)
  --no-browser          Don't auto-open browser
  --url URL             Override playlist URL (default: empty)
  --auto-fetch          Automatically fetch YouTube playlist on startup (default: local library only)
  --auto-embed          Automatically embed new audio files on startup (uses recommender.py, default device: cuda)
```

### CLI downloader options

```
python3 playlist_dl.py [options]

  -o, --output DIR      Output directory (default: auto-detected ../Main Library or WSL fallback; recommender.py defaults to ~/Music/playlist_download — pass -o explicitly)
  -b, --batch-size N    Tracks per batch (default: 25)
  -c, --concurrent N    Concurrent downloads per batch (default: 4)
  --start-from N        Skip the first N tracks (0-indexed)
  --url URL             Playlist URL to download (required unless PLAYLIST_URL is edited)
  --dry-run             List up to the first 50 remaining tracks without downloading
```

## How It Works

1. Fetches the flat playlist metadata via `yt-dlp --flat-playlist --dump-json`
2. Compares against `.download_progress.json` to skip already-completed track IDs
3. Downloads in batches of 25 with `yt-dlp` throttling flags (`--sleep-requests 1.5 --sleep-subtitles 3`), randomized inter-batch pauses (8–15s), and either up to 4 concurrent workers per batch (CLI) or sequential downloads with 1–3s inter-track pauses (web UI)
4. Writes `.opus` audio, `.info.json` metadata, thumbnail, `.description`, and available English subtitles per track
5. Streams local audio directly from the output directory with HTTP Range support (`206 Partial Content`)

## Pre-computed Embeddings

Pre-computed CLAP embeddings are published on Hugging Face for running smart shuffle modes (Flow, Anti-cluster) and semantic search without local GPU inference:

**[orwelian84/arc-music-embeddings](https://huggingface.co/datasets/orwelian84/arc-music-embeddings)**

| File | Size | Description |
|------|------|-------------|
| `embeddings.npz` | 3.5MB | Track-level embeddings (mean pooled) |
| `segment_embeddings.npz` | 201MB | Full segment-level embeddings |

```python
from huggingface_hub import hf_hub_download
import numpy as np

# Download and load (only use allow_pickle=True on trusted archives)
emb_path = hf_hub_download("orwelian84/arc-music-embeddings", "embeddings.npz", repo_type="dataset")
data = np.load(emb_path, allow_pickle=True)
embeddings = data['clap']  # (1836, 512)
```

## Tech Stack

- **Python stdlib** — `http.server`, `threading`, `json` (zero web framework dependencies)
- **yt-dlp** — audio extraction and metadata (paired with external `ffmpeg`)
- **mutagen** — metadata embedding backend for `yt-dlp` (listed in `requirements.txt`, not imported directly by repo scripts)
- **CLAP** — `laion/larger_clap_music` via `transformers`/`torch`/`librosa` (optional `recommender.py`, plus optional ACE-Step VAE via `diffusers`, `umap-learn`, `ytmusicapi`, and `google-genai`)
- **Web Audio API** — browser audio analyzer and visualizers
- **Server-Sent Events** — real-time download progress stream
- **Single-page HTML** — UI embedded directly in `playlist_server.py` with no build step

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*

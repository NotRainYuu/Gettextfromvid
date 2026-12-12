# Gettextfromvid

Turn the speech in a video into text. Paste a link (YouTube, TikTok and anything else yt-dlp supports) or a local media file, and get a transcript as `.txt`, `.srt` subtitles or `.json`.

Transcription runs locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), on your NVIDIA GPU when available and on CPU otherwise.

## Features

- Links or local files: share links are cleaned up and short links resolved automatically
- Built-in fallback downloader for short-video links when yt-dlp fails
- Auto language detection, or force Chinese / English
- Output as plain text, SRT subtitles, JSON, or all three
- Optional timestamps in the console and copy-to-clipboard
- CUDA auto-detected, falls back to CPU (int8) if the GPU fails

## Requirements

- Python 3.9+
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH`
- Optional: NVIDIA GPU with CUDA / cuBLAS for faster transcription

## Install

```bash
git clone https://github.com/NotRainYuu/Gettextfromvid.git
cd Gettextfromvid
pip install -r requirement.txt
```

## Usage

```bash
python main.py "https://www.youtube.com/watch?v=..."
```

Run without arguments to be prompted for a link or file.

```bash
python main.py video.mp4 -f all -m medium -l zh -t -c
```

| Option | Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `url` | link or file path | prompt | Video link or local media file |
| `-o`, `--output` | path | current folder | Where to save the result |
| `-f`, `--format` | `txt` `srt` `json` `all` | `txt` | Output format |
| `-m`, `--model` | `tiny` `base` `small` `medium` `large-v3-turbo` | `small` | Whisper model size |
| `-l`, `--lang` | `auto` `zh` `en` | `auto` | Spoken language |
| `-t`, `--timestamps` | | off | Print timestamps with each line |
| `-d`, `--device` | `auto` `cuda` `cpu` | `auto` | Compute device |
| `-c`, `--copy` | | off | Copy the transcript to the clipboard |

Bigger models are more accurate but slower. The model is downloaded on first use.

## License

[MIT](LICENSE)

# Agent Instructions

This project runs on a server where the large files under `STORAGE_DIR` (`.cache/`, `data/`, `logs/`) sit on a very slow network share.

- Do not scan, hash, or copy these directories.
- Model loads are slow, so allow for them in timeouts and avoid needless server restarts.
- Reads from the share are fast, but writes stall for minutes and many small files are slow, so write few large files.

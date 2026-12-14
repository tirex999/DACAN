# DACAN 0.54.1

Documentation and web-interface sync release (no engine or server code changes beyond docs):

- **README and docs now say 0.54**: all 8 READMEs, `docs/INSTALL.md` and `docs/AI_SETUP.md` updated from 0.53 to server 0.54 (the `--batch` + `sampling` startup fix and the complete web interface), and `docs/QWEN4-35B.md` notes the server version check.
- **Web interface matches the live stand**: `serve/web/` updated to the stand files (`tokens.css`, `components.css`, `sprite.svg`, `favicon.svg`, added Inter and PT Serif font files with their licenses).
- **Internal notes removed from the public tree**: CT200/host/agent notes, TP plans and the private-branch MiniMax document are no longer published; the README no longer links them, and internal paths were removed from `docs/FLASH_1M*.md`.

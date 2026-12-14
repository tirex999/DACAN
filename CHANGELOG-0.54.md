**`--batch` no longer crashes the server at start.** A config with a `sampling` block and `--batch` above 0 raised `AttributeError: 'DacanEngine' object has no attribute 'sampling_defaults'` in `DacanEngine.__init__` (the check for a default `logit_bias` under `--batch` read an attribute only `Service` had). `DacanEngine` now takes `sampling_defaults`, the plain start and the replicas path pass it (from `sampling_defaults_from_config(cfg)`).

**The web interface is complete in the repository.** The stand's `serve/web/` set is now in the tree: `monitor.css`, `telemetry.css`, `workspace.css`, `journal.js`, `inference.webp`, the localised `monitor.html`/`monitor.js`, the Outfit fonts and the new `tokens.css`/`components.css`/`favicon.svg`. Before this, `index.html` referenced files that were missing from the repository.

**Line endings.** All text files in the repository are LF now (24 files mixed CRLF into git; the live stand directory and the repository disagreed only by the endings).

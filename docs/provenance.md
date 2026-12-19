# Provenance

This repository starts at the state called "v4" on 2026-12-19. Before that, the code lived inside a larger research
repository (not published). The lineage, so results can be traced to the code that made them:

| Stage | Date | What | Where it is kept |
|---|---|---|---|
| study-v1 | 2026-11-23 | the system frozen for the ECE 620 reliability study (125 missions) | private repository, tag `study-v1`, commit `6b8a026a3b91e14e7e5fd3e7f55d9ab418580af1` |
| suite_ov | 2026-12-15 to 12-18 | study-v1 plus the RLBench-adapted scenes, the fusion detector and the 12-18 changes | private repository working copy, with dated snapshots (below) |
| v4 | 2026-12-18 | clean copy of suite_ov; models and their settings moved into `settings.py` | `docs/history/` |
| this repository | 2026-12-19 | v4 made standalone (no paths outside it), pinned environments, fetch scripts, documentation | git history from here on |

Dated snapshots of the private working copy (tar.gz with a `.sha256` each), kept by the authors, not published:
`suite_ov-validated-manipulation-2026-12-16`, `suite_ov-live-chicken-baseline-2026-12-17`,
`suite_ov-before-{mesh-colliders, contact-allowances, table-destination, table-verdict, repeat-guard, hoop-turn,
general-hollow}-2026-12-18_<time>`, `v4-before-settings-2026-12-18_2355`, `v4-before-standalone-2026-12-19_0057`, and
`v4-misc-archive-2026-12-19` (the archived earlier modes that were in `misc/`, and `check_frozen.py`, which compared
the folder with the study-v1 tag and needs the private repository).

## Files in docs/history/

- `CHANGES-2026-12-18.md`: every change after study-v1, with the reason and the check made, in order.
- `AUDIT-2026-12-18.md`: the v4 consolidation audit (components, stale code, validation, limitations) as of 12-18.
- `MANIFEST-2026-12-18.sha256`: checksums of every v4 file on 2026-12-18, before this repository was made standalone.
  Files changed since then are listed in "Changes for the standalone repository" below, so the manifest no longer
  matches them.

Those documents name folders of the private repository (`suite_ov`, `v3/dialogue`, `../suite_ov_snapshots`, `out/...`).
Run logs they cite are not in this repository.

## Changes for the standalone repository (2026-12-19)

No algorithm or agent behaviour was changed. Changed:

- `assets/`, `data/` were links to the parent repository; now real folders (`assets/README.md`). `models/`, `.venv`,
  `.venv-seg` are created by `scripts/setup.sh`.
- Output paths: `run.py` (`ROOT` is the repository, so the default `--out` and `--live` are inside it), `launch.sh`
  (live-screen files in `out/live`), `eval/run.sh` (results in `out/eval`; git status of this repository).
- `eval/report.py` reads the reference scene record `eval/snack_kitchen_easy_s42.json` (committed; identical to the
  record the simulator writes, and to `scenarios.generate("snack_kitchen", "easy", 42).metadata()`), so tests and the
  scorer no longer need an earlier run's `out/` folder.
- `settings.py`: pinned Hugging Face revisions for Gemma, Grounding DINO and SAM 2.1, and the YOLO weights' SHA-256;
  `src/perception/fusion.py` passes the revisions when it loads Grounding DINO and SAM 2.1 (the same revisions that
  were in use).
- `scripts/export_rlbench_meshes.py`: no personal paths (the .ttm folder comes from the installed rlbench package or
  `RLBENCH_TTM`); its licence note corrected (it said MIT; RLBench's licence is Imperial College's own).
- Two VT6L USD files had the author's home path in a `doc` comment; replaced by the repository-relative path.
- Removed: `misc/` (archived earlier modes; nothing imported them) and `check_frozen.py`.
- Added: `requirements/`, `scripts/setup.sh`, `scripts/fetch_models.py`, `scripts/fetch_isaac_assets.py`,
  `scripts/fetch_snack_assets.py` (adopted from the private repository), `.gitignore`, `THIRD_PARTY_LICENSES.md`,
  READMEs, `docs/setup.md`, `assets/rlbench/SHA256SUMS`.
- Later: `LICENSE` (GNU AGPL-3.0) and the YOLO weights `weights/yolo11s_seg_r1.pt` committed under it.
- Usage comments that named the old folders (`v3/dialogue/...`) now use repository-relative paths.

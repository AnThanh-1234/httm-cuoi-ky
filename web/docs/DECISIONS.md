# Decisions

- Session runs and benchmark runs share seeded filler in token space. Reports record the loaded checkpoint, seed, distance and context length. Restart with `TITANS_CHECKPOINT=titans_vi_memory.pt` or `TITANS_CHECKPOINT=titans_v2.pt` and reuse the same inputs for an explicit checkpoint comparison.
- Candidate scoring tokenizes question and answer jointly with a space separator and preserves the original candidate label. Qwen uses FP32 to match FactMix training.
- Revised FactMix trains adjacent fact–query pairs in the same TBPTT group, normalizes answer loss separately, and exports `titans_factmix_candidate.pt` by validation MRR. Load it explicitly with `TITANS_CHECKPOINT=titans_factmix_candidate.pt`.

- The app lives entirely under `web/`; the supplied `reference/` implementation is imported and not modified.
- `MOCK=1` returns deterministic, clearly labeled synthetic rankings so the interface can be exercised without a model download. This is not the SPEC's random-small-Qwen mock and is not benchmark evidence.
- In real mode, the backend loads the local Qwen backbone and any recognized adapter checkpoints from `MODELS_DIR`; unavailable adapters are reported as unavailable. Qwen may be downloaded on first use unless the Hugging Face cache is already populated.
- The retrieval gate remains false. No checkpoint evaluation is performed automatically at startup, and UI cannot override this flag.
- The example question and document are editable UI content. Kaggle figures are fetched from `/api/reference/kaggle`, not copied into frontend code.
- A session's adapter state remains in process memory and is rebuilt by ingesting the document; live tensor state is not serialized.
- Benchmark accepts caller-supplied items and computes top-1, MRR, gold logP, and bootstrap intervals. It is a basic benchmark runner, not the fixed 12-event held-out suite described in the SPEC.
- The backend gate check runs only on an explicitly designated evaluation request, at v2 checkpoints, with at least two seeds; production should replace this hook with a versioned, fixed held-out set before relying on the gate.
- CSV export is available for benchmark tables; session JSON export is implemented. PNG export, free-form generation, and Playwright smoke are not yet wired.
- Phase 0 Titans v2 is stored locally as `models/titans_v2.pt` (ignored by Git); its Kaggle metrics are in `docs/eval_v2.json` and are exposed separately as `titans_v2_factmix` from `/api/reference/kaggle`. It is a Titans-only run and does not replace the older comparison baseline.
- Titans checkpoint loading reads `cfg.titans_inner_lr_cap` and passes it to `NeuralMemory`; legacy checkpoints without the field retain the historical 1.0 default. The retrieval gate remains false because this Titans-only run does not include the paired window benchmark required by SPEC §8.

## v3 · S-NIAH (Bước A/B)
- `reference/memlm_v3.py` adds `MemAdapterV3` without modifying `memlm.py`: capped Titans forgetting (`decay_cap`, α_t = cap·sigmoid), a data-dependent vector gate `h + σ(W_g h)⊙out(r)` replacing the scalar gate, and `greedy()`/`exact_match()` for RULER-style scoring. Reason: FactMix showed α≈0.034/chunk (≈1% retention after 7 segments) and a 0.01 inner-lr cap; tests in `reference/tests/test_memlm_v3.py`.
- `load_any()` dispatches on `cfg["adapter"] == "v3"`; v1/v2 checkpoints still load through `memlm.load_adapter`. The backend prefers `{kind}_v3.pt` > `{kind}_v2.pt` > `{kind}_vi_memory.pt`.
- Notebooks `notebooks/src/*.py` inline `ttt_core.py`, `memlm.py` and `memlm_v3.py` verbatim (`notebooks/build.py`), so Kaggle training and web serving share one implementation.
- `/api/reference/sniah` serves `docs/sniah_results.json`, `docs/mech_trace.json` (Bước A) and `docs/eval_{titans,ttt_linear}_v3.json` (Bước B); missing files return `null`, and the page shows how to produce them.
- The Kaggle Bước B gate (paired top-1 v3 − window, d≥2, ≥2 train seeds, held-out keys) is displayed with a "log Kaggle" label. `passed_retrieval_gate` stays backend-computed per SPEC §8, so the banner text reports the Kaggle result while the tag remains "chưa xác nhận" until the backend benchmark confirms it.
- `/generate` now runs real greedy decoding through `memlm_v3.greedy` and is still labeled as illustration only.
- Memory Lab plots the session's real per-kind traces (`traces` in `/diagnostics`); the former placeholder bars and heatmap were removed because they were not model output.
- Bước A2 (`notebooks/src/titans_sniah_a2.py`) is split across two Kaggle kernels by variant. Test samples are generated from fixed seeds over the same `data_vi.pt`, so `notebooks/merge_a2.py` pairs them by index; it refuses to merge parts with different configs. The verdict per test (beats / loses / ties) uses paired bootstrap CIs at the hardest cell.


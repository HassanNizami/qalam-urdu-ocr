# Release checklist

Nothing here has been pushed or uploaded. The human runs each step after logging in.

## 0. Gates (decide before any upload)

- [x] **charlm6.json.** Resolved: it ships under the same CC BY-NC-SA 4.0 research-only terms as
      the weights, with attribution. It must not be offered under MIT. Built from 10,780
      UTRSet-Real lines and 21,403 mined lines (order-6 character n-grams). `beam_params.json` refers to `data/lm/charlm6.json` and
      falls back to the same filename in its own directory, so placing both files together
      works.
- [x] **Licence field.** `pyproject.toml` line 11 is `license = "MIT"`, matching LICENSE.
- [ ] **UTRNet-derived files.** `kaggle/utrnet_eval.py` and `kaggle/qalam_utrnet_ft.py` are
      CC BY-NC (see NOTICE). Confirm they ship with NOTICE and that the README says so.

## 1. GitHub (code only)

Push:
- [ ] `src/`, `tests/`, `kaggle/*.py` (incl. the two UTRNet-derived files above),
      `scripts/`, `pyproject.toml`, `README.md`, `LICENSE`, `NOTICE`, `MODEL_CARD.md`,
      `release/RELEASE_CHECKLIST.md`
- [ ] `docs/` and `benchmarks/` only after reading them for UNB text or transcripts

Never push:
- [ ] `data/` (7.5 GB; includes UNB, mined lines, the checkpoint and the vendored UTRNet repo)
- [ ] `logs/`
- [ ] any `*.pt`, `*.pth`, `*.safetensors`, `*.ckpt`, `*.bin`
- [ ] `charlm6.json` and other LM files (HF only, after the gate)
- [ ] local/global AI state: `~/.config/deepai-code/ai/` (including `.env.local`),
      `~/.agents/`, project `.ai/`, `opencode.json`, `dist/`, `build/`
- [ ] `AGENTS.md` and `docs/DECISIONS.md` may be published only after a manual privacy review;
      they must contain no credentials or private machine paths that you do not intend to share.
- [ ] Secret scan before push (should print nothing):
      `git grep -n -i -E "kaggle_key|hf_[A-Za-z0-9]{20,}|nvapi-[A-Za-z0-9_-]{16,}|api[_-]?key\s*=" -- . ':!data' ':!logs'`

## 2. Hugging Face (weights and model card)

Upload:
- [ ] `utrnet-ft-step1000.pt` (from `data/kaggle-push/ft-ckpt/`)
- [ ] `charlm6.json` (from `data/lm/`; only after gate 0)
- [ ] `beam_params.json` (from `data/lm/`)
- [ ] `MODEL_CARD.md` as the repo `README.md`
- [ ] `NOTICE`

Never upload:
- [ ] UNB references, images, or the 829 transcripts (`data/eval/unb-829/`)
- [ ] mined transcripts and line pools (`data/kaggle-push/ft-listing/`, any `*.jsonl` pool or
      manifest under `data/kaggle-push/`)
- [ ] raw UTRSet-Real / UTRSet-Synth data
- [ ] the upstream `UTRNet-Large.pth` and the vendored `data/external/utrnet/repo`
- [ ] Kaggle tokens (`~/.kaggle/kaggle.json`), HF tokens, any `.env`
- [ ] `logs/` and `data/kaggle-push/*.log` (run output; scrub before any sharing)

## 3. Commands (placeholders; run by the human after login)

```bash
# GitHub: after `gh auth login` or an SSH key is set up
git remote add origin git@github.com:<GITHUB_USER>/<REPO_NAME>.git
git remote -v

# Hugging Face: after `hf auth login`
hf repo create <HF_USER>/qalam-urdu-ocr-utrnet-ft --type model

hf upload <HF_USER>/qalam-urdu-ocr-utrnet-ft \
  data/kaggle-push/ft-ckpt/utrnet-ft-step1000.pt utrnet-ft-step1000.pt --repo-type model
hf upload <HF_USER>/qalam-urdu-ocr-utrnet-ft \
  data/lm/charlm6.json charlm6.json --repo-type model          # only after gate 0
hf upload <HF_USER>/qalam-urdu-ocr-utrnet-ft \
  data/lm/beam_params.json beam_params.json --repo-type model
hf upload <HF_USER>/qalam-urdu-ocr-utrnet-ft \
  MODEL_CARD.md README.md --repo-type model
hf upload <HF_USER>/qalam-urdu-ocr-utrnet-ft \
  NOTICE NOTICE --repo-type model
```

## 4. After upload

- [ ] Check the HF repo file list matches section 2 exactly. Nothing else.
- [ ] Re-run the 829 reproduction from a clean clone using the HF files, and compare with
      README numbers (7.24 CER / 25.57 WER) before announcing.
- [ ] Record the sha256 of each uploaded file in the HF model card or release notes.

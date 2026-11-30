"""Segmentation helpers for kaggle/owned_eval.py --segment: no model, no decode, no network, CPU only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_eval.py"
BAND_TOPS = (40, 170, 300)
BAND_HEIGHT = 30


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _synthetic_page() -> Image.Image:
    """White 800x400 page with three solid dark bands, text-like in size, separated by gaps."""
    page = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(page)
    for top in BAND_TOPS:
        draw.rectangle((100, top, 700, top + BAND_HEIGHT - 1), fill=(0, 0, 0))
    return page


def test_segment_lines_are_bands_in_top_to_bottom_order():
    module = _load_script()
    page = _synthetic_page()

    regions = module.segment_regions(page)
    tops = [region.y0 for region in regions]
    assert len(regions) >= 2, tops
    assert tops == sorted(tops), tops

    lines = module.segment_lines(page)
    assert len(lines) == len(regions)
    assert len(lines) >= 2
    for image in lines:
        assert image.height < page.height
        assert image.convert("L").getextrema()[0] < 128  # each crop holds a dark band


def test_join_segments_normalises_whitespace_and_skips_empty_lines():
    module = _load_script()
    assert module.join_segments(["  a  b ", "", "   ", "c\td"]) == "a b c d"


def test_segment_flag_defaults_off():
    module = _load_script()
    assert module.parse_args([]).segment is False
    assert module.parse_args(["--segment"]).segment is True


def test_no_segment_flag_defaults_off():
    module = _load_script()
    assert module.parse_args([]).no_segment is False
    assert module.parse_args(["--no-segment"]).no_segment is True


def test_block_line_images_no_segment_is_the_whole_page():
    module = _load_script()
    page = _synthetic_page()

    images = module.block_line_images(page, no_segment=True)
    assert len(images) == 1
    assert images[0] is page


def test_block_line_images_segmented_yields_several_lines():
    module = _load_script()
    page = _synthetic_page()

    images = module.block_line_images(page, no_segment=False)
    assert len(images) > 1
    assert images == module.segment_lines(page)


def test_cli_rejects_segment_with_no_segment(capsys):
    module = _load_script()
    with pytest.raises(SystemExit) as raised:
        module.main(["--checkpoint", "unused.pt", "--segment", "--no-segment"])
    assert raised.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err


def _resolve(module, *argv):
    return module.resolve_journal(module.parse_args(list(argv)))


def test_journal_differs_between_two_checkpoint_files(tmp_path):
    module = _load_script()
    first = tmp_path / "v1" / "owned_finetune.pt"
    second = tmp_path / "v2" / "owned_finetune.pt"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"weights-v1")
    second.write_bytes(b"weights-v2")
    out = tmp_path / "eval" / "owned-829.json"

    one = _resolve(module, "--checkpoint", str(first), "--out", str(out))
    two = _resolve(module, "--checkpoint", str(second), "--out", str(out))
    assert one != two
    assert one.parent == two.parent == out.parent


def test_journal_changes_when_checkpoint_is_overwritten_in_place(tmp_path):
    module = _load_script()
    ckpt = tmp_path / "owned_finetune.pt"
    out = tmp_path / "owned-829.json"
    ckpt.write_bytes(b"weights-v1")
    before = _resolve(module, "--checkpoint", str(ckpt), "--out", str(out))
    ckpt.write_bytes(b"weights-v2")
    after = _resolve(module, "--checkpoint", str(ckpt), "--out", str(out))
    assert before != after


def test_journal_is_stable_for_the_same_checkpoint(tmp_path):
    module = _load_script()
    ckpt = tmp_path / "owned_finetune.pt"
    out = tmp_path / "owned-829.json"
    ckpt.write_bytes(b"weights")
    first = _resolve(module, "--checkpoint", str(ckpt), "--out", str(out))
    second = _resolve(module, "--checkpoint", str(ckpt), "--out", str(out))
    assert first == second
    assert first.name == f"journal-owned_finetune-{hashlib.sha256(b'weights').hexdigest()[:12]}-page.jsonl"


def test_journal_flag_overrides_derived_path(tmp_path):
    module = _load_script()
    ckpt = tmp_path / "owned_finetune.pt"
    ckpt.write_bytes(b"weights")
    custom = tmp_path / "custom.jsonl"
    assert module.parse_args(["--checkpoint", str(ckpt)]).journal is None
    assert _resolve(module, "--checkpoint", str(ckpt), "--journal", str(custom)) == custom


def test_journal_mode_suffix_differs_between_single_and_page(tmp_path):
    module = _load_script()
    ckpt = tmp_path / "owned_finetune.pt"
    ckpt.write_bytes(b"weights")
    single = _resolve(module, "--checkpoint", str(ckpt), "--no-segment")
    page = _resolve(module, "--checkpoint", str(ckpt))
    segmented = _resolve(module, "--checkpoint", str(ckpt), "--segment")
    assert single.name.endswith("-single.jsonl")
    assert page.name.endswith("-page.jsonl")
    assert segmented.name.endswith("-segmented.jsonl")
    assert len({single, page, segmented}) == 3


def test_journal_is_none_without_checkpoint_or_flag():
    module = _load_script()
    assert _resolve(module, "--smoke") is None


# --- --decoder greedy|beam|beam_lm: no network, no checkpoint, no LM file ---

def _write_params(tmp_path, alpha=0.2, beta=0.1, beam=7):
    path = tmp_path / "beam_params.json"
    path.write_text(json.dumps({"alpha": alpha, "beta": beta, "beam": beam}), encoding="utf-8")
    return path


def test_decoder_flags_default_to_greedy_and_repo_paths():
    module = _load_script()
    args = module.parse_args([])
    assert args.decoder == "greedy"
    assert args.beam_params == Path("data/lm/beam_params.json")
    assert args.lm == Path("data/lm/charlm6-clean.json")


def test_decoder_rejects_unknown_value(capsys):
    module = _load_script()
    with pytest.raises(SystemExit) as raised:
        module.parse_args(["--decoder", "viterbi"])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_greedy_decoder_loads_nothing_and_matches_decode_greedy(monkeypatch):
    module = _load_script()

    def boom(*args, **kwargs):
        raise AssertionError("greedy must not touch beam search or the LM")

    monkeypatch.setattr(module, "prefix_beam_search", boom)
    monkeypatch.setattr(module.CharLM, "load", boom)
    args = module.parse_args(["--decoder", "greedy", "--lm", "/nonexistent.json",
                              "--beam-params", "/nonexistent.json"])
    decoder = module.build_decoder(args)
    assert decoder.kind == "greedy"
    assert decoder.describe() == {"type": "greedy"}

    charset = module.build_charset()[:12]
    logits = torch.randn(2, 9, 12)
    assert module.decode_logits(logits, charset, decoder) == module.decode_greedy(logits, charset)


def test_beam_calls_prefix_beam_search_with_configured_width(monkeypatch, tmp_path):
    module = _load_script()
    calls = []

    def fake(logits, blank, lm=None, alpha=0.0, beta=0.0, beam=25, *, chars=None, return_beams=False):
        calls.append({"blank": blank, "lm": lm, "alpha": alpha, "beta": beta, "beam": beam,
                      "chars": chars, "shape": tuple(logits.shape)})
        return ((1, 2), 0.0)

    monkeypatch.setattr(module, "prefix_beam_search", fake)
    monkeypatch.setattr(module.CharLM, "load", lambda path: (_ for _ in ()).throw(AssertionError("no LM for beam")))
    params = _write_params(tmp_path, alpha=0.2, beta=0.1, beam=7)
    decoder = module.build_decoder(module.parse_args(["--decoder", "beam", "--beam-params", str(params)]))
    charset = module.build_charset()

    texts = module.decode_logits(torch.zeros(2, 5, len(charset)), charset, decoder)
    assert texts == [charset[1] + charset[2]] * 2
    assert len(calls) == 2
    for call in calls:
        assert call["beam"] == 7
        assert call["blank"] == 0
        assert call["lm"] is None
        assert call["alpha"] == 0.0
        assert call["beta"] == 0.1
        assert call["chars"] is charset
        assert call["shape"] == (5, len(charset))
    assert decoder.describe() == {"type": "beam", "alpha": 0.0, "beta": 0.1, "beam": 7,
                                  "lm": None, "params": str(params)}


def test_beam_search_on_peaked_logits_matches_greedy(tmp_path):
    module = _load_script()
    charset = module.build_charset()
    params = _write_params(tmp_path, alpha=0.0, beta=0.0, beam=3)
    beam = module.build_decoder(module.parse_args(["--decoder", "beam", "--beam-params", str(params)]))
    # frames argmax: 2, blank, 2, 3, blank, 3 -> CTC collapse gives "2 2 3 3"
    logits = torch.zeros(1, 6, len(charset))
    for t, c in enumerate((2, 0, 2, 3, 0, 3)):
        logits[0, t, c] = 10.0
    expected = [charset[2] + charset[2] + charset[3] + charset[3]]
    assert module.decode_logits(logits, charset, beam) == expected
    assert module.decode_logits(logits, charset) == expected


class _PeakedModel(torch.nn.Module):
    PATTERN = (2, 0, 3, 0, 2)

    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.full((x.shape[0], len(self.PATTERN), self.num_classes), -10.0)
        for t, c in enumerate(self.PATTERN):
            out[:, t, c] = 10.0
        return out


def test_decode_pieces_sends_model_logits_through_selected_decoder(tmp_path):
    module = _load_script()
    charset = module.build_charset()
    model = _PeakedModel(len(charset))
    device = torch.device("cpu")
    pieces = [Image.new("RGB", (100, 40), "white") for _ in range(2)]
    expected = [charset[2] + charset[3] + charset[2]] * 2

    assert module.decode_pieces(pieces, model, charset, device, 2) == expected
    params = _write_params(tmp_path, beam=5)
    beam = module.build_decoder(module.parse_args(["--decoder", "beam", "--beam-params", str(params)]))
    assert module.decode_pieces(pieces, model, charset, device, 2, beam) == expected


def test_beam_lm_loads_lm_once_and_passes_it(monkeypatch, tmp_path):
    module = _load_script()
    lm_file = tmp_path / "lm.json"
    lm_file.write_text("{}", encoding="utf-8")
    sentinel = object()
    loads = []

    class FakeLM:
        @classmethod
        def load(cls, path):
            loads.append(Path(path))
            return sentinel

    seen = []

    def fake(logits, blank, lm=None, alpha=0.0, beta=0.0, beam=25, *, chars=None, return_beams=False):
        seen.append((lm, alpha, beta, beam))
        return ((3,), 0.0)

    monkeypatch.setattr(module, "CharLM", FakeLM)
    monkeypatch.setattr(module, "prefix_beam_search", fake)
    params = _write_params(tmp_path, alpha=0.2, beta=0.0, beam=25)
    args = module.parse_args(["--decoder", "beam_lm", "--beam-params", str(params), "--lm", str(lm_file)])
    decoder = module.build_decoder(args)
    charset = module.build_charset()

    texts = module.decode_logits(torch.zeros(3, 4, len(charset)), charset, decoder)
    assert loads == [lm_file]
    assert len(seen) == 3
    assert all(lm is sentinel for lm, _, _, _ in seen)
    assert {(alpha, beta, beam) for _, alpha, beta, beam in seen} == {(0.2, 0.0, 25)}
    assert texts == [charset[3]] * 3
    assert decoder.describe() == {"type": "beam_lm", "alpha": 0.2, "beta": 0.0, "beam": 25,
                                  "lm": str(lm_file), "params": str(params)}


def test_beam_lm_missing_lm_exits_2_before_model_load(capsys, tmp_path):
    module = _load_script()
    params = _write_params(tmp_path)
    missing = tmp_path / "missing-lm.json"
    args = module.parse_args(["--checkpoint", str(tmp_path / "absent.pt"), "--decoder", "beam_lm",
                              "--beam-params", str(params), "--lm", str(missing),
                              "--out", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit) as raised:
        module.run_eval(args)
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert str(missing) in err
    assert "does not exist" in err


def test_missing_beam_params_exits_2(capsys, tmp_path):
    module = _load_script()
    args = module.parse_args(["--decoder", "beam", "--beam-params", str(tmp_path / "nope.json")])
    with pytest.raises(SystemExit) as raised:
        module.build_decoder(args)
    assert raised.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_journal_name_keeps_decoders_apart(tmp_path):
    module = _load_script()
    ckpt = tmp_path / "owned_finetune.pt"
    ckpt.write_bytes(b"weights")
    params = _write_params(tmp_path)
    lm = tmp_path / "lm.json"
    lm.write_text("{}", encoding="utf-8")
    extra = ["--beam-params", str(params), "--lm", str(lm)]
    greedy = _resolve(module, "--checkpoint", str(ckpt))
    beam = _resolve(module, "--checkpoint", str(ckpt), "--decoder", "beam", *extra)
    beam_lm = _resolve(module, "--checkpoint", str(ckpt), "--decoder", "beam_lm", *extra)
    assert greedy.name.endswith("-page.jsonl")
    assert re.search(r"-page-beam-[0-9a-f]{12}\.jsonl$", beam.name), beam.name
    assert re.search(r"-page-beam_lm-[0-9a-f]{12}\.jsonl$", beam_lm.name), beam_lm.name
    assert len({greedy, beam, beam_lm}) == 3


def test_journal_changes_when_beam_lm_inputs_change(tmp_path):
    module = _load_script()
    ckpt = tmp_path / "owned_finetune.pt"
    ckpt.write_bytes(b"weights")
    params = _write_params(tmp_path)
    lm = tmp_path / "lm.json"
    lm.write_text("{\"v\": 1}", encoding="utf-8")
    base = ["--checkpoint", str(ckpt), "--decoder", "beam_lm", "--beam-params", str(params)]
    first = _resolve(module, *base, "--lm", str(lm))
    lm.write_text("{\"v\": 2}", encoding="utf-8")
    edited = _resolve(module, *base, "--lm", str(lm))
    other = tmp_path / "other-lm.json"
    other.write_text("{\"v\": 2}", encoding="utf-8")
    moved = _resolve(module, *base, "--lm", str(other))
    assert edited != first  # a content edit must change the journal
    assert moved == edited  # same LM content at another path keeps the journal (digest is content-only)
    assert _resolve(module, *base, "--lm", str(other)) == moved

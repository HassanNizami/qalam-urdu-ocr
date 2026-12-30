"""Synthetic tests for frozen image identities and same-descriptor reads."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.util
import io
import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from qalam_train_guard import image_reader, inventory

ROOT = Path(__file__).resolve().parents[1]
_HELPER_SPEC = importlib.util.spec_from_file_location(
    '_phase3_test_helpers', ROOT / 'tests' / 'test_qalam_train_guard_inventory.py'
)
assert _HELPER_SPEC is not None and _HELPER_SPEC.loader is not None
_HELPERS = importlib.util.module_from_spec(_HELPER_SPEC)
_HELPER_SPEC.loader.exec_module(_HELPERS)
_fixture = _HELPERS._fixture
_report = _HELPERS._report

image = image_reader


def _context(tmp_path: Path) -> tuple[dict[str, object], inventory.BoundInventory]:
    fixture = _fixture(tmp_path)
    return fixture, inventory.build_bound_inventory(
        fixture['artifact_bytes'], fixture['report']
    )


def _index(tmp_path: Path) -> tuple[dict[str, object], inventory.BoundInventory, image.VerifiedImageIndex]:
    fixture, context = _context(tmp_path)
    return fixture, context, image.capture_image_index(context)


def _record(context: inventory.BoundInventory, name: str = 'alpha.png') -> inventory.InventoryRecord:
    return next(record for record in context.records if record.image.path.endswith('/' + name))


def _assert_error(call: object, code: str) -> image.ImageReadError:
    with pytest.raises(image.ImageReadError) as caught:
        call()
    assert caught.value.reason_code == code
    assert caught.value.__cause__ is None
    return caught.value


def _write_png(path: Path, size: tuple[int, int] = (8, 4), color: tuple[int, int, int] = (10, 20, 30)) -> None:
    from PIL import Image

    Image.new('RGB', size, color).save(path, format='PNG')


def _decode_fixture(tmp_path: Path, fmt: str = 'PNG') -> tuple[inventory.InventoryRecord, image.VerifiedImageIndex]:
    fixture = _fixture(tmp_path)
    root = fixture['root']
    from PIL import Image

    name = {
        'PNG': 'alpha.png',
        'JPEG': 'beta.jpg',
        'WEBP': 'alpha.webp',
        'BMP': 'alpha.bmp',
        'TIFF': 'alpha.tif',
    }[fmt]
    target = root / 'train' / name
    Image.new('RGB', (8, 4), (20, 40, 60)).save(target, format=fmt)
    report = _report(fixture['artifact_bytes'], tmp_path, root)
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    return _record(context, target.name), image.capture_image_index(context)


def test_capture_index_is_frozen_complete_and_never_reads_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture, context, index = _index(tmp_path)
    assert index.context_sha256 == context.context_sha256
    assert index.files == tuple(sorted(index.files, key=lambda entry: entry.path))
    assert index.roots == (dataclasses.replace(index.roots[0]),)
    assert len(index.files) == len({file.path for file in context.files if {
        'train_image', 'val_image', 'manifest_image'
    }.intersection(file.roles)})
    assert all(type(entry.device) is int and type(entry.inode) is int for entry in index.files)
    assert not hasattr(index, 'descriptor')
    assert pickle.loads(pickle.dumps(index)) == index

    def no_read(*_: object) -> bytes:
        raise AssertionError('capture read image payload')

    monkeypatch.setattr(image.os, 'pread', no_read)
    assert image.capture_image_index(context).index_sha256 == index.index_sha256
    assert fixture['root'] is not None


def test_invalid_context_uses_sanitized_image_error() -> None:
    _assert_error(lambda: image.capture_image_index(object()), 'index_context_invalid')


def test_index_tampering_and_order_are_rejected(tmp_path: Path) -> None:
    _fixture, _context_value, index = _index(tmp_path)
    bad = dataclasses.replace(index, context_sha256='0' * 64)
    _assert_error(lambda: image.VerifiedImageReader(bad), 'index_digest_mismatch')
    reversed_files = dataclasses.replace(index, files=tuple(reversed(index.files)))
    _assert_error(lambda: image.VerifiedImageReader(reversed_files), 'index_file_order_invalid')


def test_exact_reads_cover_every_bound_image_without_ordinary_path_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture, context, index = _index(tmp_path)
    monkeypatch.setattr(Path, 'read_bytes', lambda *_: (_ for _ in ()).throw(AssertionError('path read')))
    with image.VerifiedImageReader(index) as reader:
        seen: set[str] = set()
        for record in context.records:
            if record.image.path in seen:
                continue
            seen.add(record.image.path)
            verified = reader.read_verified(record.image)
            assert verified.payload == record.image.path.encode() or hashlib.sha256(
                verified.payload
            ).hexdigest() == record.image.sha256
            assert verified.sha256 == record.image.sha256
            assert len(verified.payload) == record.image.size
        assert seen == {entry.path for entry in index.files}


def test_short_overlong_and_zero_byte_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fixture_data, context, index = _index(tmp_path)
    record = _record(context)
    real_pread = os.pread
    with image.VerifiedImageReader(index) as reader:
        monkeypatch.setattr(image.os, 'pread', lambda fd, size, offset: b'')
        _assert_error(lambda: reader.read_verified(record.image), 'image_short_read')
    with image.VerifiedImageReader(index) as reader:
        monkeypatch.setattr(image.os, 'pread', lambda fd, size, offset: real_pread(fd, size, offset) + b'x')
        _assert_error(lambda: reader.read_verified(record.image), 'image_overlong_read')

    monkeypatch.setattr(image.os, 'pread', real_pread)
    zero_fixture = _fixture(tmp_path / 'zero')
    zero = zero_fixture['root'] / 'train' / 'zero.png'
    zero.write_bytes(b'')
    (zero_fixture['root'] / 'labels' / 'zero.txt').write_text('zero', encoding='utf-8')
    report = _report(zero_fixture['artifact_bytes'], tmp_path / 'zero', zero_fixture['root'])
    zero_context = inventory.build_bound_inventory(zero_fixture['artifact_bytes'], report)
    zero_record = _record(zero_context, 'zero.png')
    with image.VerifiedImageReader(image.capture_image_index(zero_context)) as reader:
        assert reader.read_verified(zero_record.image).payload == b''


def test_file_replacement_symlink_append_and_timestamp_deny(tmp_path: Path) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    path = Path(record.image.path)
    original = path.read_bytes()

    replacement = path.parent / 'replacement.png'
    replacement.write_bytes(original)
    os.replace(replacement, path)
    with image.VerifiedImageReader(index) as reader:
        _assert_error(lambda: reader.read_verified(record.image), 'image_identity_mismatch')

    path.unlink()
    path.symlink_to(replacement)
    with image.VerifiedImageReader(index) as reader:
        _assert_error(lambda: reader.read_verified(record.image), 'image_open_failed')


def test_append_and_timestamp_changes_deny(tmp_path: Path) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    path = Path(record.image.path)
    with path.open('ab') as handle:
        handle.write(b'x')
    with image.VerifiedImageReader(index) as reader:
        _assert_error(lambda: reader.read_verified(record.image), 'image_identity_mismatch')

    _fixture2, context2, index2 = _index(tmp_path / 'time')
    record2 = _record(context2)
    os.utime(record2.image.path, ns=(1, 1))
    with image.VerifiedImageReader(index2) as reader:
        _assert_error(lambda: reader.read_verified(record2.image), 'image_identity_mismatch')


def test_intermediate_symlink_and_root_replacement_deny(tmp_path: Path) -> None:
    fixture, context, index = _index(tmp_path)
    record = next(record for record in context.records if record.kind == 'manifest')
    renders = Path(record.manifest.path).parent
    outside = tmp_path / 'outside'
    outside.mkdir()
    os.rename(renders, tmp_path / 'old-renders')
    renders.symlink_to(outside, target_is_directory=True)
    with image.VerifiedImageReader(index) as reader:
        _assert_error(lambda: reader.read_verified(record.image), 'image_open_failed')

    root = fixture['root']
    os.rename(root, tmp_path / 'moved-root')
    root.mkdir()
    with image.VerifiedImageReader(index) as reader:
        _assert_error(lambda: reader.read_verified(record.image), 'root_identity_mismatch')


def test_mid_read_mutation_and_post_read_same_byte_replacement_deny(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    path = Path(record.image.path)
    original = path.read_bytes()
    real_pread = os.pread
    exercised = {'mutation': False, 'replacement': False}

    def mutate(fd: int, size: int, offset: int) -> bytes:
        if not exercised['mutation']:
            exercised['mutation'] = True
            path.write_bytes(b'X' * len(original))
        return real_pread(fd, size, offset)

    with image.VerifiedImageReader(index) as reader:
        monkeypatch.setattr(image.os, 'pread', mutate)
        _assert_error(lambda: reader.read_verified(record.image), 'image_digest_mismatch')
    assert exercised['mutation']

    monkeypatch.setattr(image.os, 'pread', real_pread)
    _fixture2, context2, index2 = _index(tmp_path / 'replace')
    record2 = _record(context2)
    path2 = Path(record2.image.path)
    original2 = path2.read_bytes()

    def replace_after_read(fd: int, size: int, offset: int) -> bytes:
        result = real_pread(fd, size, offset)
        if offset == record2.image.size and not exercised['replacement']:
            exercised['replacement'] = True
            replacement = path2.parent / 'same.png'
            replacement.write_bytes(original2)
            os.replace(replacement, path2)
        return result

    with image.VerifiedImageReader(index2) as reader:
        monkeypatch.setattr(image.os, 'pread', replace_after_read)
        _assert_error(lambda: reader.read_verified(record2.image), 'image_metadata_changed')
    assert exercised['replacement']


def test_final_path_stat_catches_same_byte_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    path = Path(record.image.path)
    original = path.read_bytes()
    expected = next(entry for entry in index.files if entry.path == record.image.path)
    real_pread = os.pread
    real_fstat = os.fstat
    first_metadata: list[os.stat_result] = []

    def stable_original(fd: int) -> os.stat_result:
        current = real_fstat(fd)
        if current.st_ino == expected.inode and current.st_dev == expected.device:
            if not first_metadata:
                first_metadata.append(current)
            return first_metadata[0]
        return current

    def replace_after_read(fd: int, size: int, offset: int) -> bytes:
        result = real_pread(fd, size, offset)
        if offset == record.image.size:
            replacement = path.parent / 'same.png'
            replacement.write_bytes(original)
            os.replace(replacement, path)
        return result

    with image.VerifiedImageReader(index) as reader:
        monkeypatch.setattr(image.os, 'fstat', stable_original)
        monkeypatch.setattr(image.os, 'pread', replace_after_read)
        _assert_error(lambda: reader.read_verified(record.image), 'image_path_replaced')
    assert first_metadata


def test_reader_is_not_picklable_or_reusable_after_close(tmp_path: Path) -> None:
    _fixture, context, index = _index(tmp_path)
    reader = image.VerifiedImageReader(index)
    _assert_error(lambda: pickle.dumps(reader), 'reader_not_picklable')
    _assert_error(lambda: copy.copy(reader), 'reader_not_copyable')
    reader.close()
    _assert_error(lambda: reader.read_verified(_record(context).image), 'reader_closed')


def _spawn_read(index: image.VerifiedImageIndex, bound: inventory.BoundFile, queue: object) -> None:
    with image.VerifiedImageReader(index) as reader:
        verified = reader.read_verified(bound)
        queue.put((verified.sha256, len(verified.payload)))


@pytest.mark.parametrize(
    'method',
    [name for name in ('spawn', 'fork', 'forkserver') if name in multiprocessing.get_all_start_methods()],
)
def test_worker_reopens_root_and_reads_by_value(tmp_path: Path, method: str) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    ctx = multiprocessing.get_context(method)
    queue = ctx.Queue()
    process = ctx.Process(target=_spawn_read, args=(index, record.image, queue))
    process.start()
    process.join(30)
    assert process.exitcode == 0
    assert queue.get(timeout=5) == (record.image.sha256, record.image.size)


@pytest.mark.parametrize('fmt', ['PNG', 'JPEG', 'WEBP', 'BMP', 'TIFF'])
def test_decode_valid_image_uses_only_bytesio(tmp_path: Path, fmt: str, monkeypatch: pytest.MonkeyPatch) -> None:
    record, index = _decode_fixture(tmp_path, fmt)
    from PIL import Image

    original_open = Image.open
    seen: list[object] = []

    def spy(source: object, *args: object, **kwargs: object) -> object:
        assert isinstance(source, io.BytesIO)
        seen.append(source)
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, 'open', spy)
    with image.VerifiedImageReader(index) as reader:
        decoded = reader.decode_verified(record)
    assert decoded.mode == 'RGB'
    assert decoded.size == (8, 4)
    assert seen


def test_decode_path_change_after_read_cannot_change_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, index = _decode_fixture(tmp_path)
    path = Path(record.image.path)
    original_read = image.VerifiedImageReader.read_verified

    def replacing_read(self: object, bound: inventory.BoundFile) -> image.VerifiedPayload:
        verified = original_read(self, bound)
        _write_png(path, color=(200, 0, 0))
        return verified

    monkeypatch.setattr(image.VerifiedImageReader, 'read_verified', replacing_read)
    with image.VerifiedImageReader(index) as reader:
        decoded = reader.decode_verified(record)
    assert decoded.getpixel((0, 0)) == (20, 40, 60)


def test_decode_rejects_bad_format_truncation_and_pixel_limit(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    root = fixture['root']
    target = root / 'train' / 'alpha.png'
    from PIL import Image

    Image.new('RGB', (8, 4)).save(target, format='JPEG')
    report = _report(fixture['artifact_bytes'], tmp_path, root)
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    with image.VerifiedImageReader(image.capture_image_index(context)) as reader:
        _assert_error(lambda: reader.decode_verified(_record(context)), 'image_format_mismatch')

    fixture2 = _fixture(tmp_path / 'large')
    large = fixture2['root'] / 'train' / 'alpha.png'
    Image.new('RGB', (image.MAX_IMAGE_PIXELS + 1, 1)).save(large, format='PNG')
    report2 = _report(fixture2['artifact_bytes'], tmp_path / 'large', fixture2['root'])
    context2 = inventory.build_bound_inventory(fixture2['artifact_bytes'], report2)
    with image.VerifiedImageReader(image.capture_image_index(context2)) as reader:
        _assert_error(lambda: reader.decode_verified(_record(context2)), 'image_pixel_limit')


def test_decode_rejects_multiframe_tiff(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    root = fixture['root']
    target = root / 'train' / 'multi.tif'
    (root / 'labels' / 'multi.txt').write_text('multi', encoding='utf-8')
    from PIL import Image

    first = Image.new('RGB', (2, 2), (0, 0, 0))
    second = Image.new('RGB', (2, 2), (255, 255, 255))
    first.save(target, format='TIFF', save_all=True, append_images=[second])
    report = _report(fixture['artifact_bytes'], tmp_path, root)
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    with image.VerifiedImageReader(image.capture_image_index(context)) as reader:
        _assert_error(lambda: reader.decode_verified(_record(context, 'multi.tif')), 'image_multiframe')


def test_fresh_minus_s_import_has_no_pillow_or_training_stack(tmp_path: Path) -> None:
    code = (
        'import sys; sys.path.insert(0, sys.argv[1]); '
        'import qalam_train_guard.image_reader as m; '
        'blocked={"PIL","qalam_ocr","numpy","torch","transformers","peft","trl",'
        '"cryptography","datasets"}; '
        'assert not any(name.split(".")[0] in blocked for name in sys.modules); '
        'assert m.MAX_IMAGE_PIXELS == 512*1024'
    )
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, '-S', '-c', code, str(root / 'src')],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_errors_are_sanitized(tmp_path: Path) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    with image.VerifiedImageReader(index) as reader:
        error = _assert_error(lambda: reader.read_verified(record.label), 'image_record_invalid')
    assert record.image.path not in repr(error)
    assert record.text not in repr(error)
    assert not hasattr(index, 'training_allowed')


def test_index_validation_and_reader_init_do_not_touch_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture, _context, index = _index(tmp_path)

    def forbidden(*_: object) -> None:
        raise AssertionError('filesystem access during validation')

    monkeypatch.setattr(image.os, 'open', forbidden)
    monkeypatch.setattr(image.os, 'pread', forbidden)
    reader = image.VerifiedImageReader(index)
    assert reader._descriptors == {}
    reader.close()


def test_reader_process_change_and_close_denies(tmp_path: Path) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    reader = image.VerifiedImageReader(index)
    reader._pid += 1
    _assert_error(lambda: reader.read_verified(record.image), 'reader_process_changed')
    reader.close()
    assert reader._descriptors == {}


def test_truncated_image_denies_decode(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    target = fixture['root'] / 'train' / 'alpha.png'
    target.write_bytes(b'\x89PNG\r\n\x1a\ntruncated')
    report = _report(fixture['artifact_bytes'], tmp_path, fixture['root'])
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    with image.VerifiedImageReader(image.capture_image_index(context)) as reader:
        _assert_error(lambda: reader.decode_verified(_record(context)), 'image_decode_failed')


def test_encoded_size_limit_denies_during_capture(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    target = fixture['root'] / 'train' / 'alpha.png'
    with target.open('wb') as handle:
        handle.truncate(image.MAX_ENCODED_BYTES + 1)
    report = _report(fixture['artifact_bytes'], tmp_path, fixture['root'])
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    _assert_error(lambda: image.capture_image_index(context), 'image_encoded_too_large')


def test_concurrent_same_byte_replacement_never_returns_unbound_pixels(tmp_path: Path) -> None:
    _fixture, context, index = _index(tmp_path)
    record = _record(context)
    path = Path(record.image.path)
    original = path.read_bytes()
    reader = image.VerifiedImageReader(index)
    stop = threading.Event()
    failures: list[BaseException] = []

    def replace_loop() -> None:
        try:
            while not stop.is_set():
                replacement = path.parent / 'racing.png'
                replacement.write_bytes(original)
                os.replace(replacement, path)
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=replace_loop)
    worker.start()
    try:
        for _ in range(20):
            try:
                verified = reader.read_verified(record.image)
            except image.ImageReadError:
                continue
            assert verified.sha256 == record.image.sha256
            assert verified.payload == original
    finally:
        stop.set()
        worker.join(10)
        reader.close()
    assert not failures

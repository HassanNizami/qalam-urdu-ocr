"""Frozen image identities and same-descriptor verified reads.

Only :func:`capture_image_index` and :class:`VerifiedImageReader` touch the
filesystem.  The frozen index contains identities, never file descriptors or
image payloads.  Every process opens its own root directory descriptors, reads
exact bytes with ``pread``, verifies them before any decode, and decodes only an
in-memory ``BytesIO`` object.  This is integrity evidence, not authorization.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import binding as _binding
from . import effective_config as _effective
from . import inventory as _inventory

__all__ = [
    'MAX_ENCODED_BYTES',
    'MAX_IMAGE_PIXELS',
    'ExpectedFile',
    'ImageReadError',
    'RootSpec',
    'VerifiedImageIndex',
    'VerifiedImageReader',
    'VerifiedPayload',
    'capture_image_index',
]

MAX_ENCODED_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 512 * 1024
_READ_CHUNK = 1024 * 1024
_IMAGE_ROLES = frozenset({'train_image', 'val_image', 'manifest_image'})
_FORMATS = {
    '.png': 'PNG',
    '.jpg': 'JPEG',
    '.jpeg': 'JPEG',
    '.webp': 'WEBP',
    '.bmp': 'BMP',
    '.tif': 'TIFF',
    '.tiff': 'TIFF',
}
_DIR_FLAGS = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
_FILE_FLAGS = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)


class ImageReadError(ValueError):
    """Sanitized fail-closed image identity/read/decode error."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(reason_code: str) -> None:
    raise ImageReadError(reason_code) from None


def _close(descriptor: int) -> None:
    if descriptor < 0:
        return
    try:
        os.close(descriptor)
    except OSError:
        pass


@dataclass(frozen=True, slots=True)
class RootSpec:
    path: str
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class ExpectedFile:
    path: str
    root_path: str
    size: int
    sha256: str
    device: int
    inode: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True, slots=True)
class VerifiedImageIndex:
    context_sha256: str
    roots: tuple[RootSpec, ...]
    files: tuple[ExpectedFile, ...]
    index_sha256: str


@dataclass(frozen=True, slots=True)
class VerifiedPayload:
    path: str
    payload: bytes
    sha256: str
    device: int
    inode: int


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
        _fail('index_not_serializable')
    raise AssertionError('unreachable')


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _root_object(root: RootSpec) -> dict[str, Any]:
    return {'path': root.path, 'device': root.device, 'inode': root.inode}


def _file_object(entry: ExpectedFile) -> dict[str, Any]:
    return {
        'path': entry.path,
        'root_path': entry.root_path,
        'size': entry.size,
        'sha256': entry.sha256,
        'device': entry.device,
        'inode': entry.inode,
        'mtime_ns': entry.mtime_ns,
        'ctime_ns': entry.ctime_ns,
    }


def _index_object(index: VerifiedImageIndex) -> dict[str, Any]:
    return {
        'context_sha256': index.context_sha256,
        'roots': [_root_object(root) for root in index.roots],
        'files': [_file_object(entry) for entry in index.files],
    }


def _absolute(value: object, code: str = 'path_invalid') -> str:
    if type(value) is not str or not value or chr(0) in value or not _binding._strict_text(value):
        _fail(code)
    if os.name != 'posix' or not value.startswith('/'):
        _fail('platform_unsupported' if os.name != 'posix' else code)
    if value.startswith('//') and not value.startswith('///'):
        _fail(code)
    normalized = os.path.normpath(value)
    if normalized != value or '/../' in value or value.endswith('/..'):
        _fail(code)
    return normalized


def _identity(device: object, inode: object, code: str) -> tuple[int, int]:
    if (
        type(device) is not int
        or type(inode) is not int
        or device < 0
        or inode < 0
    ):
        _fail(code)
    return device, inode


def _validate_index(index: object) -> VerifiedImageIndex:
    if type(index) is not VerifiedImageIndex:
        _fail('index_type_invalid')
    if not _binding._is_hash(index.context_sha256):
        _fail('index_context_invalid')
    if type(index.roots) is not tuple or not index.roots:
        _fail('index_roots_invalid')
    roots: dict[str, RootSpec] = {}
    for root in index.roots:
        if type(root) is not RootSpec:
            _fail('index_roots_invalid')
        path = _absolute(root.path, 'index_roots_invalid')
        device, inode = _identity(root.device, root.inode, 'index_roots_invalid')
        if path in roots:
            _fail('index_roots_invalid')
        roots[path] = RootSpec(path, device, inode)
    if tuple(roots[path] for path in sorted(roots)) != index.roots:
        _fail('index_root_order_invalid')
    if type(index.files) is not tuple or not index.files:
        _fail('index_files_invalid')
    files: dict[str, ExpectedFile] = {}
    for entry in index.files:
        if type(entry) is not ExpectedFile:
            _fail('index_files_invalid')
        path = _absolute(entry.path, 'index_files_invalid')
        root_path = _absolute(entry.root_path, 'index_files_invalid')
        if root_path not in roots:
            _fail('index_file_root_invalid')
        _relative(path, root_path)
        if type(entry.size) is not int or entry.size < 0 or entry.size > MAX_ENCODED_BYTES:
            _fail('index_file_size_invalid')
        if not _binding._is_hash(entry.sha256):
            _fail('index_file_hash_invalid')
        _identity(entry.device, entry.inode, 'index_files_invalid')
        if type(entry.mtime_ns) is not int or type(entry.ctime_ns) is not int:
            _fail('index_file_metadata_invalid')
        if path in files:
            _fail('index_file_duplicate')
        files[path] = ExpectedFile(
            path,
            root_path,
            entry.size,
            entry.sha256,
            entry.device,
            entry.inode,
            entry.mtime_ns,
            entry.ctime_ns,
        )
    if tuple(files[path] for path in sorted(files)) != index.files:
        _fail('index_file_order_invalid')
    if not _binding._is_hash(index.index_sha256):
        _fail('index_digest_invalid')
    draft = VerifiedImageIndex(
        index.context_sha256,
        tuple(roots[path] for path in sorted(roots)),
        tuple(files[path] for path in sorted(files)),
        index.index_sha256,
    )
    if index.index_sha256 != _digest(_index_object(draft)):
        _fail('index_digest_mismatch')
    return draft


def _relative(path: str, root: str) -> str:
    if root == '/':
        relative = path[1:] if path.startswith('/') else ''
    elif path.startswith(root + '/'):
        relative = path[len(root) + 1:]
    else:
        relative = ''
    if (
        not relative
        or '\\' in relative
        or relative.startswith('/')
        or any(part in ('', '.', '..') for part in relative.split('/'))
    ):
        _fail('image_relative_invalid')
    return relative


def _open_root(path: str) -> tuple[int, os.stat_result]:
    path = _absolute(path, 'root_path_invalid')
    descriptor = -1
    try:
        descriptor = os.open('/', _DIR_FLAGS)
        if path != '/':
            for part in path.strip('/').split('/'):
                following = os.open(part, _DIR_FLAGS, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = following
        metadata = os.fstat(descriptor)
        if not _binding.stat.S_ISDIR(metadata.st_mode):
            _fail('root_not_directory')
        return descriptor, metadata
    except ImageReadError:
        _close(descriptor)
        raise
    except OSError:
        _close(descriptor)
        _fail('root_open_failed')
    raise AssertionError('unreachable')


def _open_file(root_descriptor: int, relative: str) -> tuple[int, int, str]:
    parts = relative.split('/')
    parent = -1
    descriptor = -1
    try:
        parent = os.dup(root_descriptor)
        for part in parts[:-1]:
            following = os.open(part, _DIR_FLAGS, dir_fd=parent)
            os.close(parent)
            parent = following
        descriptor = os.open(parts[-1], _FILE_FLAGS, dir_fd=parent)
        return descriptor, parent, parts[-1]
    except OSError:
        _close(descriptor)
        _close(parent)
        _fail('image_open_failed')
    raise AssertionError('unreachable')


def _metadata_matches(metadata: os.stat_result, expected: ExpectedFile) -> bool:
    return (
        _binding.stat.S_ISREG(metadata.st_mode)
        and metadata.st_dev == expected.device
        and metadata.st_ino == expected.inode
        and metadata.st_size == expected.size
        and metadata.st_mtime_ns == expected.mtime_ns
        and metadata.st_ctime_ns == expected.ctime_ns
    )


def _capture_file(root: RootSpec, descriptor: int, bound: _inventory.BoundFile) -> ExpectedFile:
    relative = _relative(bound.path, root.path)
    descriptor_out = -1
    parent = -1
    try:
        descriptor_out, parent, _name = _open_file(descriptor, relative)
        metadata = os.fstat(descriptor_out)
        if metadata.st_size != bound.size:
            _fail('image_size_mismatch')
        expected = ExpectedFile(
            bound.path,
            root.path,
            bound.size,
            bound.sha256,
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        )
        if not _metadata_matches(metadata, expected) or not _binding._is_hash(expected.sha256):
            _fail('image_identity_invalid')
        if expected.size > MAX_ENCODED_BYTES:
            _fail('image_encoded_too_large')
        return expected
    except ImageReadError:
        raise
    except OSError:
        _fail('image_identity_failed')
    finally:
        _close(descriptor_out)
        _close(parent)
    raise AssertionError('unreachable')


def capture_image_index(context: _inventory.BoundInventory) -> VerifiedImageIndex:
    """Capture frozen root/file identities without reading any image payload."""
    try:
        _inventory.canonical_context_bytes(context)
        artifact = _effective.parse_effective_config(context.effective_config_bytes)
    except (_effective.EffectiveConfigError, _inventory.InventoryError):
        _fail('index_context_invalid')
    root_paths = [artifact['data_root'], *artifact['synth_roots']]
    roots: list[RootSpec] = []
    descriptors: dict[str, int] = {}
    try:
        for path in sorted(root_paths):
            descriptor, metadata = _open_root(path)
            root = RootSpec(path, metadata.st_dev, metadata.st_ino)
            roots.append(root)
            descriptors[path] = descriptor
        root_by_path = {root.path: root for root in roots}
        expected: list[ExpectedFile] = []
        for bound in context.files:
            if not _IMAGE_ROLES.intersection(bound.roles):
                continue
            matches = [
                root for root in roots
                if root.path == '/'
                or bound.path == root.path
                or bound.path.startswith(root.path + '/')
            ]
            if len(matches) != 1:
                _fail('image_root_ambiguous')
            root = matches[0]
            expected.append(_capture_file(root_by_path[root.path], descriptors[root.path], bound))
        draft = VerifiedImageIndex(
            context.context_sha256,
            tuple(roots),
            tuple(sorted(expected, key=lambda entry: entry.path)),
            '',
        )
        draft = VerifiedImageIndex(
            draft.context_sha256,
            draft.roots,
            draft.files,
            _digest(_index_object(draft)),
        )
        return _validate_index(draft)
    finally:
        for descriptor in descriptors.values():
            try:
                os.close(descriptor)
            except OSError:
                pass


class VerifiedImageReader:
    """Per-process FD owner; only its frozen index may cross process boundaries."""

    def __init__(self, index: VerifiedImageIndex) -> None:
        self._index = _validate_index(index)
        self._expected = {entry.path: entry for entry in index.files}
        self._roots = {root.path: root for root in index.roots}
        self._descriptors: dict[str, int] = {}
        self._pid = os.getpid()
        self._closed = False

    def __enter__(self) -> VerifiedImageReader:
        self._check_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __getstate__(self) -> None:
        _fail('reader_not_picklable')

    def __copy__(self) -> None:
        _fail('reader_not_copyable')

    def __deepcopy__(self, _: object) -> None:
        _fail('reader_not_copyable')

    def _check_open(self) -> None:
        if self._closed:
            _fail('reader_closed')
        if os.getpid() != self._pid:
            _fail('reader_process_changed')

    def _root_descriptor(self, root: RootSpec) -> int:
        self._check_open()
        existing = self._descriptors.get(root.path)
        if existing is not None:
            metadata = os.fstat(existing)
            if (metadata.st_dev, metadata.st_ino) != (root.device, root.inode):
                _fail('root_identity_mismatch')
            return existing
        descriptor, metadata = _open_root(root.path)
        if (metadata.st_dev, metadata.st_ino) != (root.device, root.inode):
            _close(descriptor)
            _fail('root_identity_mismatch')
        self._descriptors[root.path] = descriptor
        return descriptor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for descriptor in self._descriptors.values():
            try:
                os.close(descriptor)
            except OSError:
                pass
        self._descriptors.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def read_verified(self, bound: _inventory.BoundFile) -> VerifiedPayload:
        self._check_open()
        if type(bound) is not _inventory.BoundFile or not _IMAGE_ROLES.intersection(bound.roles):
            _fail('image_record_invalid')
        expected = self._expected.get(bound.path)
        if expected is None:
            _fail('image_not_bound')
        if bound.size != expected.size or bound.sha256 != expected.sha256:
            _fail('image_binding_mismatch')
        root = self._roots[expected.root_path]
        relative = _relative(expected.path, root.path)
        descriptor = -1
        parent = -1
        try:
            descriptor, parent, name = _open_file(self._root_descriptor(root), relative)
            before = os.fstat(descriptor)
            if not _metadata_matches(before, expected):
                _fail('image_identity_mismatch')
            chunks: list[bytes] = []
            offset = 0
            while offset < expected.size:
                chunk = os.pread(descriptor, min(_READ_CHUNK, expected.size - offset), offset)
                if not chunk:
                    _fail('image_short_read')
                chunks.append(chunk)
                offset += len(chunk)
            if os.pread(descriptor, 1, offset):
                _fail('image_overlong_read')
            payload = b''.join(chunks)
            if len(payload) != expected.size:
                _fail('image_short_read')
            digest = hashlib.sha256(payload).hexdigest()
            if digest != expected.sha256:
                _fail('image_digest_mismatch')
            after = os.fstat(descriptor)
            if not _metadata_matches(after, expected):
                _fail('image_metadata_changed')
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if not _metadata_matches(current, expected):
                _fail('image_path_replaced')
            return VerifiedPayload(expected.path, payload, digest, expected.device, expected.inode)
        except ImageReadError:
            raise
        except OSError:
            _fail('image_read_failed')
        finally:
            _close(descriptor)
            _close(parent)

    def decode_verified(self, record: _inventory.InventoryRecord) -> Any:
        if type(record) is not _inventory.InventoryRecord:
            _fail('image_record_invalid')
        verified = self.read_verified(record.image)
        suffix = Path(record.image.path).suffix.lower()
        expected_format = _FORMATS.get(suffix)
        if expected_format is None:
            _fail('image_format_invalid')
        try:
            from PIL import Image

            with Image.open(io.BytesIO(verified.payload)) as source:
                if source.format != expected_format:
                    _fail('image_format_mismatch')
                if getattr(source, 'n_frames', 1) != 1:
                    _fail('image_multiframe')
                width, height = source.size
                if (
                    type(width) is not int
                    or type(height) is not int
                    or width <= 0
                    or height <= 0
                    or width * height > MAX_IMAGE_PIXELS
                ):
                    _fail('image_pixel_limit')
                source.load()
                rgb = source.convert('RGB')
                rgb.load()
                return rgb
        except ImageReadError:
            raise
        except Exception:
            _fail('image_decode_failed')
        raise AssertionError('unreachable')

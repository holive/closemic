"""Local ClearVoice renders. Never cache the blend or finishing EQ."""
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile

from .engines import WEIGHTS


def digest(path):
    with path.open('rb') as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def cache_path(folder, source, device):
    # Bump for changes in decoding, chunk boundaries, resampling or model input.
    version = 'clearvoice-0.1.2-v1'
    key = f'{version}:{WEIGHTS["clearvoice"][2]}:{device}:{digest(source)}'
    return folder / (sha256(key.encode()).hexdigest() + '.wav')


def valid(path):
    try:
        return path.with_suffix('.sha256').read_bytes() == digest(path).encode()
    except FileNotFoundError:
        return False


def publish(rendered, path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        copy = Path(directory) / 'clean.wav'
        # Keep the cache independent of user outputs and support other volumes.
        shutil.copyfile(rendered, copy)
        copy.chmod(0o600)
        check = copy.with_suffix('.sha256')
        check.write_text(digest(copy))
        copy.replace(path)
        check.replace(path.with_suffix('.sha256'))

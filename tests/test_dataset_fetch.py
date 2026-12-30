"""Tests for the benchmark dataset cache and loaders.

The tests here never reach the network: the cache, the digest check and the
offline path are exercised against files written into ``tmp_path``. The loaders
themselves are covered by ``test_benchmark_loaders.py``, which is marked
``network`` and skipped unless the datasets are already cached.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from threading import Event, Lock

import pytest

from causalml.dataset import clear_data_dir, get_data_home
from causalml.dataset._base import DATA_HOME_ENV, DEFAULT_DATA_HOME, fetch_remote

CONTENT = b"benchmark,data\n1,2\n"
DIGEST = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    """Point the cache at a temporary directory for the duration of a test."""
    monkeypatch.setenv(DATA_HOME_ENV, str(tmp_path / "cache"))
    return tmp_path / "cache"


def _seed(path, content=CONTENT):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_get_data_home_prefers_the_argument_then_the_environment(tmp_path, monkeypatch):
    """Resolution order is argument, then CAUSALML_DATA, then the default.

    The default itself is asserted on the constant rather than by calling with no
    environment set, which would create a directory in the developer's home.
    """
    monkeypatch.setenv(DATA_HOME_ENV, str(tmp_path / "from_env"))

    assert get_data_home() == tmp_path / "from_env"
    assert get_data_home(tmp_path / "explicit") == tmp_path / "explicit"
    assert (tmp_path / "explicit").is_dir()
    assert DEFAULT_DATA_HOME == "~/causalml-data"


def test_fetch_remote_returns_the_cached_file_without_downloading(data_home):
    """A cached file whose digest matches is used as is."""
    _seed(data_home / "cached.csv")

    path = fetch_remote(
        url="https://example.invalid/cached.csv",
        filename="cached.csv",
        sha256=DIGEST,
        download_if_missing=False,
    )

    assert path.read_bytes() == CONTENT


def test_fetch_remote_raises_when_missing_and_offline(data_home):
    """`download_if_missing=False` names the file it wanted and the source."""
    with pytest.raises(OSError, match="download_if_missing=False"):
        fetch_remote(
            url="https://example.invalid/absent.csv",
            filename="absent.csv",
            sha256=DIGEST,
            download_if_missing=False,
            dataset_name="Absent",
        )


def test_fetch_remote_rejects_a_cached_file_with_the_wrong_digest(data_home):
    """A corrupted cache entry is not silently used.

    The digest is the whole point of the check: a truncated download, or an HTML
    error page saved under the dataset's name, is still a readable file. Without
    verification it would be parsed and reported as a benchmark result.
    """
    _seed(data_home / "corrupt.csv", b"not the data you wanted")

    with pytest.raises(OSError):
        fetch_remote(
            url="https://example.invalid/corrupt.csv",
            filename="corrupt.csv",
            sha256=DIGEST,
            download_if_missing=False,
            dataset_name="Corrupt",
        )


def test_fetch_remote_verifies_the_digest_after_downloading(data_home, monkeypatch):
    """A download whose digest does not match is deleted rather than returned."""

    def fake_urlretrieve(url, path):
        with open(path, "wb") as f:
            f.write(b"something else entirely")

    monkeypatch.setattr("causalml.dataset._base.urlretrieve", fake_urlretrieve)

    with pytest.raises(OSError, match="expected"):
        fetch_remote(
            url="https://example.invalid/wrong.csv",
            filename="wrong.csv",
            sha256=DIGEST,
            dataset_name="Wrong",
        )

    assert not (data_home / "wrong.csv").exists()


def test_fetch_remote_keeps_a_download_whose_digest_matches(data_home, monkeypatch):
    """The happy path writes the file to the cache and returns it."""

    def fake_urlretrieve(url, path):
        with open(path, "wb") as f:
            f.write(CONTENT)

    monkeypatch.setattr("causalml.dataset._base.urlretrieve", fake_urlretrieve)

    path = fetch_remote(
        url="https://example.invalid/good.csv", filename="good.csv", sha256=DIGEST
    )

    assert path == data_home / "good.csv"
    assert path.read_bytes() == CONTENT


def test_fetch_remote_is_safe_for_concurrent_downloads(data_home, monkeypatch):
    """Two concurrent fetches of one dataset must not corrupt each other.

    Both callers download the same file into one shared cache directory at the
    same time. Modeled on the reproduction in issue #1469: caller A writes part
    of its download and pauses; caller B then runs through its own cache check
    and begins downloading; finally both are resumed. Both callers must return
    the published cache path, and the cache file must match the expected digest.

    Before the fix the download went straight to the shared final path, so B saw
    A's partial file, deleted it as corrupt and re-downloaded; A and B then
    destroyed each other's files and both raised, leaving no cache file.
    """
    started = [Event(), Event()]
    resume = [Event(), Event()]
    ids = count()
    lock = Lock()

    def paused_urlretrieve(url, path, *args, **kwargs):
        with lock:
            idx = next(ids)
        with open(path, "wb") as f:
            f.write(CONTENT[: len(CONTENT) // 2])
            f.flush()
            started[idx].set()
            assert resume[idx].wait(10)
            f.write(CONTENT[len(CONTENT) // 2 :])
        return str(path), None

    monkeypatch.setattr("causalml.dataset._base.urlretrieve", paused_urlretrieve)

    kwargs = dict(
        url="https://example.invalid/shared.csv", filename="shared.csv", sha256=DIGEST
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(fetch_remote, **kwargs)
        try:
            assert started[0].wait(10)
            second = pool.submit(fetch_remote, **kwargs)
            assert started[1].wait(10)
            resume[0].set()
            path_a = first.result(timeout=10)
            resume[1].set()
            path_b = second.result(timeout=10)
        finally:
            for event in resume:
                event.set()

    assert path_a == data_home / "shared.csv"
    assert path_b == data_home / "shared.csv"
    assert (data_home / "shared.csv").read_bytes() == CONTENT


def test_offline_lookup_during_download_does_not_disturb_it(data_home, monkeypatch):
    """An offline lookup must not delete or interrupt an in-progress download.

    While one caller is downloading, a concurrent `download_if_missing=False`
    lookup for the same file reports a cache miss, but it must not delete the
    in-progress download; the active download then still publishes a file whose
    digest matches.

    Before the fix the offline branch unlinked the shared final path when its
    digest did not match, destroying the partial download in progress at that
    path, so the active download then failed with the file gone.
    """
    started = Event()
    resume = Event()

    def paused_urlretrieve(url, path, *args, **kwargs):
        with open(path, "wb") as f:
            f.write(CONTENT[: len(CONTENT) // 2])
            f.flush()
            started.set()
            assert resume.wait(10)
            f.write(CONTENT[len(CONTENT) // 2 :])
        return str(path), None

    monkeypatch.setattr("causalml.dataset._base.urlretrieve", paused_urlretrieve)

    with ThreadPoolExecutor(max_workers=1) as pool:
        download = pool.submit(
            fetch_remote,
            url="https://example.invalid/shared.csv",
            filename="shared.csv",
            sha256=DIGEST,
        )
        try:
            assert started.wait(10)
            with pytest.raises(OSError, match="download_if_missing=False"):
                fetch_remote(
                    url="https://example.invalid/shared.csv",
                    filename="shared.csv",
                    sha256=DIGEST,
                    download_if_missing=False,
                )
        finally:
            resume.set()
        path = download.result(timeout=10)

    assert path == data_home / "shared.csv"
    assert (data_home / "shared.csv").read_bytes() == CONTENT


def test_clear_data_dir_removes_the_cache(data_home):
    """A bad cache is one call away from being recoverable."""
    _seed(data_home / "cached.csv")

    clear_data_dir()

    assert not (data_home / "cached.csv").exists()

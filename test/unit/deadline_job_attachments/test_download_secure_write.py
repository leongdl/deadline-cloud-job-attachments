# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Security tests for the download content write.

A root worker agent downloads job attachments into a session directory the job user
can write. The destination path must not be resolved by path at write time: a job
user who races a symbolic link into the path could otherwise redirect a root write,
truncation, or timestamp update onto a file outside the download tree.

The descriptor-relative path runs only when the process has a privilege boundary
against the job user (``download._use_secure_download_writes``). An autouse fixture
models that boundary so the tests do not depend on the user that runs them;
``TestSecureWriteGate`` tests the decision itself.
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import stat
import sys
from collections import defaultdict
from pathlib import Path
from threading import Lock
from typing import Any, Callable, DefaultDict, Iterator, List, Optional
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.exceptions import ClientError

import deadline
from deadline.job_attachments import _secure_fs, download
from deadline.job_attachments._incremental_downloads import _manifest_s3_downloads
from deadline.job_attachments._incremental_downloads._manifest_s3_downloads import (
    _download_file,
    _download_manifest_and_make_paths_absolute,
    _is_within_source_root,
)
from deadline.job_attachments.asset_manifests import HashAlgorithm
from deadline.job_attachments.asset_manifests.decode import decode_manifest
from deadline.job_attachments.asset_manifests.v2023_03_03 import ManifestPath
from deadline.job_attachments.download import (
    download_files_from_manifests,
    mount_vfs_from_manifests,
)
from deadline.job_attachments.exceptions import JobAttachmentsError, PathOutsideDirectoryError
from deadline.job_attachments.models import FileConflictResolution
from deadline.job_attachments.os_file_permission import PosixFileSystemPermissionSettings

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="The descriptor-relative write path is POSIX-only."
)

_REAL_USE_SECURE_DOWNLOAD_WRITES = download._use_secure_download_writes


@pytest.fixture(autouse=True)
def _privilege_boundary(monkeypatch):
    """Model a root agent downloading for a distinct job user."""
    monkeypatch.setattr(download, "_use_secure_download_writes", lambda *args: True)
    monkeypatch.setattr(_manifest_s3_downloads, "_use_secure_download_writes", lambda *args: True)


PAYLOAD = b"downloaded-bytes"
MANIFEST_MTIME_US = 1234000000  # 1234 seconds
VICTIM_TEXT = "root only\n"
VICTIM_MTIME = 1_000_000


class _FakeTransferManager:
    """Writes PAYLOAD into the file object s3transfer is given, like a seekable download."""

    def __init__(self, during_transfer: Optional[Callable[[Any], None]] = None) -> None:
        self.calls: List[Any] = []
        self._during_transfer = during_transfer

    def download(self, bucket, key, fileobj, subscribers):
        self.calls.append(fileobj)
        assert not isinstance(fileobj, str), "POSIX downloads must not pass a path string"
        fileobj.write(PAYLOAD)
        if self._during_transfer is not None:
            self._during_transfer(fileobj)
        future = MagicMock()
        future.result.return_value = None
        return future


def _make_victim(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "root-only.txt"
    victim.write_text(VICTIM_TEXT)
    os.utime(victim, (VICTIM_MTIME, VICTIM_MTIME))
    return victim


def _assert_victim_untouched(victim: Path) -> None:
    assert victim.read_text() == VICTIM_TEXT
    assert os.stat(victim).st_mtime == VICTIM_MTIME
    assert sorted(p.name for p in victim.parent.iterdir()) == [victim.name]


def _run_download_file(
    download_dir: Path,
    rel_path: str,
    transfer_manager: Any,
    resolution: FileConflictResolution,
    os_user: Optional[str] = None,
    after_check: Optional[Callable[[], None]] = None,
):
    """
    Run download_file. ``after_check`` runs right after the path-based containment
    check, which models the job user winning the race between that check and the write.
    """
    real_ensure = download._ensure_paths_within_directory

    def ensure_then_race(root_path, paths):
        real_ensure(root_path, paths)
        if after_check is not None:
            after_check()

    file = ManifestPath(path=rel_path, hash="a" * 32, size=len(PAYLOAD), mtime=MANIFEST_MTIME_US)
    collision_dict: DefaultDict[str, int] = defaultdict(int)
    with (
        patch(f"{deadline.__package__}.job_attachments.download.get_s3_client"),
        patch(
            f"{deadline.__package__}.job_attachments.download.get_s3_transfer_manager",
            return_value=transfer_manager,
        ),
        patch.object(download, "_ensure_paths_within_directory", ensure_then_race),
    ):
        return download._download_file(
            file,
            HashAlgorithm.XXH128,
            str(download_dir),
            Lock(),
            collision_dict,
            "test-bucket",
            "rootPrefix/Data",
            MagicMock(),
            file_conflict_resolution=resolution,
            os_user=os_user,
        )


class TestDownloadFileSymlinkSafety:
    def test_overwrite_replaces_a_symlinked_destination_instead_of_following_it(self, tmp_path):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "session" / "assets"
        download_dir.mkdir(parents=True)

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(),
            FileConflictResolution.OVERWRITE,
            after_check=lambda: (download_dir / "frame.txt").symlink_to(victim),
        )

        _assert_victim_untouched(victim)
        dest = download_dir / "frame.txt"
        assert written == dest
        assert not dest.is_symlink()
        assert dest.read_bytes() == PAYLOAD
        assert os.stat(dest).st_mtime == MANIFEST_MTIME_US / 1_000_000
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    def test_create_copy_does_not_follow_a_symlinked_destination(self, tmp_path):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(),
            FileConflictResolution.CREATE_COPY,
            after_check=lambda: (download_dir / "frame.txt").symlink_to(victim),
        )

        _assert_victim_untouched(victim)
        assert (download_dir / "frame.txt").is_symlink()
        assert written == download_dir / "frame (1).txt"
        assert written.read_bytes() == PAYLOAD

    def test_create_copy_does_not_create_through_a_dangling_symlink(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(),
            FileConflictResolution.CREATE_COPY,
            after_check=lambda: (download_dir / "frame.txt").symlink_to(outside / "planted"),
        )

        assert list(outside.iterdir()) == []
        assert written == download_dir / "frame (1).txt"

    def test_skip_leaves_a_symlinked_destination_alone(self, tmp_path):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        transfer = _FakeTransferManager()

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            transfer,
            FileConflictResolution.SKIP,
            after_check=lambda: (download_dir / "frame.txt").symlink_to(victim),
        )

        assert written is None
        assert transfer.calls == []
        _assert_victim_untouched(victim)

    @pytest.mark.parametrize(
        "resolution", [FileConflictResolution.SKIP, FileConflictResolution.CREATE_COPY]
    )
    def test_destination_link_planted_during_download_is_not_followed(self, tmp_path, resolution):
        """
        Plant the symlink at the final name after the existence check, while the
        download is running. The publish uses linkat, which never replaces or follows
        the planted link: SKIP discards its download and CREATE_COPY takes the next
        copy name.
        """
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def plant_link(_fileobj):
            os.symlink(victim, download_dir / "frame.txt")

        transfer = _FakeTransferManager(during_transfer=plant_link)
        size, written = _run_download_file(download_dir, "frame.txt", transfer, resolution)

        _assert_victim_untouched(victim)
        assert (download_dir / "frame.txt").is_symlink()
        assert len(transfer.calls) == 1
        assert size == len(PAYLOAD)
        if resolution == FileConflictResolution.SKIP:
            assert written is None
            assert sorted(p.name for p in download_dir.iterdir()) == ["frame.txt"]
        else:
            assert written == download_dir / "frame (1).txt"
            assert written.read_bytes() == PAYLOAD
            assert sorted(p.name for p in download_dir.iterdir()) == [
                "frame (1).txt",
                "frame.txt",
            ]

    def test_open_time_swap_of_overwrite_temp_entry_is_refused(self, tmp_path, monkeypatch):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        real_open = os.open

        def open_hook(path, flags, *args, **kwargs):
            if (
                isinstance(path, str)
                and path.startswith(".deadline-download-")
                and kwargs.get("dir_fd") is not None
            ):
                os.symlink(victim, download_dir / path)
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", open_hook)
        transfer = _FakeTransferManager()
        with pytest.raises(OSError):
            _run_download_file(
                download_dir, "frame.txt", transfer, FileConflictResolution.OVERWRITE
            )

        assert transfer.calls == []
        _assert_victim_untouched(victim)

    @pytest.mark.parametrize("replace_with_own_file", [False, True])
    def test_temp_entry_moved_right_after_creation_is_refused(
        self, tmp_path, monkeypatch, replace_with_own_file
    ):
        """
        The job moves the new temporary entry away before it is checked, or replaces it
        with a file of its own. Neither may switch the download to the weaker match by
        type and size and get the job's file published.
        """
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        real_open = os.open

        def open_hook(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if (
                isinstance(path, str)
                and path.startswith(".deadline-download-")
                and kwargs.get("dir_fd") is not None
            ):
                (download_dir / path).rename(download_dir / "moved-away")
                if replace_with_own_file:
                    (download_dir / path).write_bytes(b"")
                    # Make the entry the job's: a different owner than this process.
                    monkeypatch.setattr(os, "stat", _stat_with_other_owner(path))
            return fd

        monkeypatch.setattr(os, "open", open_hook)
        transfer = _FakeTransferManager()
        with _placeholder_fstat_inodes(), pytest.raises(PathOutsideDirectoryError):
            _run_download_file(
                download_dir, "frame.txt", transfer, FileConflictResolution.OVERWRITE
            )

        assert transfer.calls == []
        assert not (download_dir / "frame.txt").exists()

    def test_swap_after_transfer_does_not_redirect_the_timestamp_update(self, tmp_path):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        dest.write_text("old\n")

        def plant_link(_fileobj):
            dest.unlink()
            dest.symlink_to(victim)

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(during_transfer=plant_link),
            FileConflictResolution.OVERWRITE,
        )

        _assert_victim_untouched(victim)
        assert written == dest
        assert not dest.is_symlink()
        assert dest.read_bytes() == PAYLOAD
        assert os.stat(dest).st_mtime == MANIFEST_MTIME_US / 1_000_000

    def test_root_agent_without_identity_refuses_a_symlinked_parent(self, tmp_path, monkeypatch):
        """
        None identity must fail closed for a root agent. The job swaps the parent for a
        link to an outside directory after the containment check; nothing is created
        there, and no transfer starts.
        """
        outside = tmp_path / "outside"
        outside.mkdir()
        download_dir = tmp_path / "assets"
        renders = download_dir / "renders"
        renders.mkdir(parents=True)
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        transfer = _FakeTransferManager()

        def swap_parent():
            renders.rmdir()
            renders.symlink_to(outside, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            _run_download_file(
                download_dir,
                "renders/frame.txt",
                transfer,
                FileConflictResolution.CREATE_COPY,
                after_check=swap_parent,
            )

        assert transfer.calls == []
        assert list(outside.iterdir()) == []

    def test_same_user_keeps_following_its_own_symlinked_parent(self, tmp_path, monkeypatch):
        # Same-user behavior: with no privilege boundary nothing is enforced. Forced off
        # so the test also holds when the suite runs as root.
        monkeypatch.setattr(
            _secure_fs, "_should_enforce_untrusted_paths", lambda *args, **kwargs: False
        )
        download_dir = tmp_path / "assets"
        real = download_dir / "real-renders"
        real.mkdir(parents=True)
        (download_dir / "renders").symlink_to(real, target_is_directory=True)

        _, written = _run_download_file(
            download_dir,
            "renders/frame.txt",
            _FakeTransferManager(),
            FileConflictResolution.CREATE_COPY,
        )

        assert written is not None
        assert (real / "frame.txt").read_bytes() == PAYLOAD

    def test_failed_download_removes_the_created_destination(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        transfer = MagicMock()
        transfer.download.return_value.result.side_effect = RuntimeError("network")

        with pytest.raises(Exception):
            _run_download_file(
                download_dir, "frame.txt", transfer, FileConflictResolution.OVERWRITE
            )

        assert list(download_dir.iterdir()) == []

    def test_retry_after_404_discards_partial_content(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        error = ClientError(
            {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, "GetObject"
        )
        keys: List[str] = []

        class _RetryTransfer:
            def download(self, bucket, key, fileobj, subscribers):
                keys.append(key)
                future = MagicMock()
                if len(keys) == 1:
                    fileobj.write(b"partial-junk-longer-than-payload")
                    future.result.side_effect = error
                else:
                    fileobj.write(PAYLOAD)
                    future.result.return_value = None
                return future

        _, written = _run_download_file(
            download_dir, "frame.txt", _RetryTransfer(), FileConflictResolution.CREATE_COPY
        )

        assert keys == [f"rootPrefix/Data/{'a' * 32}.xxh128", f"rootPrefix/Data/{'a' * 32}"]
        assert written.read_bytes() == PAYLOAD

    def test_real_s3transfer_does_not_close_the_file_object(self, tmp_path):
        """s3transfer's seekable output manager writes to, but does not close, a fileobj."""
        from boto3.s3.transfer import TransferConfig, create_transfer_manager
        from botocore.stub import Stubber

        s3_client = boto3.client("s3", region_name="us-west-2")
        stubber = Stubber(s3_client)
        stubber.add_response(
            "head_object",
            {"ContentLength": len(PAYLOAD)},
            {"Bucket": "test-bucket", "Key": "k"},
        )
        stubber.add_response(
            "get_object",
            {"Body": io.BytesIO(PAYLOAD), "ContentLength": len(PAYLOAD)},
        )
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        target = download._open_secure_download_target(
            download_dir / "frame.txt",
            FileConflictResolution.CREATE_COPY,
            Lock(),
            defaultdict(int),
        )
        assert target is not None
        with stubber:
            manager = create_transfer_manager(s3_client, TransferConfig())
            manager.download(bucket="test-bucket", key="k", fileobj=target.fileobj).result()
            manager.shutdown()
        assert not target.fileobj.closed
        target.commit(1234)
        assert (download_dir / "frame.txt").read_bytes() == PAYLOAD
        assert os.stat(download_dir / "frame.txt").st_mtime == 1234


def test_download_files_from_manifests_passes_the_job_identity(test_manifest_one: dict):
    manifest = decode_manifest(json.dumps(test_manifest_one))
    settings = PosixFileSystemPermissionSettings("job-user", "job-group", 0o20, 0o20)
    with (
        patch(f"{deadline.__package__}.job_attachments.download.get_s3_client"),
        patch(
            f"{deadline.__package__}.job_attachments.download._download_files_parallel",
            return_value=[],
        ) as mock_parallel,
        patch(f"{deadline.__package__}.job_attachments.download._set_fs_group"),
    ):
        download_files_from_manifests(
            "test-bucket", {"/root": manifest}, fs_permission_settings=settings
        )

    assert mock_parallel.call_args.kwargs["os_user"] == "job-user"
    assert mock_parallel.call_args.kwargs["os_group"] == "job-group"


def test_mount_vfs_rejects_a_merged_manifest_with_an_escaping_path(
    test_manifest_one: dict, tmp_path: Path
):
    """The previous manifest is job-writable; the merged result must be re-validated."""
    manifest = decode_manifest(json.dumps(test_manifest_one))
    escaping = decode_manifest(json.dumps(test_manifest_one))
    escaping.paths[0].path = "../../outside/escaped.txt"
    settings = PosixFileSystemPermissionSettings("test-user", "test-group", 0o31, 0o66)
    mount_point = str(tmp_path / "mnt")

    with (
        patch(f"{deadline.__package__}.job_attachments.download._set_fs_group"),
        patch(
            f"{deadline.__package__}.job_attachments.download._handle_existing_vfs",
            return_value=escaping,
        ),
        patch(
            f"{deadline.__package__}.job_attachments.download._write_manifest_to_temp_file"
        ) as mock_write,
        patch(
            f"{deadline.__package__}.job_attachments.download.VFSProcessManager.start"
        ) as mock_start,
    ):
        with pytest.raises(PathOutsideDirectoryError):
            mount_vfs_from_manifests(
                "test-bucket",
                {mount_point: manifest},
                boto3_session=boto3.Session(region_name="us-west-2"),
                session_dir=tmp_path,
                os_env_vars={},
                fs_permission_settings=settings,
            )

    mock_write.assert_not_called()
    mock_start.assert_not_called()


class TestIncrementalDownloadSymlinkSafety:
    def _download(self, path: Path, resolution: FileConflictResolution, body: bytes = PAYLOAD):
        s3_client = MagicMock()
        s3_client.get_object.return_value = {"Body": io.BytesIO(body)}
        progress = MagicMock()
        progress.track_progress_callback.return_value = True
        _download_file(
            ManifestPath(path=str(path), hash="a" * 32, size=len(PAYLOAD), mtime=MANIFEST_MTIME_US),
            HashAlgorithm.XXH128,
            Lock(),
            defaultdict(int),
            "test-bucket",
            "rootPrefix/Data",
            s3_client,
            MagicMock(),
            progress,
            resolution,
        )

    def test_overwrite_does_not_follow_a_symlinked_destination(self, tmp_path):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "outputs"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        dest.symlink_to(victim)

        self._download(dest, FileConflictResolution.OVERWRITE)

        _assert_victim_untouched(victim)
        assert not dest.is_symlink()
        assert dest.read_bytes() == PAYLOAD
        assert os.stat(dest).st_mtime == MANIFEST_MTIME_US / 1_000_000

    def test_create_copy_does_not_follow_a_symlinked_destination(self, tmp_path):
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "outputs"
        download_dir.mkdir()
        (download_dir / "frame.txt").symlink_to(victim)

        self._download(download_dir / "frame.txt", FileConflictResolution.CREATE_COPY)

        _assert_victim_untouched(victim)
        assert (download_dir / "frame (1).txt").read_bytes() == PAYLOAD

    def test_root_without_identity_refuses_a_symlinked_parent(self, tmp_path, monkeypatch):
        outside = tmp_path / "outside"
        outside.mkdir()
        download_dir = tmp_path / "outputs"
        download_dir.mkdir()
        (download_dir / "renders").symlink_to(outside, target_is_directory=True)
        monkeypatch.setattr(os, "geteuid", lambda: 0)

        with pytest.raises(PathOutsideDirectoryError):
            self._download(download_dir / "renders" / "frame.txt", FileConflictResolution.OVERWRITE)

        assert list(outside.iterdir()) == []

    def test_wrong_size_is_rejected_and_removed(self, tmp_path):
        download_dir = tmp_path / "outputs"
        download_dir.mkdir()
        with pytest.raises(Exception, match="incorrect size"):
            self._download(
                download_dir / "frame.txt", FileConflictResolution.CREATE_COPY, body=b"short"
            )
        assert list(download_dir.iterdir()) == []

    def test_dot_dot_path_is_rejected_before_the_write(self, tmp_path):
        with pytest.raises(PathOutsideDirectoryError):
            self._download(
                Path(f"{tmp_path}/outputs/../outside/x.txt"), FileConflictResolution.OVERWRITE
            )
        assert not (tmp_path / "outside").exists()

    def test_source_root_containment(self):
        import ntpath
        import posixpath

        assert _is_within_source_root(posixpath, "/src/root", "/src/root/a.txt")
        assert not _is_within_source_root(posixpath, "/src/root", "/src/rootless/a.txt")
        assert not _is_within_source_root(posixpath, "/src/root", "/src/other/a.txt")
        nt_root = ntpath.normcase(ntpath.normpath("C:\\Root"))
        assert _is_within_source_root(ntpath, nt_root, ntpath.normpath("c:\\root\\A.txt"))
        assert not _is_within_source_root(ntpath, nt_root, ntpath.normpath("C:\\Other\\a.txt"))

    def test_path_mapping_does_not_map_a_path_that_escapes_its_root(self):
        """An escaping path must not reach strict_transform, where another rule could map it."""
        manifest = MagicMock()
        manifest.paths = [
            ManifestPath(path="a.txt", hash="a" * 32, size=1, mtime=1),
            ManifestPath(path="../other-root/b.txt", hash="b" * 32, size=1, mtime=1),
        ]
        applier = MagicMock()
        applier.source_path_format = "POSIX"
        applier.strict_transform.side_effect = lambda p: Path("/dest") / Path(p).name
        output_manifests: List[Any] = [None]
        unmapped: List[Any] = []
        with patch.object(
            _manifest_s3_downloads,
            "_get_asset_root_and_manifest_from_s3_with_last_modified",
            return_value=(None, 1, manifest),
        ):
            _download_manifest_and_make_paths_absolute(
                0,
                {"jobAttachmentSettings": {"s3BucketName": "b"}},
                "job-1",
                "/src/root",
                "key",
                applier,
                MagicMock(),
                output_manifests,
                unmapped,
            )

        applier.strict_transform.assert_called_once_with("/src/root/a.txt")
        assert unmapped == [("job-1", "/src/other-root/b.txt")]
        assert [p.path for p in output_manifests[0][1].paths] == ["/dest/a.txt"]


class TestParentReferenceEscape:
    """
    The containment check resolves symbolic links, but the old write path collapsed
    ".." textually. With an in-tree link ``d`` pointing deep into the tree, the path
    ``d/../../../escaped.txt`` resolved inside the tree for the check and was written
    outside it.
    """

    def _tree_with_deep_link(self, tmp_path: Path) -> Path:
        download_dir = tmp_path / "jail" / "assets"
        deep = download_dir / "x" / "y" / "z"
        deep.mkdir(parents=True)
        (download_dir / "d").symlink_to(deep, target_is_directory=True)
        return download_dir

    def test_dot_dot_after_an_in_tree_symlink_is_refused(self, tmp_path):
        download_dir = self._tree_with_deep_link(tmp_path)
        transfer = _FakeTransferManager()

        with pytest.raises(PathOutsideDirectoryError):
            _run_download_file(
                download_dir,
                "d/../../../escaped.txt",
                transfer,
                FileConflictResolution.CREATE_COPY,
            )

        assert transfer.calls == []
        assert not (tmp_path / "escaped.txt").exists()
        assert not (tmp_path / "jail" / "escaped.txt").exists()
        assert not (download_dir / "escaped.txt").exists()

    def test_path_without_dot_dot_through_an_in_tree_symlink_still_works(
        self, tmp_path, monkeypatch
    ):
        # Same-user behavior, forced so the test also holds when the suite runs as root.
        monkeypatch.setattr(
            _secure_fs, "_should_enforce_untrusted_paths", lambda *args, **kwargs: False
        )
        download_dir = self._tree_with_deep_link(tmp_path)

        _, written = _run_download_file(
            download_dir, "d/frame.txt", _FakeTransferManager(), FileConflictResolution.CREATE_COPY
        )

        assert written == download_dir / "d" / "frame.txt"
        assert (download_dir / "x" / "y" / "z" / "frame.txt").read_bytes() == PAYLOAD

    def test_secure_target_refuses_a_dot_dot_component(self, tmp_path):
        download_dir = self._tree_with_deep_link(tmp_path)

        with pytest.raises(PathOutsideDirectoryError):
            download._open_secure_download_target(
                Path(f"{download_dir}/d/../../../escaped.txt"),
                FileConflictResolution.OVERWRITE,
                Lock(),
                defaultdict(int),
            )

        assert not (tmp_path / "jail" / "escaped.txt").exists()

    def test_incremental_download_refuses_dot_dot_after_an_in_tree_symlink(self, tmp_path):
        download_dir = self._tree_with_deep_link(tmp_path)
        s3_client = MagicMock()
        s3_client.get_object.return_value = {"Body": io.BytesIO(PAYLOAD)}

        with pytest.raises(PathOutsideDirectoryError):
            _download_file(
                ManifestPath(
                    path=f"{download_dir}/d/../../../escaped.txt",
                    hash="a" * 32,
                    size=len(PAYLOAD),
                    mtime=MANIFEST_MTIME_US,
                ),
                HashAlgorithm.XXH128,
                Lock(),
                defaultdict(int),
                "test-bucket",
                "rootPrefix/Data",
                s3_client,
                MagicMock(),
                MagicMock(),
                FileConflictResolution.OVERWRITE,
            )

        s3_client.get_object.assert_not_called()
        assert not (tmp_path / "jail" / "escaped.txt").exists()


class TestSecureTargetLifecycle:
    def test_overwrite_temp_entry_swapped_after_transfer_is_not_published(self, tmp_path):
        """
        The job replaces the .deadline-download-* temp entry with a link to a victim
        after the transfer. The timestamp goes to the written inode, the link is not
        renamed over the destination, and the victim is untouched.
        """
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        dest.write_text("old\n")
        swapped: List[str] = []

        def swap_temp_entry(_fileobj):
            (temp,) = [
                p for p in download_dir.iterdir() if p.name.startswith(".deadline-download-")
            ]
            temp.unlink()
            temp.symlink_to(victim)
            swapped.append(temp.name)

        with pytest.raises(PathOutsideDirectoryError):
            _run_download_file(
                download_dir,
                "frame.txt",
                _FakeTransferManager(during_transfer=swap_temp_entry),
                FileConflictResolution.OVERWRITE,
            )

        assert swapped
        _assert_victim_untouched(victim)
        assert not dest.is_symlink()
        assert dest.read_text() == "old\n"
        # The job's own link is left as it is; the agent never follows or unlinks it.
        assert (download_dir / swapped[0]).is_symlink()

    def test_abort_does_not_unlink_an_entry_that_was_replaced(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        target = download._open_secure_download_target(
            download_dir / "frame.txt",
            FileConflictResolution.CREATE_COPY,
            Lock(),
            defaultdict(int),
        )
        assert target is not None
        (temp,) = list(download_dir.iterdir())
        assert temp.name.startswith(".deadline-download-")
        temp.unlink()
        temp.write_text("job's own file\n")

        target.abort()

        assert temp.read_text() == "job's own file\n"
        assert not (download_dir / "frame.txt").exists()

    def test_abort_unlinks_the_entry_it_created(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        target = download._open_secure_download_target(
            download_dir / "frame.txt",
            FileConflictResolution.CREATE_COPY,
            Lock(),
            defaultdict(int),
        )
        assert target is not None

        target.abort()

        assert list(download_dir.iterdir()) == []

    def test_target_setup_failure_leaves_no_orphan_file(self, tmp_path, monkeypatch):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def failing_fdopen(*args, **kwargs):
            raise OSError("fdopen failed")

        monkeypatch.setattr(os, "fdopen", failing_fdopen)
        with pytest.raises(OSError, match="fdopen failed"):
            download._open_secure_download_target(
                download_dir / "frame.txt",
                FileConflictResolution.CREATE_COPY,
                Lock(),
                defaultdict(int),
            )

        assert list(download_dir.iterdir()) == []


def test_download_files_parallel_forwards_the_job_identity(tmp_path):
    """The real thread-pool fan-out passes os_user/os_group through to download_file."""
    files: List[Any] = [
        ManifestPath(path=name, hash="a" * 32, size=1, mtime=MANIFEST_MTIME_US)
        for name in ("a.txt", "b.txt")
    ]
    with patch.object(
        download, "_download_file", side_effect=lambda f, *a: (1, tmp_path / f.path)
    ) as mock_download:
        downloaded = download._download_files_parallel(
            files,
            HashAlgorithm.XXH128,
            2,
            str(tmp_path),
            "test-bucket",
            "rootPrefix/Data",
            MagicMock(),
            os_user="job-user",
            os_group="job-group",
        )

    assert sorted(downloaded) == sorted(str(tmp_path / f.path) for f in files)
    assert mock_download.call_count == 2
    for forwarded in mock_download.call_args_list:
        assert forwarded.args[12:14] == ("job-user", "job-group")


def test_oversized_manifest_is_refused_without_reading_it(tmp_path):
    """A sparse file larger than the cap is refused from its size, not read into memory."""
    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "wb") as f:
        f.truncate(download._MAX_MANIFEST_FILE_BYTES + 1)

    with pytest.raises(JobAttachmentsError, match="larger than"):
        download._read_manifest_file(manifest_path)


def test_manifest_at_the_size_cap_is_still_read(tmp_path, test_manifest_one: dict):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(test_manifest_one))
    with patch.object(download, "_MAX_MANIFEST_FILE_BYTES", manifest_path.stat().st_size):
        assert download._read_manifest_file(manifest_path) == decode_manifest(
            json.dumps(test_manifest_one)
        )


def test_posix_path_mapped_to_windows_is_not_mapped_through_a_backslash(monkeypatch):
    """
    "a\\..\\..\\x.txt" is one POSIX component, so it passes the source-format
    containment check, but a Windows destination reads it as three components and
    would leave the mapped root.
    """
    import ntpath

    monkeypatch.setattr(_manifest_s3_downloads, "_destination_os_path", lambda: ntpath)
    manifest = MagicMock()
    manifest.paths = [
        ManifestPath(path="ok.txt", hash="a" * 32, size=1, mtime=1),
        ManifestPath(path="a\\..\\..\\x.txt", hash="b" * 32, size=1, mtime=1),
        ManifestPath(path="C:evil.txt", hash="c" * 32, size=1, mtime=1),
    ]
    applier = MagicMock()
    applier.source_path_format = "POSIX"
    applier.strict_transform.side_effect = lambda p: "D:\\dest\\" + p[len("/src/root/") :]
    output_manifests: List[Any] = [None]
    unmapped: List[Any] = []
    with patch.object(
        _manifest_s3_downloads,
        "_get_asset_root_and_manifest_from_s3_with_last_modified",
        return_value=(None, 1, manifest),
    ):
        _download_manifest_and_make_paths_absolute(
            0,
            {"jobAttachmentSettings": {"s3BucketName": "b"}},
            "job-1",
            "/src/root",
            "key",
            applier,
            MagicMock(),
            output_manifests,
            unmapped,
        )

    applier.strict_transform.assert_called_once_with("/src/root/ok.txt")
    assert unmapped == [
        ("job-1", "/src/root/a\\..\\..\\x.txt"),
        ("job-1", "/src/root/C:evil.txt"),
    ]
    assert [p.path for p in output_manifests[0][1].paths] == ["D:\\dest\\ok.txt"]


def _open_descriptor_count() -> int:
    return len(os.listdir("/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"))


_KILLED_DOWNLOAD_SCRIPT = """
import sys
from collections import defaultdict
from threading import Lock
from unittest.mock import MagicMock, patch

from deadline.job_attachments import download
from deadline.job_attachments.asset_manifests import HashAlgorithm
from deadline.job_attachments.asset_manifests.v2023_03_03 import ManifestPath
from deadline.job_attachments.models import FileConflictResolution


class KillingTransferManager:
    def download(self, bucket, key, fileobj, subscribers):
        fileobj.write(b"partial")
        fileobj.flush()
        import os
        os._exit(9)


file = ManifestPath(path="frame.txt", hash="a" * 32, size=16, mtime=1234000000)
with patch.object(download, "get_s3_client"), patch.object(
    download, "get_s3_transfer_manager", return_value=KillingTransferManager()
), patch.object(download, "_use_secure_download_writes", return_value=True):
    download._download_file(
        file,
        HashAlgorithm.XXH128,
        sys.argv[1],
        Lock(),
        defaultdict(int),
        "test-bucket",
        "rootPrefix/Data",
        MagicMock(),
        file_conflict_resolution=FileConflictResolution[sys.argv[2]],
    )
"""


class TestAtomicPublish:
    """SKIP and CREATE_COPY publish under the final name only after a full download."""

    @pytest.mark.parametrize(
        "resolution", [FileConflictResolution.SKIP, FileConflictResolution.CREATE_COPY]
    )
    def test_hard_kill_leaves_no_partial_file_and_a_rerun_downloads(self, tmp_path, resolution):
        import subprocess

        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        result = subprocess.run(
            [sys.executable, "-c", _KILLED_DOWNLOAD_SCRIPT, str(download_dir), resolution.name],
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 9, result.stderr.decode()
        # Only the temporary entry survives the kill; the final name was never created.
        leftovers = [p.name for p in download_dir.iterdir()]
        assert not (download_dir / "frame.txt").exists()
        assert len(leftovers) == 1 and leftovers[0].startswith(".deadline-download-")

        size, written = _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), resolution
        )

        assert size == len(PAYLOAD)
        assert written == download_dir / "frame.txt"
        assert written.read_bytes() == PAYLOAD

    @pytest.mark.parametrize(
        "resolution", [FileConflictResolution.SKIP, FileConflictResolution.CREATE_COPY]
    )
    def test_failed_download_publishes_nothing(self, tmp_path, resolution):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def fail(fileobj):
            raise RuntimeError("transfer failed")

        with pytest.raises(Exception):
            _run_download_file(
                download_dir, "frame.txt", _FakeTransferManager(during_transfer=fail), resolution
            )

        assert list(download_dir.iterdir()) == []
        _, written = _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), resolution
        )
        assert written == download_dir / "frame.txt"
        assert written.read_bytes() == PAYLOAD

    @pytest.mark.parametrize(
        "resolution",
        [
            FileConflictResolution.SKIP,
            FileConflictResolution.CREATE_COPY,
            FileConflictResolution.OVERWRITE,
        ],
    )
    def test_normal_download_publishes_exactly_and_leaks_nothing(self, tmp_path, resolution):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        before = _open_descriptor_count()

        _, written = _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), resolution
        )

        assert _open_descriptor_count() == before
        assert written == download_dir / "frame.txt"
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]
        assert written.read_bytes() == PAYLOAD
        assert os.stat(written).st_nlink == 1
        assert os.stat(written).st_mtime == MANIFEST_MTIME_US / 1_000_000

    def test_create_copy_with_an_existing_file_publishes_the_next_name(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        (download_dir / "frame.txt").write_text("old\n")
        before = _open_descriptor_count()

        _, written = _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), FileConflictResolution.CREATE_COPY
        )

        assert _open_descriptor_count() == before
        assert written == download_dir / "frame (1).txt"
        assert written.read_bytes() == PAYLOAD
        assert (download_dir / "frame.txt").read_text() == "old\n"
        assert sorted(p.name for p in download_dir.iterdir()) == ["frame (1).txt", "frame.txt"]

    def test_skip_with_an_existing_entry_does_not_download(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        (download_dir / "frame.txt").write_text("old\n")
        transfer = _FakeTransferManager()
        before = _open_descriptor_count()

        _, written = _run_download_file(
            download_dir, "frame.txt", transfer, FileConflictResolution.SKIP
        )

        assert _open_descriptor_count() == before
        assert written is None
        assert transfer.calls == []
        assert (download_dir / "frame.txt").read_text() == "old\n"
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    def test_skip_destination_appearing_during_download_is_kept(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        before = _open_descriptor_count()

        def appear(_fileobj):
            dest.write_text("someone else's file\n")

        size, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(during_transfer=appear),
            FileConflictResolution.SKIP,
        )

        assert _open_descriptor_count() == before
        assert (size, written) == (len(PAYLOAD), None)
        assert dest.read_text() == "someone else's file\n"
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    def test_create_copy_gives_up_after_too_many_taken_names(self, tmp_path, monkeypatch):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        monkeypatch.setattr(_secure_fs, "_MAX_COPY_PUBLISH_ATTEMPTS", 2)
        real_link = os.link

        def always_taken(*args, **kwargs):
            raise FileExistsError("taken")

        monkeypatch.setattr(os, "link", always_taken)
        before = _open_descriptor_count()
        with pytest.raises(FileExistsError):
            _run_download_file(
                download_dir,
                "frame.txt",
                _FakeTransferManager(),
                FileConflictResolution.CREATE_COPY,
            )
        monkeypatch.setattr(os, "link", real_link)

        assert _open_descriptor_count() == before
        assert list(download_dir.iterdir()) == []

    def test_incremental_skip_destination_appearing_during_download_is_kept(self, tmp_path):
        dest = tmp_path / "frame.txt"
        file = ManifestPath(path=str(dest), hash="a" * 32, size=len(PAYLOAD), mtime=1)

        def fake_get_object(*, fileobj, **kwargs):
            fileobj.write(PAYLOAD)
            dest.write_text("someone else's file\n")

        with patch.object(
            _manifest_s3_downloads, "_download_file_with_get_object", side_effect=fake_get_object
        ):
            _download_file(
                file,
                HashAlgorithm.XXH128,
                Lock(),
                defaultdict(int),
                "test-bucket",
                "rootPrefix/Data",
                MagicMock(),
                MagicMock(),
                MagicMock(),
                FileConflictResolution.SKIP,
            )

        assert dest.read_text() == "someone else's file\n"
        assert [p.name for p in tmp_path.iterdir()] == ["frame.txt"]


class TestSecureWriteGate:
    """The descriptor-relative path is for callers with a privilege boundary only."""

    @pytest.fixture(autouse=True)
    def _real_gate(self, monkeypatch):
        monkeypatch.setattr(
            download, "_use_secure_download_writes", _REAL_USE_SECURE_DOWNLOAD_WRITES
        )
        monkeypatch.setattr(
            _manifest_s3_downloads,
            "_use_secure_download_writes",
            _REAL_USE_SECURE_DOWNLOAD_WRITES,
        )

    def _own_user(self) -> str:
        # The module is skipped on Windows; this guard tells mypy.
        if sys.platform == "win32":
            pytest.skip("POSIX only.")
        pwd = pytest.importorskip("pwd")
        return pwd.getpwuid(os.getuid()).pw_name

    def test_same_user_has_no_boundary(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda user, group: (1000, {1000}, True),
        )
        assert not download._use_secure_download_writes("job-user", "job-group")

    def test_non_root_without_identity_has_no_boundary(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        assert not download._use_secure_download_writes(None, None)

    def test_root_without_identity_has_a_boundary(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        assert download._use_secure_download_writes(None, None)

    def test_root_with_a_job_user_has_a_boundary(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda user, group: (1000, {1000}, True),
        )
        assert download._use_secure_download_writes("job-user", "job-group")

    def test_other_non_root_job_user_has_a_boundary(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda user, group: (2000, {2000}, True),
        )
        assert download._use_secure_download_writes("job-user", "job-group")

    def test_unresolvable_job_user_fails_closed(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        assert download._use_secure_download_writes("no-such-user-for-ja-tests", None)

    @pytest.mark.parametrize(
        "resolution",
        [
            FileConflictResolution.SKIP,
            FileConflictResolution.CREATE_COPY,
            FileConflictResolution.OVERWRITE,
        ],
    )
    def test_same_user_download_writes_by_path(self, tmp_path, resolution):
        """The CLI and the agent's job-user download step keep the path-based write."""
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        transfer = MagicMock()

        def write_path(bucket, key, fileobj, subscribers):
            assert isinstance(fileobj, str), "a same-user download must pass a path"
            Path(fileobj).write_bytes(PAYLOAD)
            return MagicMock()

        transfer.download.side_effect = write_path

        size, written = _run_download_file(
            download_dir, "frame.txt", transfer, resolution, os_user=self._own_user()
        )

        assert size == len(PAYLOAD)
        assert written == download_dir / "frame.txt"
        assert written.read_bytes() == PAYLOAD
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    @pytest.mark.parametrize(
        "local_dir, rel_path, expected",
        [
            ("rel", "a/f.txt", Path("rel") / "a" / "f.txt"),
            ("rel", "a/../f.txt", Path("rel") / "a" / ".." / "f.txt"),
        ],
    )
    def test_same_user_download_returns_the_joined_path(
        self, tmp_path, monkeypatch, local_dir, rel_path, expected
    ):
        """Without a privilege boundary the returned path is not made absolute or normalized."""
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        monkeypatch.chdir(tmp_path)
        (tmp_path / local_dir / "a").mkdir(parents=True)
        transfer = MagicMock()

        def write_path(bucket, key, fileobj, subscribers):
            Path(fileobj).write_bytes(PAYLOAD)
            return MagicMock()

        transfer.download.side_effect = write_path

        _, written = _run_download_file(
            Path(local_dir), rel_path, transfer, FileConflictResolution.OVERWRITE
        )

        assert written == expected

    def test_same_user_incremental_download_writes_by_path(self, tmp_path, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        dest = tmp_path / "outputs" / "frame.txt"
        dest.parent.mkdir()
        with patch.object(_manifest_s3_downloads, "_open_secure_download_target") as secure_open:
            TestIncrementalDownloadSymlinkSafety()._download(
                dest, FileConflictResolution.CREATE_COPY
            )
        secure_open.assert_not_called()
        assert dest.read_bytes() == PAYLOAD


def _stat_with_other_owner(name: str) -> Callable[..., os.stat_result]:
    """An os.stat that reports ``name`` as owned by another user, as a job's file is."""
    real_stat = os.stat

    def stat_hook(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == name:
            fields = list(result[:10])
            fields[4] = result.st_uid + 1
            return os.stat_result(fields)
        return result

    return stat_hook


def _without_hard_links(monkeypatch, error: int = errno.ENOTSUP) -> List[int]:
    """Make os.link fail the way exFAT (ENOTSUP) or FAT32 on Linux (EPERM) does."""
    calls: List[int] = []

    def no_link(*args, **kwargs):
        calls.append(1)
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(os, "link", no_link)
    return calls


@contextlib.contextmanager
def _placeholder_fstat_inodes() -> Iterator[None]:
    """
    Make fstat report one placeholder inode for every file while lstat reports the real
    one, as exFAT on macOS does. A context manager rather than a monkeypatch, so that
    fstat is restored before pytest removes tmp_path (rmtree compares fstat and lstat).
    """
    real_fstat = os.fstat

    def placeholder_fstat(fd):
        result = real_fstat(fd)
        fields = list(result[:10])
        fields[1] = 1
        return os.stat_result(
            fields,
            {"st_atime": result.st_atime, "st_mtime": result.st_mtime, "st_ctime": result.st_ctime},
        )

    with patch.object(os, "fstat", placeholder_fstat):
        yield


class TestOverwriteKeepsPermissions:
    def test_overwrite_keeps_the_mode_of_the_replaced_file(self, tmp_path):
        """A path-based overwrite writes in place and keeps the mode; so does the rename."""
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        dest.write_text("old\n")
        os.chmod(dest, stat.S_IRUSR | stat.S_IWUSR)

        _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), FileConflictResolution.OVERWRITE
        )

        assert dest.read_bytes() == PAYLOAD
        # Not the 0o644 a new file would get from the usual umask.
        assert stat.S_IMODE(os.lstat(dest).st_mode) == stat.S_IRUSR | stat.S_IWUSR

    def test_overwrite_does_not_copy_set_id_bits(self, tmp_path):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        dest.write_text("old\n")
        os.chmod(dest, stat.S_ISUID | stat.S_ISGID | 0o750)

        _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), FileConflictResolution.OVERWRITE
        )

        assert stat.S_IMODE(os.lstat(dest).st_mode) == 0o750

    @pytest.mark.parametrize(
        "resolution",
        [
            FileConflictResolution.SKIP,
            FileConflictResolution.OVERWRITE,
            FileConflictResolution.CREATE_COPY,
        ],
    )
    def test_a_permissive_umask_does_not_make_a_new_file_writable_by_others(
        self, tmp_path, resolution
    ):
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        old_umask = os.umask(0o000)
        try:
            _run_download_file(download_dir, "frame.txt", _FakeTransferManager(), resolution)
        finally:
            os.umask(old_umask)

        assert stat.S_IMODE(os.stat(download_dir / "frame.txt").st_mode) == 0o644


class TestFileSystemsWithoutHardLinksOrStableInodes:
    """exFAT and FAT32 have no hard links, and exFAT on macOS has no stable inodes."""

    @pytest.mark.parametrize("error", [errno.ENOTSUP, errno.EPERM])
    @pytest.mark.parametrize(
        "resolution", [FileConflictResolution.SKIP, FileConflictResolution.CREATE_COPY]
    )
    def test_publish_without_hard_links(self, tmp_path, monkeypatch, resolution, error):
        link_calls = _without_hard_links(monkeypatch, error)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        _, written = _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), resolution
        )

        assert link_calls
        assert written == download_dir / "frame.txt"
        assert written.read_bytes() == PAYLOAD
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]
        assert os.stat(written).st_mtime == MANIFEST_MTIME_US / 1_000_000

    @pytest.mark.parametrize(
        "resolution", [FileConflictResolution.SKIP, FileConflictResolution.CREATE_COPY]
    )
    def test_publish_without_hard_links_leaks_no_descriptor(
        self, tmp_path, monkeypatch, resolution
    ):
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        before = _open_descriptor_count()

        _run_download_file(download_dir, "frame.txt", _FakeTransferManager(), resolution)

        assert _open_descriptor_count() == before

    def test_create_copy_without_hard_links_publishes_the_next_name(self, tmp_path, monkeypatch):
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        (download_dir / "frame.txt").write_text("old\n")

        _, written = _run_download_file(
            download_dir, "frame.txt", _FakeTransferManager(), FileConflictResolution.CREATE_COPY
        )

        assert written == download_dir / "frame (1).txt"
        assert written.read_bytes() == PAYLOAD
        assert (download_dir / "frame.txt").read_text() == "old\n"
        assert sorted(p.name for p in download_dir.iterdir()) == ["frame (1).txt", "frame.txt"]

    def test_create_copy_without_hard_links_moves_on_when_the_name_appears(
        self, tmp_path, monkeypatch
    ):
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def appear(_fileobj):
            (download_dir / "frame.txt").write_text("appeared\n")

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(during_transfer=appear),
            FileConflictResolution.CREATE_COPY,
        )

        assert written == download_dir / "frame (1).txt"
        assert written.read_bytes() == PAYLOAD
        assert (download_dir / "frame.txt").read_text() == "appeared\n"

    def test_skip_without_hard_links_keeps_a_destination_that_appeared(self, tmp_path, monkeypatch):
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def appear(_fileobj):
            (download_dir / "frame.txt").write_text("appeared\n")

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(during_transfer=appear),
            FileConflictResolution.SKIP,
        )

        assert written is None
        assert (download_dir / "frame.txt").read_text() == "appeared\n"
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    def test_symlink_at_the_final_name_is_not_followed_without_hard_links(
        self, tmp_path, monkeypatch
    ):
        """The exclusive create that reserves the name must not follow a planted link."""
        _without_hard_links(monkeypatch)
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def plant(_fileobj):
            (download_dir / "frame.txt").symlink_to(victim)

        _, written = _run_download_file(
            download_dir,
            "frame.txt",
            _FakeTransferManager(during_transfer=plant),
            FileConflictResolution.CREATE_COPY,
        )

        _assert_victim_untouched(victim)
        assert (download_dir / "frame.txt").is_symlink()
        assert written == download_dir / "frame (1).txt"
        assert written.read_bytes() == PAYLOAD

    def test_failed_rename_keeps_an_entry_that_replaced_the_reservation(
        self, tmp_path, monkeypatch
    ):
        """After a failed rename, only this download's own reservation is removed."""
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        real_rename = os.rename

        def swap_then_fail(src, dst, *args, **kwargs):
            if dst == "frame.txt":
                # The job replaces the empty reservation with an empty file of its own.
                (download_dir / "frame.txt").unlink()
                (download_dir / "frame.txt").write_bytes(b"")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_rename(src, dst, *args, **kwargs)

        monkeypatch.setattr(os, "rename", swap_then_fail)

        with pytest.raises(OSError):
            _run_download_file(
                download_dir, "frame.txt", _FakeTransferManager(), FileConflictResolution.SKIP
            )

        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    def test_failed_rename_removes_the_reservation(self, tmp_path, monkeypatch):
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def failing_rename(*args, **kwargs):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

        monkeypatch.setattr(os, "rename", failing_rename)

        with pytest.raises(OSError):
            _run_download_file(
                download_dir, "frame.txt", _FakeTransferManager(), FileConflictResolution.SKIP
            )

        assert list(download_dir.iterdir()) == []

    @pytest.mark.parametrize(
        "resolution",
        [
            FileConflictResolution.SKIP,
            FileConflictResolution.CREATE_COPY,
            FileConflictResolution.OVERWRITE,
        ],
    )
    def test_exfat_like_file_system_downloads(self, tmp_path, monkeypatch, resolution):
        """No hard links and placeholder inodes together, as on exFAT under macOS."""
        _without_hard_links(monkeypatch)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        with _placeholder_fstat_inodes():
            _, written = _run_download_file(
                download_dir, "frame.txt", _FakeTransferManager(), resolution
            )

        assert written == download_dir / "frame.txt"
        assert written.read_bytes() == PAYLOAD
        assert [p.name for p in download_dir.iterdir()] == ["frame.txt"]

    def test_placeholder_inodes_still_refuse_a_swapped_temp_entry(self, tmp_path):
        """Without stable inodes, a link swapped in for the temp entry is still refused."""
        victim = _make_victim(tmp_path)
        download_dir = tmp_path / "assets"
        download_dir.mkdir()
        dest = download_dir / "frame.txt"
        dest.write_text("old\n")

        def swap_temp_entry(_fileobj):
            (temp,) = [
                p for p in download_dir.iterdir() if p.name.startswith(".deadline-download-")
            ]
            temp.unlink()
            temp.symlink_to(victim)

        with _placeholder_fstat_inodes(), pytest.raises(PathOutsideDirectoryError):
            _run_download_file(
                download_dir,
                "frame.txt",
                _FakeTransferManager(during_transfer=swap_temp_entry),
                FileConflictResolution.OVERWRITE,
            )

        _assert_victim_untouched(victim)
        assert not dest.is_symlink()
        assert dest.read_text() == "old\n"

    def test_placeholder_inodes_refuse_a_hard_link_swapped_in(self, tmp_path):
        # The victim has the download's size, so only the link count can refuse it.
        outside = tmp_path / "outside"
        outside.mkdir()
        victim = outside / "same-size"
        victim.write_bytes(b"x" * len(PAYLOAD))
        download_dir = tmp_path / "assets"
        download_dir.mkdir()

        def swap_temp_entry(_fileobj):
            (temp,) = [
                p for p in download_dir.iterdir() if p.name.startswith(".deadline-download-")
            ]
            temp.unlink()
            os.link(victim, temp)

        with _placeholder_fstat_inodes(), pytest.raises(PathOutsideDirectoryError):
            _run_download_file(
                download_dir,
                "frame.txt",
                _FakeTransferManager(during_transfer=swap_temp_entry),
                FileConflictResolution.OVERWRITE,
            )

        assert victim.read_bytes() == b"x" * len(PAYLOAD)
        assert not (download_dir / "frame.txt").exists()

    def test_incremental_download_on_an_exfat_like_file_system(self, tmp_path, monkeypatch):
        _without_hard_links(monkeypatch)
        dest = tmp_path / "outputs" / "frame.txt"
        dest.parent.mkdir()

        with _placeholder_fstat_inodes():
            TestIncrementalDownloadSymlinkSafety()._download(
                dest, FileConflictResolution.CREATE_COPY
            )

        assert dest.read_bytes() == PAYLOAD
        assert [p.name for p in dest.parent.iterdir()] == ["frame.txt"]


class TestPublicSignaturesStayAsInMainline:
    """The public functions keep their signatures and run without a job identity."""

    def test_download_file_passes_no_job_identity(self, tmp_path):
        file = ManifestPath(path="f.txt", hash="a" * 32, size=1, mtime=1)
        with patch.object(download, "_download_file", return_value=(1, None)) as private:
            assert download.download_file(
                file, HashAlgorithm.XXH128, str(tmp_path), Lock(), defaultdict(int), "b", None
            ) == (1, None)

        assert "os_user" not in private.call_args.kwargs
        assert "os_group" not in private.call_args.kwargs
        assert private.call_args.args[0] is file

    def test_handle_existing_vfs_passes_no_job_group(self, tmp_path):
        manifest = MagicMock()
        with patch.object(download, "_handle_existing_vfs", return_value=manifest) as private:
            assert download.handle_existing_vfs(manifest, tmp_path, "/m", "job-user") is manifest

        private.assert_called_once_with(manifest, tmp_path, "/m", "job-user")

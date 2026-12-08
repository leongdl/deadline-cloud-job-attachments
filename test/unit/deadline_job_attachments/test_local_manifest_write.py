# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Tests for writing the local input manifest into the session directory.

The worker agent runs ``AssetSync._check_and_write_local_manifests`` as root on
service-managed fleets and as its own user on customer-managed fleets, with the
job-writable session directory as the write directory, before the job's download step.
The write must not follow a symbolic link the job planted at the manifest file or at
the manifests directory.
"""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

if sys.platform == "win32":
    pytest.skip("The descriptor-relative write is POSIX-only.", allow_module_level=True)

from deadline.job_attachments.asset_manifests.decode import decode_manifest
from deadline.job_attachments.exceptions import PathOutsideDirectoryError
from deadline.job_attachments.upload import S3AssetUploader

VICTIM_TEXT = "root only\n"
MANIFEST_NAME = "0123456789abcdef_job"


@pytest.fixture
def manifest(test_manifest_one: dict):
    return decode_manifest(json.dumps(test_manifest_one))


@pytest.fixture
def root_agent(monkeypatch):
    """Model the root worker agent, which passes no job identity to this write."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)


def _session(tmp_path: Path) -> Path:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    # Like the worker's session directory: writable by the job user's group.
    os.chmod(session_dir, stat.S_IRWXU | stat.S_IRWXG)
    return session_dir


def _victim(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text(VICTIM_TEXT)
    os.chmod(victim, stat.S_IRUSR | stat.S_IWUSR)
    return victim


def _write(session_dir: Path, manifest) -> Path:
    return S3AssetUploader._write_local_input_manifest(
        manifest_write_dir=str(session_dir),
        manifest_name=MANIFEST_NAME,
        manifest=manifest,
    )


class TestRootWriteDoesNotFollowLinks:
    def test_symlink_at_the_manifest_name_is_replaced_not_followed(
        self, tmp_path, manifest, root_agent
    ):
        session_dir = _session(tmp_path)
        victim = _victim(tmp_path)
        (session_dir / "manifests").mkdir()
        (session_dir / "manifests" / MANIFEST_NAME).symlink_to(victim)

        written = _write(session_dir, manifest)

        assert victim.read_text() == VICTIM_TEXT
        assert stat.S_IMODE(os.lstat(victim).st_mode) == stat.S_IRUSR | stat.S_IWUSR
        assert written == session_dir / "manifests" / MANIFEST_NAME
        assert not written.is_symlink()
        assert decode_manifest(written.read_text()) == manifest

    def test_hard_link_at_the_manifest_name_is_replaced_not_written(
        self, tmp_path, manifest, root_agent
    ):
        session_dir = _session(tmp_path)
        victim = _victim(tmp_path)
        (session_dir / "manifests").mkdir()
        os.link(victim, session_dir / "manifests" / MANIFEST_NAME)

        written = _write(session_dir, manifest)

        assert victim.read_text() == VICTIM_TEXT
        assert os.stat(victim).st_nlink == 1
        assert decode_manifest(written.read_text()) == manifest

    def test_symlinked_manifests_directory_is_refused(self, tmp_path, manifest, root_agent):
        session_dir = _session(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        (session_dir / "manifests").symlink_to(outside, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            _write(session_dir, manifest)

        assert list(outside.iterdir()) == []

    def test_symlink_below_a_root_directory_dir_is_refused(self, tmp_path, manifest, root_agent):
        """With root_dir_name the folder is "<root>_manifests"; the same rule applies."""
        session_dir = _session(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        (session_dir / "assets_manifests").symlink_to(outside, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            S3AssetUploader._write_local_input_manifest(
                manifest_write_dir=str(session_dir),
                manifest_name=MANIFEST_NAME,
                manifest=manifest,
                root_dir_name="assets",
            )

        assert list(outside.iterdir()) == []

    def test_creates_the_directory_and_writes_the_manifest(self, tmp_path, manifest, root_agent):
        session_dir = _session(tmp_path)

        written = _write(session_dir, manifest)

        assert written == session_dir / "manifests" / MANIFEST_NAME
        assert decode_manifest(written.read_text()) == manifest
        assert sorted(p.name for p in written.parent.iterdir()) == [MANIFEST_NAME]

    def test_an_existing_manifest_is_replaced(self, tmp_path, manifest, root_agent):
        """A later step in the same session writes the manifest under the same name."""
        session_dir = _session(tmp_path)
        (session_dir / "manifests").mkdir()
        (session_dir / "manifests" / MANIFEST_NAME).write_text("stale")

        written = _write(session_dir, manifest)

        assert decode_manifest(written.read_text()) == manifest
        assert sorted(p.name for p in written.parent.iterdir()) == [MANIFEST_NAME]

    def test_a_replaced_manifest_keeps_its_permission_bits(self, tmp_path, manifest, root_agent):
        session_dir = _session(tmp_path)
        (session_dir / "manifests").mkdir()
        existing = session_dir / "manifests" / MANIFEST_NAME
        existing.write_text("stale")
        os.chmod(existing, stat.S_IRUSR | stat.S_IWUSR)

        written = _write(session_dir, manifest)

        assert decode_manifest(written.read_text()) == manifest
        assert stat.S_IMODE(os.stat(written).st_mode) == stat.S_IRUSR | stat.S_IWUSR

    def test_a_link_at_the_name_passes_on_no_mode(self, tmp_path, manifest, root_agent):
        """Neither the link's own mode nor its target's mode is copied."""
        session_dir = _session(tmp_path)
        victim = _victim(tmp_path)
        (session_dir / "manifests").mkdir()
        (session_dir / "manifests" / MANIFEST_NAME).symlink_to(victim)
        old_umask = os.umask(0o022)
        try:
            written = _write(session_dir, manifest)
        finally:
            os.umask(old_umask)

        assert stat.S_IMODE(os.lstat(written).st_mode) == (
            stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH
        )

    @pytest.mark.parametrize("umask", [0o022, 0o002, 0o000])
    def test_a_new_manifest_is_readable_by_all_and_writable_by_the_owner_only(
        self, tmp_path, manifest, root_agent, umask
    ):
        """The job user reads the file later; nobody else may change it."""
        session_dir = _session(tmp_path)
        old_umask = os.umask(umask)
        try:
            written = _write(session_dir, manifest)
        finally:
            os.umask(old_umask)

        assert stat.S_IMODE(os.stat(written).st_mode) == (
            stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH
        )

    def test_a_failed_write_leaves_no_temporary_entry(
        self, tmp_path, manifest, root_agent, monkeypatch
    ):
        session_dir = _session(tmp_path)
        (session_dir / "manifests").mkdir()

        def failing_rename(*args, **kwargs):
            raise OSError("rename failed")

        monkeypatch.setattr(os, "rename", failing_rename)

        with pytest.raises(OSError, match="rename failed"):
            _write(session_dir, manifest)

        assert list((session_dir / "manifests").iterdir()) == []


class TestNonRootAgentWrite:
    """
    On a customer-managed fleet the agent runs as its own user and jobs run as another
    user. No job identity reaches this write, so the entries below the write directory
    must never be followed as links, whoever the caller is.
    """

    @pytest.fixture(autouse=True)
    def _non_root(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 1000)

    def test_symlinked_manifests_directory_is_refused(self, tmp_path, manifest):
        session_dir = _session(tmp_path)
        agent_dir = tmp_path / "agent-owned"
        agent_dir.mkdir()
        (session_dir / "manifests").symlink_to(agent_dir, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            _write(session_dir, manifest)

        assert list(agent_dir.iterdir()) == []

    def test_symlink_at_the_manifest_name_is_replaced_not_followed(self, tmp_path, manifest):
        session_dir = _session(tmp_path)
        victim = _victim(tmp_path)
        (session_dir / "manifests").mkdir()
        (session_dir / "manifests" / MANIFEST_NAME).symlink_to(victim)

        written = _write(session_dir, manifest)

        assert victim.read_text() == VICTIM_TEXT
        assert not written.is_symlink()
        assert decode_manifest(written.read_text()) == manifest

    def test_a_link_above_the_write_directory_is_still_followed(self, tmp_path, manifest):
        """The caller's own layout above the write directory keeps working."""
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "linked").symlink_to(real, target_is_directory=True)
        session_dir = tmp_path / "linked" / "session"

        _write(session_dir, manifest)

        assert decode_manifest((real / "session" / "manifests" / MANIFEST_NAME).read_text()) == (
            manifest
        )

    def test_a_dot_dot_after_a_link_resolves_as_the_kernel_does(self, tmp_path, manifest):
        """
        ``<link>/../session`` names the session next to the link's target, as the
        returned path and the mapping file next to the manifest resolve it.
        """
        (tmp_path / "x" / "y").mkdir(parents=True)
        (tmp_path / "x" / "session").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "x" / "y", target_is_directory=True)

        written = _write(tmp_path / "link" / ".." / "session", manifest)

        assert written.is_file()
        assert os.path.realpath(written) == str(
            tmp_path / "x" / "session" / "manifests" / MANIFEST_NAME
        )

    def test_a_dot_dot_in_the_write_directory_still_works(self, tmp_path, manifest):
        (tmp_path / "a").mkdir()

        written = _write(tmp_path / "a" / ".." / "session", manifest)

        written_text = (tmp_path / "session" / "manifests" / MANIFEST_NAME).read_text()
        assert decode_manifest(written_text) == manifest
        assert written == tmp_path / "a" / ".." / "session" / "manifests" / MANIFEST_NAME


def test_check_and_write_local_manifests_does_not_follow_a_planted_link(
    tmp_path, manifest, root_agent
):
    """The worker agent's call, end to end, with a link planted at the manifest name."""
    from deadline.job_attachments.asset_sync import AssetSync

    session_dir = _session(tmp_path)
    victim = _victim(tmp_path)
    asset_sync = AssetSync(farm_id="farm-1")
    asset_sync._local_root_to_src_map = {str(session_dir / "assets"): "/src/assets"}
    _, manifest_name = S3AssetUploader._get_hashed_file_name_from_root_str(
        manifest=manifest, source_root="/src/assets", manifest_name_suffix="job"
    )
    (session_dir / "manifests").mkdir()
    (session_dir / "manifests" / manifest_name).symlink_to(victim)

    paths = asset_sync._check_and_write_local_manifests(
        merged_manifests_by_root={str(session_dir / "assets"): manifest},
        manifest_write_dir=str(session_dir),
        manifest_name_suffix="job",
    )

    assert victim.read_text() == VICTIM_TEXT
    written = Path(paths[str(session_dir / "assets")])
    assert not written.is_symlink()
    assert decode_manifest(written.read_text()) == manifest

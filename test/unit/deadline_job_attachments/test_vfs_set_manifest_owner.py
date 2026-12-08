# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Security tests for VFSProcessManager.set_manifest_owner and create_mount_point.

These are the same class of defect as the job-attachments permission pass
(P580777783): privileged file operations must not follow symbolic links that the
job user can plant in the job-writable session directory.
"""

import os
import signal
import stat
import sys

import pytest

from deadline.job_attachments import _secure_fs
from deadline.job_attachments.exceptions import PathOutsideDirectoryError
from deadline.job_attachments.vfs import VFSProcessManager

if sys.platform == "win32":
    pytest.skip("POSIX-only ownership path.", allow_module_level=True)

grp = pytest.importorskip("grp")
pwd = pytest.importorskip("pwd")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only ownership path.")
class TestVfsSymlinkSafety:
    def _identity(self):
        return pwd.getpwuid(os.getuid()).pw_name, grp.getgrgid(os.getgid()).gr_name

    def _simulate_root_agent(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        # A root test process would otherwise look like the job user (uid 0) and skip
        # enforcement. Force the boundary so the tests exercise it as non-root callers do.
        monkeypatch.setattr(
            _secure_fs,
            "_should_enforce_untrusted_paths",
            lambda uid, identity_complete=True: True,
        )

    def test_set_manifest_owner_does_not_follow_symlinked_manifest(self, tmp_path, monkeypatch):
        self._simulate_root_agent(monkeypatch)
        os_user, os_group = self._identity()

        victim = tmp_path / "victim"
        victim.write_text("root only\n")
        os.chmod(victim, 0o600)
        before_mode = stat.S_IMODE(os.lstat(victim).st_mode)

        manifest_link = tmp_path / "manifest.json"
        manifest_link.symlink_to(victim)  # attacker swaps the manifest for a symlink

        manager = object.__new__(VFSProcessManager)
        manager._manifest_path = str(manifest_link)
        manager._os_user = os_user
        manager._os_group = os_group

        # Refusing (raising) is acceptable; the property is that the victim is untouched.
        try:
            manager.set_manifest_owner()
        except (OSError, PathOutsideDirectoryError):
            # A refusal is a correct outcome; the assertion below checks the victim.
            pass

        assert stat.S_IMODE(os.lstat(victim).st_mode) == before_mode == 0o600, (
            "set_manifest_owner followed a symlinked manifest path and changed the "
            "link target's mode"
        )

    def test_set_manifest_owner_rejects_symlinked_parent_directory(self, tmp_path, monkeypatch):
        self._simulate_root_agent(monkeypatch)
        os_user, os_group = self._identity()

        session_dir = tmp_path / "session"
        session_dir.mkdir(mode=0o770)
        victim_dir = tmp_path / "victim"
        victim_dir.mkdir()
        manifest_dir = session_dir / ".vfs_manifests"
        manifest_dir.symlink_to(victim_dir, target_is_directory=True)
        (victim_dir / "manifest.json").write_text("{}")
        os.chmod(victim_dir / "manifest.json", 0o600)

        manager = object.__new__(VFSProcessManager)
        manager._manifest_path = str(manifest_dir / "manifest.json")
        manager._os_user = os_user
        manager._os_group = os_group

        try:
            manager.set_manifest_owner()
        except (OSError, PathOutsideDirectoryError):
            # A refusal is a correct outcome; the assertion below checks the victim.
            pass

        assert stat.S_IMODE(os.lstat(victim_dir / "manifest.json").st_mode) == 0o600

    def test_create_mount_point_does_not_follow_symlink(self, tmp_path, monkeypatch):
        self._simulate_root_agent(monkeypatch)
        os_user, os_group = self._identity()

        session_dir = tmp_path / "session"
        session_dir.mkdir(mode=0o770)
        victim = tmp_path / "victim"
        victim.mkdir()
        os.chmod(victim, 0o700)
        mount_point = session_dir / "assetroot"
        mount_point.symlink_to(victim, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            VFSProcessManager.create_mount_point(mount_point, os_user, os_group)

        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o700

    def test_create_mount_point_without_identity_does_not_follow_symlink_as_root(
        self, tmp_path, monkeypatch
    ):
        """
        Called as root with no job identity, the old one-argument form must not treat
        root itself as the job user, which would turn the link check off.
        """
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        os.chmod(session_dir, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
        victim = tmp_path / "victim"
        victim.mkdir()
        os.chmod(victim, 0o700)
        (session_dir / "assetroot").symlink_to(victim, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            VFSProcessManager.create_mount_point(session_dir / "assetroot" / "inner")

        assert list(victim.iterdir()) == []
        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o700

    def test_create_mount_point_still_creates_real_directory(self, tmp_path):
        mount_point = tmp_path / "assetroot"
        VFSProcessManager.create_mount_point(mount_point)
        assert mount_point.is_dir()
        mode = stat.S_IMODE(os.lstat(mount_point).st_mode)
        assert mode & stat.S_IROTH
        assert mode & stat.S_IWOTH
        assert mode & stat.S_IXOTH

    def test_set_manifest_owner_rejects_fifo(self, tmp_path, monkeypatch):
        """A FIFO swapped in for the manifest must not block the root ownership pass."""
        self._simulate_root_agent(monkeypatch)
        os_user, os_group = self._identity()
        manifest_path = tmp_path / "manifest.json"
        os.mkfifo(manifest_path)

        manager = object.__new__(VFSProcessManager)
        manager._manifest_path = str(manifest_path)
        manager._os_user = os_user
        manager._os_group = os_group

        def _timeout(signum, frame):
            # RuntimeError, not TimeoutError: TimeoutError is an OSError, and an
            # except OSError in the code under test could swallow a blocking regression.
            raise RuntimeError("set_manifest_owner blocked on a FIFO")

        old_handler = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, 3)
        try:
            with pytest.raises((OSError, PathOutsideDirectoryError)):
                manager.set_manifest_owner()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_set_manifest_owner_rejects_hardlinked_manifest(self, tmp_path, monkeypatch):
        """A hard link inside the session can alias a root-owned inode outside it."""
        self._simulate_root_agent(monkeypatch)
        os_user, os_group = self._identity()
        victim = tmp_path / "victim"
        victim.write_text("root only\n")
        os.chmod(victim, 0o600)
        manifest_path = tmp_path / "manifest.json"
        os.link(victim, manifest_path)

        manager = object.__new__(VFSProcessManager)
        manager._manifest_path = str(manifest_path)
        manager._os_user = os_user
        manager._os_group = os_group

        with pytest.raises(PathOutsideDirectoryError):
            manager.set_manifest_owner()

        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o600

    def test_set_manifest_owner_open_time_swap_is_refused(self, tmp_path, monkeypatch):
        """The manifest is swapped for a symlink at the moment it is opened."""
        self._simulate_root_agent(monkeypatch)
        os_user, os_group = self._identity()
        victim = tmp_path / "victim"
        victim.write_text("root only\n")
        os.chmod(victim, 0o600)
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text("{}")
        os.chmod(manifest_path, 0o600)

        manager = object.__new__(VFSProcessManager)
        manager._manifest_path = str(manifest_path)
        manager._os_user = os_user
        manager._os_group = os_group

        state = {"swapped": False}
        real_open = os.open

        def open_hook(path, flags, *args, **kwargs):
            if (
                not state["swapped"]
                and path == manifest_path.name
                and kwargs.get("dir_fd") is not None
            ):
                state["swapped"] = True
                os.unlink(manifest_path)
                os.symlink(victim, manifest_path)
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", open_hook)

        with pytest.raises((OSError, PathOutsideDirectoryError)):
            manager.set_manifest_owner()

        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o600

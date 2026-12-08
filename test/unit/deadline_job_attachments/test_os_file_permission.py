# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Tests for the POSIX permission pass (os_file_permission._set_fs_group_for_posix and the
descriptor-relative helpers in _secure_fs).

The worker agent runs this pass as root over an asset tree that the job user can write.
The pass must change only files and directories inside the asset root, even when the
tree changes while it runs. These tests change the tree at the points where a path-based
pass would be redirected, and check that nothing outside the root changes.
"""

import errno
import os
import shutil
import signal
import stat
import sys
import tempfile
from pathlib import Path

import pytest

from deadline.job_attachments import _secure_fs
from deadline.job_attachments._secure_fs import (
    _change_permission_for_posix_no_follow,
    _is_untrusted_writable,
    _open_directory_no_untrusted_symlinks,
)
from deadline.job_attachments.os_file_permission import (
    PosixFileSystemPermissionSettings,
    _set_fs_group_for_posix,
)
from deadline.job_attachments.exceptions import PathOutsideDirectoryError

if sys.platform == "win32":
    pytest.skip("POSIX-only permission pass.", allow_module_level=True)

grp = pytest.importorskip("grp")
pwd = pytest.importorskip("pwd")

# Directory modes the tests set up on purpose: they model the directories a job user can
# or cannot write. Spelled out from stat flags so each test says which case it builds.
_TRUSTED_DIR_MODE = stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
_GROUP_WRITABLE_DIR_MODE = stat.S_IRWXU | stat.S_IRWXG
_WORLD_WRITABLE_DIR_MODE = stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO
_STICKY_WORLD_WRITABLE_DIR_MODE = _WORLD_WRITABLE_DIR_MODE | stat.S_ISVTX


@pytest.fixture
def trusted_temp_dir():
    """
    A temporary directory outside world-writable /tmp.

    Strict symlink-target validation rejects any target component in a job-writable
    directory. /tmp is world-writable, so target-validation tests need a tree whose
    ancestors are not, such as the user's home directory.
    """
    base = Path(
        tempfile.mkdtemp(
            prefix="ja-symlink-test-",
            dir=os.path.realpath(os.path.expanduser("~")),
        )
    )
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only permission pass.")
class TestSetFsGroupForPosixSymlinkSafety:
    def _settings(self) -> PosixFileSystemPermissionSettings:
        # Use the caller's own user/group so chown/chmod need no privilege. Tests that
        # exercise the root-versus-job-user boundary simulate it by patching geteuid.
        pw_entry = pwd.getpwuid(os.getuid())
        gr_entry = grp.getgrgid(os.getgid())
        return PosixFileSystemPermissionSettings(
            os_user=pw_entry.pw_name,
            os_group=gr_entry.gr_name,
            dir_mode=0o20,
            file_mode=0o20,
        )

    def _simulate_root_agent(self, monkeypatch):
        """Model a root worker agent with a distinct, unprivileged job user."""
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        # A root test process would otherwise look like the job user (uid 0) and skip
        # enforcement. Force the boundary so the tests exercise it as non-root callers do.
        monkeypatch.setattr(
            _secure_fs,
            "_should_enforce_untrusted_paths",
            lambda uid, identity_complete=True: True,
        )

    def _simulate_job_identity(self, monkeypatch):
        """Resolve the job identity to a uid that owns none of the test directories."""
        job_uid = os.getuid() + 1
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda os_user, os_group: (job_uid, set(), True),
        )

    def _install_chmod_race(self, monkeypatch, swap_dir, victim):
        """
        Swap ``swap_dir`` for a symlink to ``victim`` the first time the pass applies a
        permission. On the vulnerable implementation this models the job user winning
        the race between stage 1 (per-file, validated) and stage 2 (per-directory,
        unchecked). Hooking both chmod and fchmod keeps the trigger independent of the
        implementation.
        """
        state = {"swapped": False}
        real_chmod = os.chmod
        real_fchmod = os.fchmod

        def _swap_once():
            if state["swapped"]:
                return
            state["swapped"] = True
            shutil.rmtree(swap_dir)
            os.symlink(victim, swap_dir, target_is_directory=True)

        def chmod_hook(path, mode, *a, **k):
            result = real_chmod(path, mode, *a, **k)
            _swap_once()
            return result

        def fchmod_hook(fd, mode, *a, **k):
            result = real_fchmod(fd, mode, *a, **k)
            _swap_once()
            return result

        monkeypatch.setattr(os, "chmod", chmod_hook)
        monkeypatch.setattr(os, "fchmod", fchmod_hook)

    def _install_open_time_race(self, monkeypatch, target_dir, victim):
        """
        Swap a directory at the moment it is opened. This defeats an lstat-then-open
        implementation: the pre-check sees a real directory, and only an atomic
        O_NOFOLLOW open can refuse the swap.
        """
        state = {"swapped": False}
        real_open = os.open

        def open_hook(path, flags, *args, **kwargs):
            if (
                not state["swapped"]
                and path == target_dir.name
                and kwargs.get("dir_fd") is not None
            ):
                state["swapped"] = True
                shutil.rmtree(target_dir)
                os.symlink(victim, target_dir, target_is_directory=True)
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", open_hook)

    def _make_victim(self, tmp_path, name="victim"):
        victim = tmp_path / name
        victim.mkdir()
        victim_child = victim / "root-only.txt"
        victim_child.write_text("# root only\n")
        os.chmod(victim_child, 0o600)
        os.chmod(victim, 0o700)
        return victim, victim_child

    def test_race_swap_of_leaf_parent_dir_does_not_escape_root(self, tmp_path, monkeypatch):
        self._simulate_root_agent(monkeypatch)
        local_root = tmp_path / "assets"
        (local_root / "sub").mkdir(parents=True)
        declared_file = local_root / "sub" / "keep.txt"
        declared_file.write_text("frame\n")

        victim, victim_child = self._make_victim(tmp_path)
        self._install_chmod_race(monkeypatch, swap_dir=local_root / "sub", victim=victim)
        before_victim = stat.S_IMODE(os.lstat(victim).st_mode)
        before_child = stat.S_IMODE(os.lstat(victim_child).st_mode)

        try:
            _set_fs_group_for_posix(
                file_paths=[str(declared_file)],
                local_root=str(local_root),
                fs_permission_settings=self._settings(),
            )
        except PathOutsideDirectoryError:
            # A refusal is a correct outcome; the assertions below check the victim.
            pass

        assert stat.S_IMODE(os.lstat(victim).st_mode) == before_victim == 0o700
        assert stat.S_IMODE(os.lstat(victim_child).st_mode) == before_child == 0o600

    def test_race_swap_of_intermediate_dir_does_not_escape_root(self, tmp_path, monkeypatch):
        """
        An intermediate symlink must be refused, not just the final component: a
        final-component-only O_NOFOLLOW fix would still follow 'mid'.
        """
        self._simulate_root_agent(monkeypatch)
        local_root = tmp_path / "assets"
        (local_root / "mid" / "deep").mkdir(parents=True)
        declared_file = local_root / "mid" / "deep" / "keep.txt"
        declared_file.write_text("frame\n")

        victim = tmp_path / "victim"
        (victim / "deep").mkdir(parents=True)
        os.chmod(victim / "deep", 0o700)
        os.chmod(victim, 0o700)
        self._install_chmod_race(monkeypatch, swap_dir=local_root / "mid", victim=victim)
        before_victim = stat.S_IMODE(os.lstat(victim).st_mode)
        before_deep = stat.S_IMODE(os.lstat(victim / "deep").st_mode)

        try:
            _set_fs_group_for_posix(
                file_paths=[str(declared_file)],
                local_root=str(local_root),
                fs_permission_settings=self._settings(),
            )
        except PathOutsideDirectoryError:
            # A refusal is a correct outcome; the assertions below check the victim.
            pass

        assert stat.S_IMODE(os.lstat(victim).st_mode) == before_victim == 0o700
        assert stat.S_IMODE(os.lstat(victim / "deep").st_mode) == before_deep == 0o700

    def test_open_time_swap_is_refused(self, tmp_path, monkeypatch):
        """The directory is swapped inside os.open, after any user-space pre-check."""
        self._simulate_root_agent(monkeypatch)
        local_root = tmp_path / "assets"
        (local_root / "sub").mkdir(parents=True)
        declared_file = local_root / "sub" / "keep.txt"
        declared_file.write_text("frame\n")
        victim, victim_child = self._make_victim(tmp_path)

        self._install_open_time_race(monkeypatch, target_dir=local_root / "sub", victim=victim)
        with pytest.raises(PathOutsideDirectoryError):
            _set_fs_group_for_posix(
                file_paths=[str(declared_file)],
                local_root=str(local_root),
                fs_permission_settings=self._settings(),
            )

        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(victim_child).st_mode) == 0o600

    def test_symlinked_asset_root_is_refused(self, tmp_path, monkeypatch):
        """
        The root itself is attacker-replaceable (the session directory is job-group
        writable), so a symlink at local_root must be refused, not followed.
        """
        self._simulate_root_agent(monkeypatch)
        session_dir = tmp_path / "session"
        session_dir.mkdir(mode=0o770)
        victim, victim_child = self._make_victim(tmp_path)
        local_root = session_dir / "assets"
        local_root.symlink_to(victim, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            _set_fs_group_for_posix(
                file_paths=[str(local_root / "keep.txt")],
                local_root=str(local_root),
                fs_permission_settings=self._settings(),
            )

        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(victim_child).st_mode) == 0o600

    def test_vfs_manifest_directory_symlink_is_refused(self, tmp_path, monkeypatch):
        """Reproduces the VFS call shape: local_root == the file path being permissioned."""
        self._simulate_root_agent(monkeypatch)
        session_dir = tmp_path / "session"
        session_dir.mkdir(mode=0o770)
        victim = tmp_path / "victim"
        victim.mkdir()
        os.chmod(victim, _TRUSTED_DIR_MODE)
        manifest_dir = session_dir / ".vfs_manifests"
        manifest_dir.symlink_to(victim, target_is_directory=True)

        settings = PosixFileSystemPermissionSettings(
            os_user=self._settings().os_user,
            os_group=self._settings().os_group,
            dir_mode=0o31,
            file_mode=0o64,
        )
        with pytest.raises(PathOutsideDirectoryError):
            _set_fs_group_for_posix(
                file_paths=[str(manifest_dir)],
                local_root=str(manifest_dir),
                fs_permission_settings=settings,
            )

        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o755

    def test_final_file_symlink_is_refused(self, tmp_path, monkeypatch):
        """The final file component must be opened with O_NOFOLLOW too."""
        self._simulate_root_agent(monkeypatch)
        local_root = tmp_path / "assets"
        local_root.mkdir()
        victim = tmp_path / "victim"
        victim.write_text("root only\n")
        os.chmod(victim, 0o600)
        link = local_root / "file.txt"
        link.symlink_to(victim)

        root_fd = os.open(local_root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(PathOutsideDirectoryError):
                _change_permission_for_posix_no_follow(
                    root_fd, ("file.txt",), os.getgid(), 0o20, is_dir=False
                )
        finally:
            os.close(root_fd)
        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o600

    def test_hard_linked_file_is_refused(self, tmp_path, monkeypatch):
        """A hard link inside the tree aliases an inode outside it."""
        self._simulate_root_agent(monkeypatch)
        local_root = tmp_path / "assets"
        local_root.mkdir()
        victim = tmp_path / "victim"
        victim.write_text("root only\n")
        os.chmod(victim, 0o600)
        os.link(victim, local_root / "file.txt")

        with pytest.raises(PathOutsideDirectoryError):
            _set_fs_group_for_posix(
                file_paths=[str(local_root / "file.txt")],
                local_root=str(local_root),
                fs_permission_settings=self._settings(),
            )
        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o600

    def test_hard_linked_file_is_changed_without_a_privilege_boundary(self, tmp_path):
        """As the job user itself, a hard link aliases nothing it could not change."""
        local_root = tmp_path / "assets"
        local_root.mkdir()
        other = tmp_path / "other"
        other.write_text("frame\n")
        os.chmod(other, 0o600)
        os.link(other, local_root / "file.txt")

        _set_fs_group_for_posix(
            file_paths=[str(local_root / "file.txt")],
            local_root=str(local_root),
            fs_permission_settings=self._settings(),
        )

        assert stat.S_IMODE(os.lstat(local_root / "file.txt").st_mode) & 0o20

    def test_unknown_group_raises_lookup_error_as_before(self, tmp_path):
        """shutil.chown raised LookupError for an unknown group; callers may catch it."""
        local_root = tmp_path / "assets"
        local_root.mkdir()
        (local_root / "file.txt").write_text("frame\n")
        settings = PosixFileSystemPermissionSettings(
            os_user=self._settings().os_user,
            os_group="no-such-group-for-ja-tests",
            dir_mode=0o20,
            file_mode=0o20,
        )

        with pytest.raises(LookupError, match="no such group"):
            _set_fs_group_for_posix(
                file_paths=[str(local_root / "file.txt")],
                local_root=str(local_root),
                fs_permission_settings=settings,
            )

    def test_fifo_does_not_block_and_is_refused(self, tmp_path):
        """A FIFO swapped in for a downloaded file must not hang the root pass."""
        local_root = tmp_path / "assets"
        local_root.mkdir()
        os.mkfifo(local_root / "pipe")

        def _timeout(signum, frame):
            # RuntimeError, not TimeoutError: TimeoutError is an OSError, and an
            # except OSError in the code under test could swallow a blocking regression.
            raise RuntimeError("permission pass blocked on a FIFO")

        old_handler = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, 3)
        try:
            with pytest.raises(PathOutsideDirectoryError):
                _set_fs_group_for_posix(
                    file_paths=[str(local_root / "pipe")],
                    local_root=str(local_root),
                    fs_permission_settings=self._settings(),
                )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_normal_tree_still_gets_group_ownership_and_write(self, tmp_path):
        """A symlink-free asset tree must still have group-write added to files and dirs."""
        local_root = tmp_path / "assets"
        (local_root / "a" / "b").mkdir(parents=True)
        declared_file = local_root / "a" / "b" / "render.txt"
        declared_file.write_text("frame\n")
        os.chmod(declared_file, 0o600)
        for d in (local_root / "a" / "b", local_root / "a", local_root):
            os.chmod(d, 0o700)

        _set_fs_group_for_posix(
            file_paths=[str(declared_file)],
            local_root=str(local_root),
            fs_permission_settings=self._settings(),
        )

        assert stat.S_IMODE(os.lstat(declared_file).st_mode) & 0o20, "file missing group-write"
        for d in (local_root, local_root / "a", local_root / "a" / "b"):
            assert stat.S_IMODE(os.lstat(d).st_mode) & 0o20, f"dir missing group-write: {d}"

    def test_directory_target_is_accepted(self, tmp_path):
        """
        VFS setup passes its cache/manifest/log directories through the file pass.
        A directory target is valid and must receive file_mode, then dir_mode for the
        directories collected in pass 2.
        """
        local_root = tmp_path / "cache"
        target = local_root / "cas" / "test"
        target.mkdir(parents=True)
        os.chmod(target, 0o700)

        _set_fs_group_for_posix(
            file_paths=[str(target)],
            local_root=str(local_root),
            fs_permission_settings=self._settings(),
        )

        assert stat.S_IMODE(os.lstat(target).st_mode) & 0o20, "directory target not changed"
        assert stat.S_IMODE(os.lstat(local_root).st_mode) & 0o20, "root dir not changed"

    def test_trusted_symlink_target_in_job_writable_dir_is_refused(
        self, trusted_temp_dir, monkeypatch
    ):
        """
        A link in a root-owned directory is not enough: the job can replace a target
        that lives in a job-writable directory. The target must be validated too.
        """
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch)

        trusted_dir = trusted_temp_dir / "opt"
        trusted_dir.mkdir(mode=0o755)
        job_area = trusted_temp_dir / "job-area"
        job_area.mkdir()
        os.chmod(job_area, _WORLD_WRITABLE_DIR_MODE)
        target = job_area / "assets"
        target.mkdir()
        victim_child = target / "file.txt"
        victim_child.write_text("root only\n")
        os.chmod(victim_child, 0o600)
        link = trusted_dir / "assets"
        link.symlink_to(target, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            _open_directory_no_untrusted_symlinks(str(link), "ignored", None)

        assert stat.S_IMODE(os.lstat(victim_child).st_mode) == 0o600

    def test_directory_path_uses_f_getpath_without_proc(self, tmp_path, monkeypatch):
        """
        Without /proc (macOS), the path of the opened directory comes from F_GETPATH, not
        from the tracked path, which the job user may have changed since it was opened.
        """
        import fcntl

        real = tmp_path / "real"
        real.mkdir()
        real_readlink = os.readlink

        def no_proc(path, *args, **kwargs):
            if str(path).startswith("/proc/self/fd/"):
                raise FileNotFoundError(path)
            return real_readlink(path, *args, **kwargs)

        def fake_fcntl(fd, cmd, arg):
            assert cmd == 4242
            return os.fsencode(str(real)).ljust(len(arg), b"\0")

        monkeypatch.setattr(os, "readlink", no_proc)
        monkeypatch.setattr(fcntl, "F_GETPATH", 4242, raising=False)
        monkeypatch.setattr(fcntl, "fcntl", fake_fcntl)
        fd = os.open(real, os.O_RDONLY | os.O_DIRECTORY)
        try:
            assert _secure_fs._directory_path_for_fd(fd, str(tmp_path / "swapped")) == str(real)
        finally:
            os.close(fd)

    def test_dot_dot_in_a_link_target_applies_to_the_directory_reached(
        self, trusted_temp_dir, monkeypatch
    ):
        """
        For ``link -> l2/../b`` where ``l2`` is itself a link, the kernel opens the
        ``b`` next to ``l2``'s target. A textual collapse would open the ``b`` next to
        ``link`` instead.
        """
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch)
        (trusted_temp_dir / "x" / "y").mkdir(parents=True)
        (trusted_temp_dir / "x" / "b").mkdir()
        (trusted_temp_dir / "a" / "b").mkdir(parents=True)
        (trusted_temp_dir / "a" / "l2").symlink_to(
            trusted_temp_dir / "x" / "y", target_is_directory=True
        )
        link = trusted_temp_dir / "a" / "link"
        link.symlink_to("l2/../b", target_is_directory=True)
        expected = trusted_temp_dir / "x" / "b"
        assert os.path.realpath(link) == str(expected)

        fd, _ = _open_directory_no_untrusted_symlinks(str(link), "ignored", None)
        try:
            assert os.fstat(fd).st_ino == os.stat(expected).st_ino
        finally:
            os.close(fd)

    def test_trusted_symlink_with_trusted_target_is_followed(self, trusted_temp_dir, monkeypatch):
        """Preserve legitimate OS links such as /tmp -> /private/tmp."""
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch)

        trusted_dir = trusted_temp_dir / "opt"
        trusted_dir.mkdir(mode=0o755)
        target = trusted_temp_dir / "private" / "tmp"
        target.mkdir(parents=True)
        os.chmod(target, _TRUSTED_DIR_MODE)
        link = trusted_dir / "tmp"
        link.symlink_to(target, target_is_directory=True)

        fd, _ = _open_directory_no_untrusted_symlinks(str(link), "ignored", None)
        try:
            assert stat.S_ISDIR(os.fstat(fd).st_mode)
        finally:
            os.close(fd)

    def test_job_owned_directory_without_write_bits_is_untrusted(self, tmp_path):
        """The owner can chmod a directory, so cleared write bits do not make it trusted."""
        directory = tmp_path / "owned"
        directory.mkdir()
        os.chmod(directory, 0o500)

        assert _is_untrusted_writable(os.lstat(directory), os.getuid(), set())

    def test_directory_with_posix_acl_is_untrusted(self, tmp_path):
        """A POSIX access ACL can grant write access that the mode bits do not show."""
        directory = tmp_path / "acl"
        directory.mkdir()
        os.chmod(directory, 0o700)
        # Minimal valid POSIX access ACL: user_obj rw-, group_obj r--, mask r--,
        # other ---. The exact grants do not matter; the presence of an ACL does.
        acl_blob = (
            b"\x02\x00\x00\x00"
            b"\x01\x00\x06\x00\xff\xff\xff\xff"
            b"\x04\x00\x04\x00\xff\xff\xff\xff"
            b"\x10\x00\x04\x00\xff\xff\xff\xff"
            b"\x20\x00\x00\x00\xff\xff\xff\xff"
        )
        # os.setxattr exists only on Linux.
        setxattr = getattr(os, "setxattr", None)
        if setxattr is None:
            pytest.skip("os.setxattr is not available on this platform.")
        try:
            setxattr(directory, "system.posix_acl_access", acl_blob)
        except OSError as e:
            pytest.skip(f"Cannot set a POSIX ACL on this platform: {e}")

        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            # Use a uid that does not own the directory so the owner rule is not the
            # reason it is considered untrusted.
            assert _is_untrusted_writable(os.fstat(fd), os.getuid() + 1, set(), fd)
        finally:
            os.close(fd)

    def test_unresolvable_identity_fails_closed_for_symlinks(self, tmp_path, monkeypatch):
        """
        Without a complete job identity, writability cannot be determined. Real
        directories must still open, but symbolic links must not be followed.
        """
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda os_user, os_group: (None, set(), False),
        )
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real_dir, target_is_directory=True)

        fd, _ = _open_directory_no_untrusted_symlinks(str(real_dir), "missing", None)
        os.close(fd)

        with pytest.raises(PathOutsideDirectoryError):
            _open_directory_no_untrusted_symlinks(str(link), "missing", None)


def _fake_stat(mode: int, uid: int, gid: int = 0) -> os.stat_result:
    """A minimal stat result for exercising _is_untrusted_writable without root."""
    return os.stat_result((mode, 0, 0, 1, uid, gid, 0, 0, 0, 0))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only permission pass.")
class TestStickyDirectoryAndContainingDirectory:
    """Round 3: sticky-directory entries, group-writable parents, and macOS paths."""

    _JOB_UID = 4242

    def _simulate_root_agent(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        # Force the boundary even when the test process is itself root.
        monkeypatch.setattr(
            _secure_fs,
            "_should_enforce_untrusted_paths",
            lambda uid, identity_complete=True: True,
        )

    def _simulate_job_identity(self, monkeypatch, gids=frozenset()):
        job_uid = os.getuid() + 1
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda os_user, os_group: (job_uid, set(gids), True),
        )
        return job_uid

    def test_sticky_world_writable_dir_trusts_an_entry_the_job_does_not_own(self):
        sticky_tmp = _fake_stat(stat.S_IFDIR | 0o1777, uid=0)
        root_link = _fake_stat(stat.S_IFLNK | 0o777, uid=0)
        assert not _is_untrusted_writable(sticky_tmp, self._JOB_UID, set(), entry_stat=root_link)

    def test_sticky_world_writable_dir_rejects_a_job_owned_entry(self):
        sticky_tmp = _fake_stat(stat.S_IFDIR | 0o1777, uid=0)
        job_link = _fake_stat(stat.S_IFLNK | 0o777, uid=self._JOB_UID)
        assert _is_untrusted_writable(sticky_tmp, self._JOB_UID, set(), entry_stat=job_link)

    def test_sticky_dir_without_entry_stat_stays_untrusted(self):
        """Without the entry's owner, a writable sticky directory cannot be trusted."""
        sticky_tmp = _fake_stat(stat.S_IFDIR | 0o1777, uid=0)
        assert _is_untrusted_writable(sticky_tmp, self._JOB_UID, set())

    def test_sticky_dir_owned_by_job_is_untrusted_even_for_root_entries(self):
        """The directory owner can remove any entry in a sticky directory."""
        job_sticky = _fake_stat(stat.S_IFDIR | 0o1777, uid=self._JOB_UID)
        root_link = _fake_stat(stat.S_IFLNK | 0o777, uid=0)
        assert _is_untrusted_writable(job_sticky, self._JOB_UID, set(), entry_stat=root_link)

    def test_non_sticky_world_writable_dir_ignores_entry_owner(self):
        world = _fake_stat(stat.S_IFDIR | 0o777, uid=0)
        root_link = _fake_stat(stat.S_IFLNK | 0o777, uid=0)
        assert _is_untrusted_writable(world, self._JOB_UID, set(), entry_stat=root_link)

    def test_sticky_group_writable_dir_trusts_entry_the_job_does_not_own(self):
        group_sticky = _fake_stat(stat.S_IFDIR | 0o1770, uid=0, gid=77)
        root_link = _fake_stat(stat.S_IFLNK | 0o777, uid=0)
        job_link = _fake_stat(stat.S_IFLNK | 0o777, uid=self._JOB_UID)
        assert not _is_untrusted_writable(group_sticky, self._JOB_UID, {77}, entry_stat=root_link)
        assert _is_untrusted_writable(group_sticky, self._JOB_UID, {77}, entry_stat=job_link)

    def test_symlink_in_sticky_dir_not_owned_by_job_is_followed(
        self, trusted_temp_dir, monkeypatch
    ):
        """
        Models /tmp (sticky, world-writable) holding a root-owned link. The job cannot
        rename or remove an entry it does not own there, so the link is trusted.
        """
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch)

        sticky = trusted_temp_dir / "sticky-tmp"
        sticky.mkdir()
        os.chmod(sticky, _STICKY_WORLD_WRITABLE_DIR_MODE)
        target = trusted_temp_dir / "private" / "data"
        target.mkdir(parents=True)
        os.chmod(target, _TRUSTED_DIR_MODE)
        os.chmod(target.parent, _TRUSTED_DIR_MODE)
        (sticky / "link").symlink_to(target, target_is_directory=True)

        fd, _ = _open_directory_no_untrusted_symlinks(str(sticky / "link"), "ignored", None)
        try:
            assert os.fstat(fd).st_ino == os.stat(target).st_ino
        finally:
            os.close(fd)

    def test_symlink_target_through_sticky_dir_is_followed(self, trusted_temp_dir, monkeypatch):
        """The per-component target check consults the component's owner in a sticky dir."""
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch)

        sticky = trusted_temp_dir / "sticky-tmp"
        sticky.mkdir()
        os.chmod(sticky, _STICKY_WORLD_WRITABLE_DIR_MODE)
        target = sticky / "agent-owned"
        target.mkdir()
        os.chmod(target, _TRUSTED_DIR_MODE)
        trusted_dir = trusted_temp_dir / "opt"
        trusted_dir.mkdir(mode=0o755)
        (trusted_dir / "link").symlink_to(target, target_is_directory=True)

        fd, _ = _open_directory_no_untrusted_symlinks(str(trusted_dir / "link"), "ignored", None)
        try:
            assert os.fstat(fd).st_ino == os.stat(target).st_ino
        finally:
            os.close(fd)

    def test_symlink_in_job_group_writable_session_dir_is_refused(
        self, trusted_temp_dir, monkeypatch
    ):
        """
        A session directory owned by another uid but group-writable by the job's group
        is job-writable, so a symlink planted there must not be followed.
        """
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch, gids={os.getgid()})

        outside = trusted_temp_dir / "outside"
        outside.mkdir()
        os.chmod(outside, _TRUSTED_DIR_MODE)
        session = trusted_temp_dir / "session"
        session.mkdir()
        os.chmod(session, _GROUP_WRITABLE_DIR_MODE)
        (session / "assets").symlink_to(outside, target_is_directory=True)

        with pytest.raises(PathOutsideDirectoryError):
            _open_directory_no_untrusted_symlinks(str(session / "assets"), "ignored", None)

    def test_symlink_in_group_writable_dir_of_another_group_is_followed(
        self, trusted_temp_dir, monkeypatch
    ):
        """Control: the same layout is trusted when the job is not in the owning group."""
        self._simulate_root_agent(monkeypatch)
        self._simulate_job_identity(monkeypatch, gids=set())

        outside = trusted_temp_dir / "outside"
        outside.mkdir()
        os.chmod(outside, _TRUSTED_DIR_MODE)
        session = trusted_temp_dir / "session"
        session.mkdir()
        os.chmod(session, _GROUP_WRITABLE_DIR_MODE)
        (session / "assets").symlink_to(outside, target_is_directory=True)

        fd, _ = _open_directory_no_untrusted_symlinks(str(session / "assets"), "ignored", None)
        os.close(fd)

    def test_relative_symlink_resolves_against_real_parent_without_proc(
        self, tmp_path, monkeypatch
    ):
        """
        A relative link is resolved against the directory that holds it, not the path
        used to reach it. Without /proc (macOS), the tracked parent path, which itself
        goes through a link, must be canonicalized. A lexical join would resolve
        alias/../target to <tmp>/target, which does not exist.
        """
        real_sub = tmp_path / "real" / "sub"
        real_sub.mkdir(parents=True)
        target = tmp_path / "real" / "target"
        target.mkdir()
        (tmp_path / "alias").symlink_to(real_sub, target_is_directory=True)
        (real_sub / "rel").symlink_to(Path("..") / "target", target_is_directory=True)

        real_readlink = os.readlink

        def _no_proc_readlink(path, *args, **kwargs):
            if str(path).startswith("/proc/"):
                raise OSError(errno.ENOENT, "no /proc on this platform")
            return real_readlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "readlink", _no_proc_readlink)
        # This test is about link resolution, not trust. Under a root test process with
        # no identity, every link in a non-root-owned directory would be refused.
        monkeypatch.setattr(
            _secure_fs, "_should_enforce_untrusted_paths", lambda *args, **kwargs: False
        )

        fd, _ = _open_directory_no_untrusted_symlinks(str(tmp_path / "alias" / "rel"), None, None)
        try:
            assert os.fstat(fd).st_ino == os.stat(target).st_ino
        finally:
            os.close(fd)

    def test_directory_path_for_fd_without_proc_canonicalizes_tracked_path(
        self, tmp_path, monkeypatch
    ):
        real = tmp_path / "private" / "tmp"
        real.mkdir(parents=True)
        (tmp_path / "tmp").symlink_to(Path("private") / "tmp", target_is_directory=True)

        real_readlink = os.readlink

        def _no_proc_readlink(path, *args, **kwargs):
            if str(path).startswith("/proc/"):
                raise OSError(errno.ENOENT, "no /proc on this platform")
            return real_readlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "readlink", _no_proc_readlink)
        fd = os.open(real, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            assert _secure_fs._directory_path_for_fd(fd, str(tmp_path / "tmp")) == str(
                real.resolve()
            )
        finally:
            os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only directory walk.")
class TestRootAgentWithoutJobIdentity:
    """
    A root agent given no job identity cannot tell which directories the job owns. It
    may follow a link only in a directory that only root can change, so stable OS links
    (for example macOS /tmp -> private/tmp) keep working and anything else is refused.
    """

    def _layout(self, base: Path) -> Path:
        holder = base / "holder"
        holder.mkdir()
        target = base / "real" / "lib"
        target.mkdir(parents=True)
        (holder / "lib").symlink_to(target, target_is_directory=True)
        return holder

    def _fake_root_ownership(self, monkeypatch, directories, holder: Path, holder_mode: int):
        """
        Report every directory in ``directories`` as root-owned 0755 and ``holder`` as
        root-owned with ``holder_mode``. Only directory descriptors are rewritten.
        """
        real_fstat = os.fstat
        overrides = {}
        for directory in directories:
            st = os.stat(directory)
            overrides[(st.st_dev, st.st_ino)] = stat.S_IFDIR | 0o755
        holder_stat = os.stat(holder)
        overrides[(holder_stat.st_dev, holder_stat.st_ino)] = stat.S_IFDIR | holder_mode

        def fake_fstat(fd):
            result = real_fstat(fd)
            mode = overrides.get((result.st_dev, result.st_ino))
            if mode is None:
                return result
            values = list(result[:10])
            values[stat.ST_MODE] = mode
            values[stat.ST_UID] = 0
            return os.stat_result(values)

        monkeypatch.setattr(os, "fstat", fake_fstat)
        monkeypatch.setattr(_secure_fs, "_has_posix_acl", lambda fd: False)
        monkeypatch.setattr(os, "geteuid", lambda: 0)

    def _ancestors(self, path: Path):
        return [path, *path.parents]

    def test_follows_a_root_owned_link_in_a_root_owned_0755_directory(
        self, trusted_temp_dir, monkeypatch
    ):
        holder = self._layout(trusted_temp_dir)
        target = trusted_temp_dir / "real" / "lib"
        self._fake_root_ownership(
            monkeypatch, self._ancestors(target.parent), holder, holder_mode=0o755
        )

        fd, _ = _open_directory_no_untrusted_symlinks(str(holder / "lib"), None, None)
        try:
            assert os.fstat(fd).st_ino == os.stat(target).st_ino
        finally:
            os.close(fd)

    def test_refuses_the_same_link_in_a_root_owned_0777_directory(
        self, trusted_temp_dir, monkeypatch
    ):
        holder = self._layout(trusted_temp_dir)
        target = trusted_temp_dir / "real" / "lib"
        self._fake_root_ownership(
            monkeypatch, self._ancestors(target.parent), holder, holder_mode=0o777
        )

        with pytest.raises(PathOutsideDirectoryError):
            _open_directory_no_untrusted_symlinks(str(holder / "lib"), None, None)

    @pytest.mark.skipif(os.geteuid() == 0, reason="Needs a directory the test user cannot write.")
    def test_refuses_a_link_whose_target_passes_through_a_writable_directory(
        self, trusted_temp_dir, monkeypatch
    ):
        """The link's own directory is trusted, but the target's parent is not."""
        holder = self._layout(trusted_temp_dir)
        target = trusted_temp_dir / "real" / "lib"
        # "real" (the target's parent) is left with its real, non-root owner.
        self._fake_root_ownership(
            monkeypatch, self._ancestors(trusted_temp_dir), holder, holder_mode=0o755
        )

        with pytest.raises(PathOutsideDirectoryError):
            _open_directory_no_untrusted_symlinks(str(holder / "lib"), None, None)
        assert target.is_dir()

    def test_unresolved_identity_still_fails_closed_in_a_root_owned_directory(
        self, trusted_temp_dir, monkeypatch
    ):
        """An identity that was supplied but could not be resolved is not "no identity"."""
        holder = self._layout(trusted_temp_dir)
        target = trusted_temp_dir / "real" / "lib"
        self._fake_root_ownership(
            monkeypatch, self._ancestors(target.parent), holder, holder_mode=0o755
        )
        monkeypatch.setattr(
            _secure_fs,
            "_resolve_untrusted_identity",
            lambda os_user, os_group: (None, set(), False),
        )

        with pytest.raises(PathOutsideDirectoryError, match="could not be resolved"):
            _open_directory_no_untrusted_symlinks(str(holder / "lib"), "no-such-user", None)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only directory walk.")
class TestParentReferenceRejection:
    def test_dot_dot_component_is_refused_before_abspath(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        with pytest.raises(PathOutsideDirectoryError, match="'..'"):
            _open_directory_no_untrusted_symlinks(str(tmp_path / "a" / ".." / "b"), None, None)

    def test_dot_dot_after_an_in_tree_symlink_is_refused(self, tmp_path):
        """abspath would collapse d/.. to the tree root; the kernel would not."""
        deep = tmp_path / "tree" / "x" / "y"
        deep.mkdir(parents=True)
        (tmp_path / "tree" / "d").symlink_to(deep, target_is_directory=True)
        with pytest.raises(PathOutsideDirectoryError):
            _open_directory_no_untrusted_symlinks(
                f"{tmp_path}/tree/d/../../../escaped", None, None, create=True
            )
        assert not (tmp_path / "escaped").exists()

    def test_names_that_only_contain_dots_are_allowed(self, tmp_path):
        target = tmp_path / "..hidden" / "...x"
        target.mkdir(parents=True)
        fd, _ = _open_directory_no_untrusted_symlinks(str(target), None, None)
        os.close(fd)

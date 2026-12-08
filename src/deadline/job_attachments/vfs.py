# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

import logging
import os
import re as _re
import shutil
import subprocess
import sys as _sys
import time
from pathlib import Path
import threading
from typing import Callable, Dict, List, Tuple, Union, Optional

from .exceptions import (
    PathOutsideDirectoryError as _PathOutsideDirectoryError,
    SystemCommandNotFoundError,
    VFSExecutableMissingError,
    VFSFailedToMountError,
    VFSLaunchScriptMissingError,
    VFSRunPathNotSetError,
)

from .os_file_permission import PosixFileSystemPermissionSettings
from ._secure_fs import (
    _NEW_FILE_MODE,
    _ensure_directory_no_untrusted_symlinks,
    _open_directory_no_untrusted_symlinks,
    _open_regular_file_at,
    _resolve_gid_for_group,
    _set_group_and_mode_at,
)

log = logging.getLogger(__name__)

DEADLINE_VFS_ENV_VAR = "DEADLINE_VFS_PATH"
DEADLINE_VFS_CACHE_ENV_VAR = "DEADLINE_VFS_CACHE"
DEADLINE_VFS_EXECUTABLE = "deadline_vfs"
DEADLINE_VFS_INSTALL_PATH = "/opt/deadline_vfs"
DEADLINE_VFS_EXECUTABLE_SCRIPT = "/scripts/production/al2/run_deadline_vfs_al2.sh"

DEADLINE_VFS_PID_FILE_NAME = "vfs_pids.txt"
DEADLINE_MANIFEST_GROUP_READ_PERMS = 0o640

# The pid file is job-writable; these bound the work and waiting it can cause.
_MAX_PID_FILE_BYTES = 1024 * 1024
_MAX_PID_FILE_ENTRIES = 64
_MAX_TOTAL_SHUTDOWN_WAIT_SECONDS = 120
# A hung fusermount3 or findmnt (for example on a wedged FUSE mount) must not hang the
# agent, so each run is bounded. A timeout is treated as a failed command.
_FUSERMOUNT_TIMEOUT_SECONDS = 30
_FINDMNT_TIMEOUT_SECONDS = 10
_PID_LINE_PATTERN = _re.compile(r"^(.*):([0-9]+):(.*)$")

VFS_CACHE_REL_PATH_IN_SESSION = ".vfs_object_cache"
VFS_MANIFEST_FOLDER_IN_SESSION = ".vfs_manifests"
VFS_LOGS_FOLDER_IN_SESSION = ".vfs_logs"

VFS_MANIFEST_FOLDER_PERMISSIONS = PosixFileSystemPermissionSettings(
    os_user="",
    os_group="",
    dir_mode=0o31,
    file_mode=0o64,
)

# Searched in order; the first executable match is used.
_SUDO_SEARCH_DIRECTORIES: Tuple[str, ...] = (
    # NixOS keeps the setuid wrapper here; its /usr/bin copy is missing or not setuid.
    "/run/wrappers/bin",
    # Standard location on most distributions, including Amazon Linux.
    "/usr/bin",
    # Older layouts where /bin is not merged into /usr/bin.
    "/bin",
)


def _find_sudo() -> str:
    """
    Return the absolute path to sudo from a fixed list of system directories.
    PATH is not used, so the result does not depend on the caller's environment.
    """
    for directory in _SUDO_SEARCH_DIRECTORIES:
        candidate = os.path.join(directory, "sudo")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise SystemCommandNotFoundError(
        f"sudo was not found in any of: {', '.join(_SUDO_SEARCH_DIRECTORIES)}. PATH is not searched."
    )


class VFSProcessManager(object):
    exe_path: Optional[str] = None
    launch_script_path: Optional[str] = None
    library_path: Optional[str] = None
    cwd_path: Optional[str] = None

    _mount_point: str
    _vfs_proc: Optional[subprocess.Popen]
    # Mounts started by this process, per session directory, so that cleanup does not
    # depend on the job-writable pid file to find them.
    _started_mounts: Dict[str, List[str]] = {}
    _started_mounts_lock = threading.Lock()
    _vfs_thread: Optional[threading.Thread]
    _mount_temp_directory: Optional[str]
    _run_path: Optional[Union[os.PathLike, str]]
    _asset_bucket: str
    _region: str
    _manifest_path: str
    _os_user: str
    _os_env_vars: Dict[str, str]
    _os_group: Optional[str]
    _cas_prefix: Optional[str]
    _asset_cache_path: Optional[str]

    def __init__(
        self,
        asset_bucket: str,
        region: str,
        manifest_path: str,
        mount_point: str,
        os_user: str,
        os_env_vars: Dict[str, str],
        os_group: Optional[str] = None,
        cas_prefix: Optional[str] = None,
        asset_cache_path: Optional[str] = None,
        on_mount_complete: Optional[Callable[[bool], None]] = None,
    ):
        self._mount_point = mount_point
        self._vfs_proc = None
        self._vfs_thread = None
        self._mount_temp_directory = None
        self._run_path = None
        self._asset_bucket = asset_bucket
        self._region = region
        self._manifest_path = manifest_path
        self._os_user = os_user
        self._os_group = os_group
        self._os_env_vars = os_env_vars
        self._cas_prefix = cas_prefix
        self._asset_cache_path = asset_cache_path
        self._on_mount_complete = on_mount_complete

    @classmethod
    def _open_pid_file_at(cls, session_fd: int, flags: int) -> int:
        """
        Open the VFS pid file relative to a securely opened session directory.

        The job user can write the session directory, so the name is opened without
        following a link or blocking on a FIFO, and anything but a regular single-link
        file no larger than _MAX_PID_FILE_BYTES is refused. When ``flags`` contains
        O_CREAT, a new file gets mode 0o644, narrowed by the umask.
        """
        fd, pid_stat = _open_regular_file_at(
            session_fd,
            DEADLINE_VFS_PID_FILE_NAME,
            flags,
            "The VFS pid file",
            mode=_NEW_FILE_MODE,
        )
        if pid_stat.st_size > _MAX_PID_FILE_BYTES:
            os.close(fd)
            raise _PathOutsideDirectoryError(
                f"VFS pid file is larger than {_MAX_PID_FILE_BYTES} bytes: "
                f"{DEADLINE_VFS_PID_FILE_NAME}"
            )
        return fd

    @staticmethod
    def _read_pid_file_lines(file) -> List[str]:
        """
        Read the pid file's lines from a binary file object, refusing more than
        _MAX_PID_FILE_BYTES.

        The size is checked at open time, but the job can append after that, so the
        read itself is bounded too, in bytes. Raises UnicodeDecodeError for text that is
        not UTF-8.
        """
        content = file.read(_MAX_PID_FILE_BYTES + 1)
        if len(content) > _MAX_PID_FILE_BYTES:
            raise _PathOutsideDirectoryError(
                f"VFS pid file is larger than {_MAX_PID_FILE_BYTES} bytes: "
                f"{DEADLINE_VFS_PID_FILE_NAME}"
            )
        return content.decode("utf-8").splitlines()

    @staticmethod
    def _parse_pid_line(line: str) -> Optional[Tuple[str, str, str]]:
        """
        Parse one ``mount_point:pid:manifest_path`` entry from the VFS pid file.

        The pid file lives in a job-writable session directory, so its contents are
        untrusted. Blank lines are skipped and malformed lines are ignored rather than
        raising. The pid is the last all-digit field between two colons, so a colon in
        the mount point is kept as part of it; a manifest path that itself contains
        ":<digits>:" would be split at that point instead.
        """
        line = line.strip()
        if not line:
            return None
        match = _PID_LINE_PATTERN.match(line)
        if match is None:
            log.warning(f"Ignoring malformed VFS pid file entry: {line!r}")
            return None
        mount_point, pid, manifest_path = match.groups()
        if "\n" in mount_point or "\r" in mount_point:
            log.warning(f"Ignoring VFS pid file entry with a newline in its mount point: {line!r}")
            return None
        return mount_point, pid, manifest_path

    @staticmethod
    def _is_mount_point_in_session(mount_point: str, session_dir: Path) -> bool:
        """
        Whether a pid-file mount point may be acted on: an absolute path strictly
        below the session directory. Anything else in the job-writable pid file is
        ignored, so it cannot direct the agent to unmount or wait on other paths.
        """
        if not mount_point or not os.path.isabs(mount_point):
            return False
        # The check is on the text of the path only. Resolving links here would stat a
        # path below a FUSE mount in this process, which blocks with no time limit when
        # the job stops its FUSE server. findmnt runs with a timeout and fusermount3 runs
        # as the job user, so a link at the path gains the job nothing.
        session_abs = os.path.abspath(os.fspath(session_dir))
        mount_abs = os.path.abspath(mount_point)
        if mount_abs == session_abs:
            return False
        try:
            return os.path.commonpath([session_abs, mount_abs]) == session_abs
        except ValueError:
            return False

    @classmethod
    def _session_pid_entries(
        cls, lines: List[str], session_dir: Path
    ) -> List[Tuple[str, str, str]]:
        """
        Parse pid-file lines into entries the agent may act on: valid, inside the
        session directory, one per mount point, and at most _MAX_PID_FILE_ENTRIES.
        """
        entries: List[Tuple[str, str, str]] = []
        seen: set = set()
        for line in lines:
            entry = cls._parse_pid_line(line)
            if entry is None:
                continue
            mount_point = entry[0]
            if not cls._is_mount_point_in_session(mount_point, session_dir):
                log.warning(
                    f"Ignoring VFS pid file entry outside the session directory: {mount_point!r}"
                )
                continue
            if mount_point in seen:
                continue
            seen.add(mount_point)
            if len(entries) >= _MAX_PID_FILE_ENTRIES:
                log.warning(
                    f"VFS pid file has more than {_MAX_PID_FILE_ENTRIES} entries; "
                    "ignoring the rest."
                )
                break
            entries.append(entry)
        return entries

    @classmethod
    def _open_session_dir(
        cls, session_dir: Path, os_user: Optional[str], os_group: Optional[str] = None
    ) -> int:
        session_fd, _ = _open_directory_no_untrusted_symlinks(
            os.fspath(session_dir), os_user, os_group
        )
        return session_fd

    @classmethod
    def _read_pid_file_at(cls, session_fd: int, session_dir: Path) -> Optional[List[str]]:
        """
        Read the session's pid file through ``session_fd`` and return its lines.

        Returns None, after logging, when the file is missing or is refused as unsafe: a
        link, a special file, a hard-linked file, a file that is too large, or one that is
        not UTF-8.
        """
        pid_path = session_dir / DEADLINE_VFS_PID_FILE_NAME
        try:
            pid_fd = cls._open_pid_file_at(session_fd, os.O_RDONLY)
        except FileNotFoundError:
            log.warning(f"VFS pid file not found at {pid_path}")
            return None
        except (OSError, _PathOutsideDirectoryError) as e:
            log.warning(f"Refusing to read VFS pid file at {pid_path}: {e}")
            return None
        try:
            with os.fdopen(pid_fd, "rb") as file:
                return cls._read_pid_file_lines(file)
        except (OSError, _PathOutsideDirectoryError, UnicodeDecodeError) as e:
            log.warning(f"Refusing to read VFS pid file at {pid_path}: {e}")
            return None

    @classmethod
    def _remember_started_mount(cls, session_dir: Path, mount_point: str) -> None:
        """Record a mount this process started, outside the job-writable pid file."""
        key = os.path.abspath(os.fspath(session_dir))
        with cls._started_mounts_lock:
            mounts = cls._started_mounts.setdefault(key, [])
            if mount_point not in mounts:
                mounts.append(mount_point)

    @classmethod
    def _forget_started_mount(cls, session_dir: Path, mount_point: str) -> None:
        key = os.path.abspath(os.fspath(session_dir))
        with cls._started_mounts_lock:
            mounts = cls._started_mounts.get(key, [])
            if mount_point in mounts:
                mounts.remove(mount_point)
            if not mounts:
                cls._started_mounts.pop(key, None)

    @classmethod
    def _take_started_mounts(cls, session_dir: Path) -> List[str]:
        key = os.path.abspath(os.fspath(session_dir))
        with cls._started_mounts_lock:
            return cls._started_mounts.pop(key, [])

    @classmethod
    def kill_all_processes(cls, session_dir: Path, os_user: str) -> None:
        """
        Kill all existing VFS processes when outputs have been uploaded.

        The mounts this process started are shut down first, from an in-memory record,
        each with at least one attempt. The mounts listed in the job-writable pid file
        follow, within _MAX_TOTAL_SHUTDOWN_WAIT_SECONDS in total; any left when that is
        spent are not shut down. The pid file is then removed.

        :param session_dir: tmp directory for session
        :param os_user: the user running the job.
        """
        log.info("Terminating all VFS processes.")
        if _sys.platform == "win32":
            log.warning("The VFS is not supported on Windows; there are no VFS processes.")
            return
        # Mounts this process started are known without the job-writable pid file, so
        # they are shut down even when that file or the session directory is unusable,
        # and the job cannot crowd them out. The pid file adds the mounts started
        # elsewhere.
        own_mounts = cls._take_started_mounts(session_dir)
        session_fd: Optional[int] = None
        try:
            session_fd = cls._open_session_dir(session_dir, os_user)
        except FileNotFoundError:
            log.warning(f"VFS session directory not found at {session_dir}")
        except (OSError, _PathOutsideDirectoryError) as e:
            log.warning(f"Refusing to open the VFS session directory {session_dir}: {e}")
        try:
            lines = (
                cls._read_pid_file_at(session_fd, session_dir) or []
                if session_fd is not None
                else []
            )
            file_mounts = [
                entry[0]
                for entry in cls._session_pid_entries(lines, session_dir)
                if entry[0] not in own_mounts
            ]
            # The total time is bounded, so a pid file full of entries cannot keep the
            # agent waiting for each one in turn. Pid-file mounts left over when the
            # budget is spent are not shut down.
            wait_deadline = time.monotonic() + _MAX_TOTAL_SHUTDOWN_WAIT_SECONDS
            all_mounts = own_mounts + file_mounts
            for index, mount_point in enumerate(all_mounts):
                remaining_wait = int(wait_deadline - time.monotonic())
                if remaining_wait <= 0 and index >= len(own_mounts):
                    log.warning(
                        f"Stopped shutting down VFS mounts after "
                        f"{_MAX_TOTAL_SHUTDOWN_WAIT_SECONDS} seconds; "
                        f"{len(all_mounts) - index} mounts were not shut down."
                    )
                    break
                try:
                    cls._shutdown_libfuse_mount(
                        mount_point,
                        os_user,
                        session_dir,
                        mount_wait_seconds=max(0, remaining_wait),
                    )
                except Exception as e:
                    # One failed mount must not leave the remaining mounts running.
                    log.warning(f"Failed to shut down VFS mount at {mount_point}: {e}")
            # Unlink the directory entry itself, never the target of a symlink. An unsafe
            # entry the reader refused is removed the same way.
            if session_fd is not None:
                try:
                    os.unlink(DEADLINE_VFS_PID_FILE_NAME, dir_fd=session_fd)
                except FileNotFoundError:
                    # Already removed, which is the state this step wants.
                    pass
                except OSError as e:
                    log.warning(f"Could not remove the VFS pid file in {session_dir}: {e}")
        finally:
            if session_fd is not None:
                os.close(session_fd)

    @classmethod
    def get_shutdown_args(cls, mount_path: str, os_user: str):
        """
        Return the argument list to provide the subprocess run command to shut down the mount
        :param mount_path: path to mounted folder
        :param os_user: the user running the job.
        """
        fusermount3_path = os.path.join(cls.find_vfs_link_dir(), "fusermount3")
        if not os.path.exists(fusermount3_path):
            log.warning(f"fusermount3 not found at {cls.find_vfs_link_dir()}")
            return None
        return [_find_sudo(), "-u", os_user, fusermount3_path, "-u", mount_path]

    @classmethod
    def shutdown_libfuse_mount(cls, mount_path: str, os_user: str, session_dir: Path) -> bool:
        """
        Shut down the mount at the provided path using the fusermount3 unmount option
        as the provided user. Returns whether the mount is gone, waiting up to 60 seconds.
        :param mount_path: path to mounted folder
        """
        return cls._shutdown_libfuse_mount(mount_path, os_user, session_dir)

    @classmethod
    def _shutdown_libfuse_mount(
        cls, mount_path: str, os_user: str, session_dir: Path, mount_wait_seconds: int = 60
    ) -> bool:
        """
        Shut down the mount at the provided path using the fusermount3 unmount option
        as the provided user
        :param mount_path: path to mounted folder
        :param mount_wait_seconds: how long to wait for the mount to disappear
        """
        log.info(f"Attempting to shut down {mount_path} as {os_user}")
        shutdown_args = cls.get_shutdown_args(mount_path, os_user)
        if not shutdown_args:
            return False
        run_result: Optional[subprocess.CompletedProcess] = None
        # Keep the fusermount3 run inside the caller's wait budget (at least 1 second,
        # so an exhausted budget still makes one quick attempt).
        run_timeout = min(_FUSERMOUNT_TIMEOUT_SECONDS, max(1, mount_wait_seconds))
        try:
            run_result = subprocess.run(shutdown_args, check=True, timeout=run_timeout)
        except subprocess.TimeoutExpired:
            log.warning(f"Shutdown of {mount_path} did not finish within {run_timeout} seconds")
            return False
        except subprocess.CalledProcessError as e:
            log.warning(f"Shutdown failed with error {e}")
            # Don't reraise, check if mount is gone
        if run_result is not None:
            log.info(f"Shutdown returns {run_result.returncode}")
        return cls.wait_for_mount(
            mount_path, session_dir, mount_wait_seconds=mount_wait_seconds, expected=False
        )

    @classmethod
    def kill_process_at_mount(cls, session_dir: Path, mount_point: str, os_user: str) -> bool:
        """
        Kill the VFS instance running at the given mount_point and modify the VFS pid tracking
        file to remove the entry.

        :param session_dir: tmp directory for session
        :param mount_point: local directory to search for
        :param os_user: user to attempt shut down as
        """
        if not cls._is_mount_point_in_session(mount_point, session_dir):
            log.warning(f"{mount_point} is not below the session directory {session_dir}")
            return False
        if not cls._is_mount(mount_point, timeout_result=True):
            log.info(f"{mount_point} is not a mount, returning")
            return False
        log.info(f"Terminating deadline_vfs processes at {mount_point}.")
        mount_point_found: bool = False
        try:
            session_fd = cls._open_session_dir(session_dir, os_user)
        except FileNotFoundError:
            log.warning(f"VFS session directory not found at {session_dir}")
            return False
        try:
            try:
                pid_fd = cls._open_pid_file_at(session_fd, os.O_RDWR)
            except FileNotFoundError:
                log.warning(f"VFS pid file not found at {session_dir / DEADLINE_VFS_PID_FILE_NAME}")
                return False
            except (OSError, _PathOutsideDirectoryError) as e:
                log.warning(
                    f"Refusing to modify VFS pid file at "
                    f"{session_dir / DEADLINE_VFS_PID_FILE_NAME}: {e}"
                )
                return False
            with os.fdopen(pid_fd, "r+b") as file:
                try:
                    lines = cls._read_pid_file_lines(file)
                except (_PathOutsideDirectoryError, UnicodeDecodeError) as e:
                    log.warning(
                        f"Refusing to modify VFS pid file at "
                        f"{session_dir / DEADLINE_VFS_PID_FILE_NAME}: {e}"
                    )
                    return False
                file.seek(0)
                file.truncate()
                # Only valid, deduplicated, in-session entries are kept.
                for entry in cls._session_pid_entries(lines, session_dir):
                    if not mount_point_found and entry[0] == mount_point:
                        mount_point_found = True
                        continue
                    file.write((":".join(entry) + "\n").encode("utf-8"))
        finally:
            os.close(session_fd)

        if mount_point_found:
            # The pid file has already been rewritten without this entry; shut the
            # mount down after the descriptor is released.
            cls._forget_started_mount(session_dir, mount_point)
            cls._shutdown_libfuse_mount(mount_point, os_user, session_dir)
        return mount_point_found

    @classmethod
    def get_manifest_path_for_mount(cls, session_dir: Path, mount_point: str) -> Optional[Path]:
        """
        Given a mount_point this searches the pid file for the associated manifest path.

        :param session_dir: tmp directory for session
        :param mount_point: local directory associated with the desired manifest

        :returns: Path to the manifest file for mount if there is one. Only a regular file
            directly in the session's VFS manifest directory is returned.
        """
        return cls._get_manifest_path_for_mount(session_dir, mount_point)

    @classmethod
    def _get_manifest_path_for_mount(
        cls,
        session_dir: Path,
        mount_point: str,
        os_user: Optional[str] = None,
        os_group: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Given a mount_point this searches the pid file for the associated manifest path.

        :param session_dir: tmp directory for session
        :param mount_point: local directory associated with the desired manifest
        :param os_user: the job user whose symbolic links are untrusted.
        :param os_group: the job user's group.

        :returns: Path to the manifest file for mount if there is one. The pid file is
            job-writable, so only a regular file directly in the session's VFS manifest
            directory is returned.
        """
        try:
            session_fd = cls._open_session_dir(session_dir, os_user, os_group)
        except FileNotFoundError:
            log.warning(f"VFS session directory not found at {session_dir}")
            return None
        try:
            read_lines = cls._read_pid_file_at(session_fd, session_dir)
        finally:
            os.close(session_fd)
        if read_lines is None:
            return None
        lines = read_lines

        manifest_dir = session_dir / VFS_MANIFEST_FOLDER_IN_SESSION
        manifest_dir_abs = os.path.abspath(os.fspath(manifest_dir))
        for line in lines:
            entry = cls._parse_pid_line(line)
            if entry is None:
                continue
            mount_for_pid, _, manifest_path = entry
            if mount_for_pid != mount_point:
                continue

            # The pid file is job-writable. Only accept a direct child of the VFS
            # manifest directory, opened without following a symlink.
            if not os.path.isabs(manifest_path):
                log.warning(f"VFS manifest path is not absolute: {manifest_path}")
                return None
            manifest_path_abs = os.path.abspath(manifest_path)
            if os.path.dirname(manifest_path_abs) != manifest_dir_abs:
                log.warning(f"VFS manifest path is outside the manifest directory: {manifest_path}")
                return None
            manifest_name = os.path.basename(manifest_path_abs)
            try:
                manifest_dir_fd, _ = _open_directory_no_untrusted_symlinks(
                    manifest_dir_abs, os_user, os_group
                )
                try:
                    manifest_fd, _ = _open_regular_file_at(
                        manifest_dir_fd, manifest_name, os.O_RDONLY, "The VFS input manifest"
                    )
                    os.close(manifest_fd)
                finally:
                    os.close(manifest_dir_fd)
            except (OSError, _PathOutsideDirectoryError) as e:
                log.warning(f"Expected VFS input manifest at {manifest_path}: {e}")
                return None
            return Path(manifest_dir_abs) / manifest_name

        log.warning(f"No manifest found for mount {mount_point}")
        return None

    @classmethod
    def is_mount(cls, path) -> bool:
        """
        os.path.ismount returns false for libfuse mounts owned by "other users",
        use findmnt instead. A findmnt that does not finish in time counts as not mounted.
        """
        return cls._is_mount(path)

    @classmethod
    def _is_mount(cls, path, timeout_result: bool = False) -> bool:
        """
        os.path.ismount returns false for libfuse mounts owned by "other users",
        use findmnt instead

        :param timeout_result: what to return when findmnt does not finish in
            _FINDMNT_TIMEOUT_SECONDS. A caller that must not act as if nothing is mounted
            when it cannot tell passes True.
        """
        # "--" ends option parsing, so a path such as "--poll" is not read as an option.
        try:
            return (
                subprocess.run(
                    ["findmnt", "--", os.fspath(path)], timeout=_FINDMNT_TIMEOUT_SECONDS
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            log.warning(
                f"findmnt for {path} did not finish within {_FINDMNT_TIMEOUT_SECONDS} seconds"
            )
            return timeout_result

    @classmethod
    def wait_for_mount(cls, mount_path, session_dir, mount_wait_seconds=60, expected=True) -> bool:
        """
        After we've launched the VFS subprocess we need to wait
        for the OS to validate that the mount is in place before use
        :param mount_path: Path to mount to watch for
        :param session_dir: Session folder associated with mount
        :param mount_wait_seconds: Duration to wait for mount state
        :param expected: Wait for the mount to exist or no longer exist
        """
        log.info(f"Waiting for is_mount at {mount_path} to return {expected}..")
        wait_seconds = mount_wait_seconds
        # Each findmnt can take up to its timeout, so also bound the wait by wall clock.
        wait_deadline = time.monotonic() + mount_wait_seconds
        while wait_seconds >= 0:
            # A findmnt timeout never counts as reaching the expected state.
            if cls._is_mount(mount_path, timeout_result=not expected) == expected:
                log.info(f"is_mount on {mount_path} returns {expected}, returning")
                return True
            wait_seconds -= 1
            if time.monotonic() >= wait_deadline:
                break
            if wait_seconds >= 0:
                log.info(f"is_mount on {mount_path} not {expected}, sleeping...")
                time.sleep(1)
        log.info(f"Failed to find is_mount {expected} at {mount_path} after {mount_wait_seconds}")
        return False

    @classmethod
    def logs_folder_path(cls, session_dir: Path) -> Union[os.PathLike, str]:
        """
        Find the folder we expect VFS logs to be written to
        """
        return session_dir / VFS_LOGS_FOLDER_IN_SESSION

    def get_logs_folder(self) -> Union[os.PathLike, str]:
        """
        Find the folder we expect VFS logs to be written to
        """
        if self._run_path:
            return self.logs_folder_path(Path(self._run_path))
        raise VFSRunPathNotSetError("Attempted to find logs folder without run path")

    @classmethod
    def print_log_end(
        self, session_dir: Path, log_file_name="vfs_log.txt", lines=100, log_level=logging.WARNING
    ):
        """
        Retained for API compatibility. VFS diagnostics are emitted through captured process
        output instead of this method.

        :param session_dir: Unused session folder for the mount.
        :param log_file_name: Unused VFS log file name.
        :param lines: Unused maximum number of lines.
        :param log_level: Level for the compatibility message.
        """
        log.log(log_level, "VFS diagnostics are available through captured process output")

    @classmethod
    def find_vfs_link_dir(cls) -> str:
        """
        Get the path where links to any necessary executables which should be added to the path should live
        :returns: Path to the link folder
        """
        return os.path.join(os.path.dirname(VFSProcessManager.find_vfs()), "..", "link")

    def build_launch_command(self, mount_point: Union[os.PathLike, str]) -> List[str]:
        """
        Build the argument list to pass to Popen to launch VFS.

        Each value is a separate argument, so paths containing spaces or special
        characters reach the executable unchanged.

        :param mount_point: directory to mount which must be the first parameter seen by our executable
        :return: command argument list
        """
        executable = VFSProcessManager.find_vfs_launch_script()

        command = [
            _find_sudo(),
            "-E",
            "-u",
            self._os_user,
            str(executable),
            str(mount_point),
            "-f",
            "--clienttype=deadline",
            f"--bucket={self._asset_bucket}",
            f"--manifest={self._manifest_path}",
            f"--region={self._region}",
            "-oallow_other",
        ]
        if self._cas_prefix is not None:
            command.append(f"--casprefix={self._cas_prefix}")
        if self._asset_cache_path is not None:
            command.append(f"--cachedir={self._asset_cache_path}")

        log.info(f"Got launch command {command}")
        return command

    @classmethod
    def find_vfs_launch_script(cls) -> Union[os.PathLike, str]:
        """
        Determine where the VFS launch script lives so we can build the launch command
        :return: Path to VFS launch script
        """
        if VFSProcessManager.launch_script_path is not None:
            log.info(f"Using saved path {VFSProcessManager.launch_script_path} for launch script")
            return VFSProcessManager.launch_script_path

        exe = DEADLINE_VFS_EXECUTABLE
        # for exe in executables:
        log.info(f"Searching for {exe} launch script")
        exe_script = DEADLINE_VFS_EXECUTABLE_SCRIPT
        # Look for env var to construct script path
        if DEADLINE_VFS_ENV_VAR in os.environ:
            log.info(f"{DEADLINE_VFS_ENV_VAR} found in environment")
            environ_check = os.environ[DEADLINE_VFS_ENV_VAR] + exe_script
        else:
            log.warning(f"{DEADLINE_VFS_ENV_VAR} not found in environment")
            environ_check = DEADLINE_VFS_INSTALL_PATH + exe_script
        # Test if script path exists
        if os.path.exists(environ_check):
            log.info(f"Environ check found {exe} launch script at {environ_check}")
            VFSProcessManager.launch_script_path = environ_check
            return environ_check  # type: ignore[return-value]
        else:
            log.error(f"Failed to find {exe} launch script!")

        log.error("Failed to find both executables scripts!")
        raise VFSLaunchScriptMissingError

    @classmethod
    def find_vfs(cls) -> Union[os.PathLike, str]:
        """
        Determine where the VFS executable we'll be launching lives so we can
        find the correct relative paths around it for LD_LIBRARY_PATH and config files
        :return: Path to VFS executable
        """
        if VFSProcessManager.exe_path is not None:
            log.info(f"Using saved path {VFSProcessManager.exe_path}")
            return VFSProcessManager.exe_path

        exe = DEADLINE_VFS_EXECUTABLE
        # Use "which deadline_vfs" by default to find the executable location
        found_path = shutil.which(exe)
        if found_path is None:
            log.info(f"Cwd when finding {exe} is {os.getcwd()}")
            # If VFS executable isn't on the PATH, check if environment variable is set
            if DEADLINE_VFS_ENV_VAR in os.environ:
                log.info(f"{DEADLINE_VFS_ENV_VAR} set to {os.environ[DEADLINE_VFS_ENV_VAR]}")
                environ_check = os.environ[DEADLINE_VFS_ENV_VAR] + f"/bin/{exe}"
            else:
                log.info(f"{DEADLINE_VFS_ENV_VAR} env var not set")
                environ_check = DEADLINE_VFS_INSTALL_PATH + f"/bin/{exe}"
            if os.path.exists(environ_check):
                log.info(f"Environ check found {exe} at {environ_check}")
                found_path = environ_check
            else:
                # Last attempt looks for deadline_vfs in bin
                bin_check = os.path.join(os.getcwd(), f"bin/{exe}")
                if os.path.exists(bin_check):
                    log.info(f"Bin check found VFS at {bin_check}")
                    found_path = bin_check
                else:
                    log.error(f"Failed to find {exe}!")

        # Run final check to see if exe path was found
        if found_path is not None:
            log.info(f"Found {exe} at {found_path}")
            VFSProcessManager.exe_path = found_path
            return found_path  # type: ignore[return-value]

        log.error("Failed to find both executables!")
        raise VFSExecutableMissingError

    @classmethod
    def get_library_path(cls) -> Union[os.PathLike, str]:
        """
        Find our library dependencies which should be at ../lib relative to our executable
        """
        if VFSProcessManager.library_path is None:
            exe_path = VFSProcessManager.find_vfs()
            VFSProcessManager.library_path = os.path.normpath(
                os.path.join(os.path.dirname(exe_path), "../lib")
            )
        log.info(f"Using library path {VFSProcessManager.library_path}")
        return VFSProcessManager.library_path

    def get_file_path(self, relative_file_name: str) -> Union[os.PathLike, str]:
        return os.path.join(self._mount_point, relative_file_name)

    @classmethod
    def create_mount_point(cls, mount_point: Union[os.PathLike, str]) -> None:
        """
        By default fuse won't create our mount folder, create it if it doesn't exist.
        When this process runs as root, a symbolic link in the path is followed only in a
        directory with owner uid 0 that no group, other or ACL entry can write.
        """
        cls._create_mount_point(mount_point)

    @classmethod
    def _create_mount_point(
        cls,
        mount_point: Union[os.PathLike, str],
        os_user: Optional[str] = None,
        os_group: Optional[str] = None,
    ) -> None:
        """
        By default fuse won't create our mount folder, create it if it doesn't exist.

        The directory and any missing parents are created with the no-untrusted-symlink
        walk, and the mode of a new mount point is set through its descriptor, so a link
        planted in the job-writable session directory cannot redirect either step.

        :param os_user: the job user whose symbolic links are untrusted. When it is None
            and this process runs as root, a link is followed only in a directory that root
            owns and that no group, other or ACL entry can write.
        :param os_group: the job user's group.
        """
        log.info(f"Creating mount point at {mount_point}")
        if _ensure_directory_no_untrusted_symlinks(
            os.fspath(mount_point), os_user, os_group, mode_if_created=0o777
        ):
            log.info(f"Set the permissions of the new mount point at {mount_point}")

    @classmethod
    def get_cwd(cls) -> Union[os.PathLike, str]:
        """
        Determine the cwd we should hand to Popen.
        We expect a config/logging.ini file to exist relative to this folder.
        """
        if VFSProcessManager.cwd_path is None:
            exe_path = VFSProcessManager.find_vfs()
            # Use cwd one folder up from bin
            VFSProcessManager.cwd_path = os.path.normpath(
                os.path.join(os.path.dirname(exe_path), "..")
            )
        return VFSProcessManager.cwd_path

    def get_launch_environ(self) -> dict:
        """
        Get the environment variables we'll pass to the launch command.
        :returns: dictionary of default environment variables with VFS changes applied
        """
        my_env = {**self._os_env_vars}
        my_env["PATH"] = f"{VFSProcessManager.find_vfs_link_dir()}{os.pathsep}{os.environ['PATH']}"
        my_env["LD_LIBRARY_PATH"] = VFSProcessManager.get_library_path()  # type: ignore[assignment]
        if os.environ.get(DEADLINE_VFS_CACHE_ENV_VAR) is not None:
            my_env[DEADLINE_VFS_CACHE_ENV_VAR] = os.environ.get(DEADLINE_VFS_CACHE_ENV_VAR)  # type: ignore[assignment]

        return my_env

    def set_manifest_owner(self) -> None:
        """
        Set the manifest path to be owned by _os_user
        :raises LookupError: if the group does not exist.
        :raises PathOutsideDirectoryError: if the manifest or its directory is reached
            through a link the job user could have planted, or the manifest is not a
            regular file with one link.
        """
        log.info(
            f"Attempting to set group ownership on {self._manifest_path} for {self._os_user} to {self._os_group}"
        )
        if not os.path.exists(self._manifest_path):
            log.error(f"Manifest not found at {self._manifest_path}")
            return
        if self._os_group is not None:
            gid = _resolve_gid_for_group(self._os_group)
            manifest_dir, manifest_name = os.path.split(os.path.abspath(self._manifest_path))
            try:
                # The manifest's directory is in the job-writable session directory, so it
                # is opened with the no-untrusted-symlink walk and the manifest is changed
                # through its own descriptor.
                parent_fd, _ = _open_directory_no_untrusted_symlinks(
                    manifest_dir, self._os_user, self._os_group
                )
                try:
                    _set_group_and_mode_at(
                        parent_fd,
                        manifest_name,
                        gid,
                        DEADLINE_MANIFEST_GROUP_READ_PERMS,
                        "The VFS manifest",
                    )
                finally:
                    os.close(parent_fd)
            except OSError as e:
                log.error(f"Failed to set ownership with error {e}")
                raise

    def start(self, session_dir: Path) -> None:
        """
        Start our VFS process
        :return: VFS process id
        :raises VFSFailedToMountError: if a file system is already mounted at the mount
            point, or the VFS does not mount.
        :raises PathOutsideDirectoryError: if the session's pid file is a link, a special
            file, a hard-linked file or too large. The new mount is shut down first, as it
            is for any other error while the pid file is read or written.
        """
        self._run_path = session_dir
        log.info(f"Using run_path {self._run_path}")
        log.info(f"Using mount_point {self._mount_point}")
        if VFSProcessManager._is_mount(self._mount_point, timeout_result=True):
            # A second VFS on a live mount would stack over the first one.
            raise VFSFailedToMountError(
                f"Refusing to start a VFS at {self._mount_point}: a file system is already "
                "mounted there."
            )
        self.set_manifest_owner()
        VFSProcessManager._create_mount_point(self._mount_point, self._os_user, self._os_group)
        start_command = self.build_launch_command(self._mount_point)
        launch_env = self.get_launch_environ()
        log.info(f"Launching VFS with command {start_command}")
        log.info(f"Launching with environment {launch_env}")
        log.info(f"Launching as user {self._os_user}")

        try:

            def read_output_thread(pipe, log):
                # Runs in a thread to redirect VFS output into our log
                try:
                    for line in pipe:
                        log.info(line.decode("utf-8").strip())
                except Exception:
                    log.exception("Error reading VFS output")

            self._vfs_proc = subprocess.Popen(
                args=start_command,
                stdout=subprocess.PIPE,  # Create a new pipe
                stderr=subprocess.STDOUT,  # Merge stderr into the stdout pipe
                cwd=str(self._run_path),
                env=launch_env,
            )

            self._vfs_thread = threading.Thread(
                target=read_output_thread, args=[self._vfs_proc.stdout, log], daemon=True
            )
            self._vfs_thread.start()

        except Exception as e:
            log.exception(f"Exception during launch with command {start_command} exception {e}")
            raise e
        log.info(f"Launched VFS as pid {self._vfs_proc.pid}")

        is_mounted = VFSProcessManager.wait_for_mount(self.get_mount_point(), session_dir)
        if self._on_mount_complete is not None:
            self._on_mount_complete(is_mounted)

        if not is_mounted:
            log.error("Failed to mount, shutting down")
            raise VFSFailedToMountError

        try:
            self._record_mount_in_pid_file(session_dir)
        except BaseException:
            # A mount that the pid file does not record would outlive the session, so it
            # is shut down before the error is raised.
            log.error(f"Failed to record the VFS at {self._mount_point}; shutting it down")
            try:
                VFSProcessManager._shutdown_libfuse_mount(
                    os.fspath(self._mount_point), self._os_user, session_dir
                )
            except Exception as e:
                # The error that stopped the recording is the one to report.
                log.error(f"Failed to shut down the VFS at {self._mount_point}: {e}")
            raise

    def _record_mount_in_pid_file(self, session_dir: Path) -> None:
        """
        Add this VFS to the session's pid file, replacing any entry for the same mount.

        The pid file lives in the job-writable session directory, so it is read and
        rewritten through one descriptor and never re-opened by path. The rewrite keeps
        the entries ``_session_pid_entries`` accepts, as ``kill_process_at_mount`` does.
        """
        if self._vfs_proc is None:
            raise VFSFailedToMountError("The VFS process was not started.")
        session_fd = self._open_session_dir(session_dir, self._os_user, self._os_group)
        try:
            pid_fd = self._open_pid_file_at(session_fd, os.O_RDWR | os.O_CREAT)
            with os.fdopen(pid_fd, "r+b") as file:
                lines = self._read_pid_file_lines(file)
                file.seek(0)
                file.truncate()
                file.write(
                    f"{self._mount_point}:{self._vfs_proc.pid}:{self._manifest_path}\n".encode(
                        "utf-8"
                    )
                )
                for entry in self._session_pid_entries(lines, session_dir):
                    entry_mount_point, entry_pid, _ = entry
                    if os.fspath(self._mount_point) == entry_mount_point:
                        log.warning(f"Pid {entry_pid} entry not removed at {entry_mount_point}")
                        continue
                    file.write((":".join(entry) + "\n").encode("utf-8"))
        finally:
            os.close(session_fd)
        VFSProcessManager._remember_started_mount(session_dir, os.fspath(self._mount_point))

    def get_mount_point(self) -> Union[os.PathLike, str]:
        return self._mount_point

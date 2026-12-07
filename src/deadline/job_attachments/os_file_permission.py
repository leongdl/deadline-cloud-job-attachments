# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

import errno
import os
from pathlib import Path
import stat
import sys
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Set, Tuple, Union

from .exceptions import AssetSyncError, PathOutsideDirectoryError
from ._utils import _get_long_path_compatible_path, _is_relative_to, _normalize_windows_path


@dataclass
class PosixFileSystemPermissionSettings:
    """
    A dataclass representing file system permission-related information
    for Posix. The specified permission modes will be bitwise-OR'ed with
    the directory or file's existing permissions.

    Attributes:
        os_user (str): The target operating system user for ownership.
        os_group (str): The target operating system group for ownership.
        dir_mode (int): The permission mode to be added to directories.
        file_mode (int): The permission mode to be added to files.
    """

    os_user: str
    os_group: str
    dir_mode: int
    file_mode: int


@dataclass
class WindowsPermissionEnum(Enum):
    """
    An enumeration of different Windows permission flags.
    """

    READ = "READ"
    WRITE = "WRITE"
    EXECUTE = "EXECUTE"
    READ_WRITE = "READ_WRITE"
    FULL_CONTROL = "FULL_CONTROL"


@dataclass
class WindowsFileSystemPermissionSettings:
    """
    A dataclass representing file system permission-related information
    for Windows.

    Attributes:
        os_user (str): The target operating system user or ownership.
        os_group (str): The target operating system group for ownership.
        dir_mode (WindowsPermissionEnum): The permission mode to be added to directories.
        file_mode (WindowsPermissionEnum): The permission mode to be added to files.
    """

    os_user: str
    dir_mode: WindowsPermissionEnum
    file_mode: WindowsPermissionEnum


# A union of different file system permission settings that are based on the underlying OS.
FileSystemPermissionSettings = Union[
    PosixFileSystemPermissionSettings, WindowsFileSystemPermissionSettings
]

# The mode open() passes when it creates a file (0o666). The process umask narrows it,
# so a file created with os.open and this mode gets the same permissions as one created
# with open(). It is spelled out from stat constants so that its meaning is visible.
_OPEN_DEFAULT_CREATE_MODE = (
    stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH
)


def _resolve_untrusted_identity(  # pragma: posix-only
    os_user: Optional[str], os_group: Optional[str]
) -> Tuple[Optional[int], Set[int], bool]:
    """
    Resolve the job user's uid and group ids.

    Returns ``(uid, gids, complete)``. ``complete`` is False when a supplied user or
    group could not be resolved, or when group membership could not be enumerated.
    Callers use it to fail closed before following a symbolic link: without a complete
    identity, a directory's writability cannot be determined.
    """
    uid: Optional[int] = None
    gids: Set[int] = set()
    if sys.platform == "win32":
        # Windows has no POSIX identity; report it incomplete so callers fail closed.
        return uid, gids, False
    complete = True

    if os_user:
        try:
            import pwd

            pw_entry = pwd.getpwnam(os_user)
            uid = pw_entry.pw_uid
            try:
                gids.update(os.getgrouplist(os_user, pw_entry.pw_gid))
            except OSError:
                # The primary group is still known, but supplementary groups are not.
                gids.add(pw_entry.pw_gid)
                complete = False
        except (ImportError, KeyError):
            complete = False

    if os_group:
        try:
            import grp

            gids.add(grp.getgrnam(os_group).gr_gid)
        except (ImportError, KeyError):
            complete = False

    return uid, gids, complete


def _should_enforce_untrusted_paths(
    uid: Optional[int], identity_complete: bool = True
) -> bool:  # pragma: posix-only
    """
    Whether the current process has a privilege boundary against the job user.

    When the agent and the job run as the same user there is no privilege boundary to
    protect, and preserving the user's own symlink layout matters more than rejecting
    it. A root agent with a distinct job user (the SMF case) must enforce the check.
    An identity that could not be resolved is treated as a boundary: the caller cannot
    prove that a directory is outside the job user's control.
    """
    if not identity_complete or sys.platform == "win32":
        return True
    euid = os.geteuid()
    if euid == 0:
        return uid != 0
    if uid is None:
        return False
    return euid != uid


def _has_privilege_boundary(os_user: Optional[str], os_group: Optional[str]) -> bool:
    """
    Whether this process must guard its file writes against the job user.

    True on POSIX when the process runs as root, or as a user other than ``os_user``,
    or when ``os_user``/``os_group`` cannot be resolved. A process that runs as the job
    user, such as the CLI or the worker agent's job-user download step, has nothing to
    protect from it and keeps the path-based file operations.
    """
    if sys.platform == "win32":
        return False
    uid, _, identity_complete = _resolve_untrusted_identity(os_user, os_group)
    return _should_enforce_untrusted_paths(uid, identity_complete)


def _has_posix_acl(fd: int) -> bool:  # pragma: posix-only
    """Whether ``fd`` has a POSIX access ACL, which can grant write beyond the mode bits."""
    getxattr = getattr(os, "getxattr", None)
    if getxattr is None:
        return False
    try:
        getxattr(fd, "system.posix_acl_access")
        return True
    except OSError:
        return False


def _is_untrusted_writable(  # pragma: posix-only
    stat_result: os.stat_result,
    uid: Optional[int],
    gids: Set[int],
    fd: Optional[int] = None,
    entry_stat: Optional[os.stat_result] = None,
) -> bool:
    """
    True if the job user can replace entries in this directory.

    A job-owned directory is untrusted even when its write bits are clear: the owner
    can chmod it and then write to it. A POSIX access ACL can grant the job user write
    access that the mode bits do not show, so any such ACL makes the directory
    untrusted. In a sticky world-writable directory (for example /tmp), a root-owned
    entry cannot be replaced by the job user, so ``entry_stat`` is consulted.
    """
    mode = stat_result.st_mode
    if uid is not None and stat_result.st_uid == uid:
        return True
    job_can_write = bool(
        (stat_result.st_gid in gids and mode & stat.S_IWGRP)
        or mode & stat.S_IWOTH
        or (fd is not None and _has_posix_acl(fd))
    )
    if not job_can_write:
        return False
    if mode & stat.S_ISVTX and entry_stat is not None:
        # In a sticky directory only the entry's owner (or the directory's owner,
        # handled above) can rename or unlink it.
        return uid is None or entry_stat.st_uid == uid
    return True


def _is_root_trusted_directory(fd: int) -> bool:  # pragma: posix-only
    """
    Whether the directory open at ``fd`` is one only root can change.

    Used when the agent runs as root and no job identity was supplied: without a uid
    the walker cannot tell which writable directories belong to the job, so it trusts
    a directory only if root owns it, no group or other write bit is set, and no POSIX
    access ACL could grant write access beyond the mode bits.
    """
    dir_stat = os.fstat(fd)
    return (
        dir_stat.st_uid == 0
        and not dir_stat.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        and not _has_posix_acl(fd)
    )


def _check_symlink_parent_is_trusted(  # pragma: posix-only
    parent_fd: int,
    uid: Optional[int],
    gids: Set[int],
    identity_complete: bool,
    entry_stat: Optional[os.stat_result],
    description: str,
) -> None:
    """
    Raise PathOutsideDirectoryError unless a symbolic link (or a link target
    component) in the directory open at ``parent_fd`` may be followed.

    - A supplied identity that could not be resolved fails closed.
    - No identity at all (root agent, uid None): only a root-owned directory with no
      group/other write bit and no POSIX ACL is trusted.
    - A resolved identity: the directory must not be writable by the job user.
    """
    if not identity_complete:
        raise PathOutsideDirectoryError(
            f"Refusing to follow {description} because the job user identity could not be resolved."
        )
    if uid is None:
        if not _is_root_trusted_directory(parent_fd):
            raise PathOutsideDirectoryError(
                f"Refusing to follow {description}: no job user identity was given and "
                "the containing directory is not owned and writable only by root."
            )
        return
    if _is_untrusted_writable(os.fstat(parent_fd), uid, gids, parent_fd, entry_stat=entry_stat):
        raise PathOutsideDirectoryError(
            f"Refusing to follow {description} in a job-writable directory."
        )


def _reject_parent_references(path_str: str) -> None:  # pragma: posix-only
    """
    Refuse a path with a ``..`` component.

    os.path.abspath collapses ``..`` textually, but the kernel resolves it after
    following any symbolic link before it. A containment check that resolves links
    and a walk that collapses ``..`` first can therefore disagree, so a write target
    must not contain ``..`` at all.
    """
    separators = [os.sep] + ([os.altsep] if os.altsep else [])
    components = [path_str]
    for separator in separators:
        components = [part for component in components for part in component.split(separator)]
    if ".." in components:
        raise PathOutsideDirectoryError(f"The path must not contain a '..' component: {path_str}")


_MAX_SYMLINK_FOLLOWS = 40


def _directory_path_for_fd(fd: int, fallback: str) -> str:  # pragma: posix-only
    """
    Best-effort canonical path of an open directory descriptor.

    Used to resolve a relative symbolic-link target against the directory that actually
    contains the link. On Linux, ``/proc/self/fd`` names the directory that was actually
    opened. ``/proc`` is not available on macOS (where, for example, /tmp is a relative
    link to private/tmp), so the tracked path is canonicalized instead. The tracked path
    contains only components the walker already accepted, so resolving it follows the
    same trusted links.
    """
    try:
        proc_path = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        proc_path = ""
    if os.path.isabs(proc_path) and not proc_path.endswith(" (deleted)"):
        return proc_path
    return os.path.realpath(fallback)


def _open_symlink_target_directory(  # pragma: posix-only
    target_path: str,
    uid: Optional[int],
    gids: Set[int],
    enforce_untrusted_paths: bool,
    identity_complete: bool,
    symlink_depth: int,
) -> int:
    """
    Open a symbolic link's target directory, validating every target component.

    A trusted link can live in a root-owned directory while its target is in a
    job-writable directory, where the job user can replace it. The target is therefore
    walked component by component, and every component must be in a directory the job
    user cannot write. Links inside the target are validated by the same rule.
    """
    if symlink_depth >= _MAX_SYMLINK_FOLLOWS:
        raise PathOutsideDirectoryError(
            "Refusing to follow a symbolic link with too many nested links."
        )

    absolute_path = os.path.abspath(target_path)
    path_parts = Path(absolute_path).parts
    current_path = path_parts[0]
    current_fd = os.open(
        current_path,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        for component in path_parts[1:]:
            if enforce_untrusted_paths:
                try:
                    component_stat: Optional[os.stat_result] = os.stat(
                        component, dir_fd=current_fd, follow_symlinks=False
                    )
                except OSError:
                    component_stat = None
                _check_symlink_parent_is_trusted(
                    current_fd,
                    uid,
                    gids,
                    identity_complete,
                    component_stat,
                    f"a symbolic link whose target passes through {current_path}",
                )
            next_fd, _ = _open_dir_component(
                current_fd,
                component,
                uid,
                gids,
                enforce_untrusted_paths,
                create=False,
                parent_path=current_path,
                identity_complete=identity_complete,
                symlink_depth=symlink_depth + 1,
            )
            previous_fd = current_fd
            current_fd = next_fd
            current_path = os.path.join(current_path, component)
            os.close(previous_fd)
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _open_dir_component(  # pragma: posix-only
    parent_fd: int,
    component: str,
    uid: Optional[int],
    gids: Set[int],
    enforce_untrusted_paths: bool,
    create: bool,
    parent_path: str = "/",
    identity_complete: bool = True,
    symlink_depth: int = 0,
) -> Tuple[int, bool]:
    """
    Open one directory component below ``parent_fd`` without following an
    untrusted symbolic link. Returns (fd, created).

    A symbolic link is followed only when the directory containing it is not
    writable by the job user, and every component of the link target is in a
    directory the job user cannot write. This allows stable operating-system links
    such as /tmp -> private/tmp while rejecting links planted in a job-writable
    session directory and trusted links whose target the job can replace.
    """
    created = False
    open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    directory_flag = getattr(os, "O_DIRECTORY", 0)
    open_flags |= directory_flag

    if not no_follow:
        # No O_NOFOLLOW on this platform: inspect the final component first. This is
        # best-effort; supported worker platforms provide O_NOFOLLOW.
        try:
            lst = os.stat(component, dir_fd=parent_fd, follow_symlinks=False)
        except OSError:
            lst = None
        if lst is not None and stat.S_ISLNK(lst.st_mode):
            if enforce_untrusted_paths:
                _check_symlink_parent_is_trusted(
                    parent_fd,
                    uid,
                    gids,
                    identity_complete,
                    lst,
                    f"symbolic link '{component}'",
                )
            target = os.readlink(component, dir_fd=parent_fd)
            if not os.path.isabs(target):
                target = os.path.join(_directory_path_for_fd(parent_fd, parent_path), target)
            return (
                _open_symlink_target_directory(
                    target,
                    uid,
                    gids,
                    enforce_untrusted_paths,
                    identity_complete,
                    symlink_depth,
                ),
                created,
            )

    while True:
        try:
            fd = os.open(component, open_flags | no_follow, dir_fd=parent_fd)
            if not directory_flag and not stat.S_ISDIR(os.fstat(fd).st_mode):
                os.close(fd)
                raise NotADirectoryError(component)
            return fd, created
        except OSError as e:
            if create and e.errno == errno.ENOENT:
                try:
                    os.mkdir(component, dir_fd=parent_fd)
                    created = True
                    continue
                except FileExistsError:
                    continue
            if e.errno not in (errno.ELOOP, errno.ENOTDIR):
                raise

            # O_NOFOLLOW refused a symbolic link, or O_DIRECTORY found a non-directory.
            # Distinguish the two; a symlink may be followed only in a directory the
            # job user cannot write, and its target must be equally trusted.
            try:
                lst = os.stat(component, dir_fd=parent_fd, follow_symlinks=False)
            except OSError:
                raise e
            if not stat.S_ISLNK(lst.st_mode):
                raise
            if enforce_untrusted_paths:
                try:
                    _check_symlink_parent_is_trusted(
                        parent_fd,
                        uid,
                        gids,
                        identity_complete,
                        lst,
                        f"symbolic link '{component}'",
                    )
                except PathOutsideDirectoryError as refusal:
                    raise refusal from e
            target = os.readlink(component, dir_fd=parent_fd)
            if not os.path.isabs(target):
                target = os.path.join(_directory_path_for_fd(parent_fd, parent_path), target)
            fd = _open_symlink_target_directory(
                target,
                uid,
                gids,
                enforce_untrusted_paths,
                identity_complete,
                symlink_depth,
            )
            return fd, created


def _open_directory_no_untrusted_symlinks(  # pragma: posix-only
    path_str: str,
    os_user: Optional[str],
    os_group: Optional[str],
    create: bool = False,
) -> Tuple[int, bool]:
    """
    Open a directory, refusing symbolic links the job user could have planted.

    Every component is opened relative to the previous directory descriptor with
    O_NOFOLLOW. A symlink is followed only if its containing directory is not
    writable by the job user/group, and its target is validated by the same rule.
    This anchors the permission pass at the directory itself rather than at a path an
    attacker can redirect. A root agent given no job identity follows a link only in
    a directory that root owns and that no group, other, or ACL entry can write.

    A path with a ``..`` component is refused with PathOutsideDirectoryError: the
    walk would collapse it textually, while the kernel applies it after following a
    link, so the two could name different directories.

    Returns (fd, created). The caller owns the descriptor.
    """
    path_text = os.fspath(path_str)
    _reject_parent_references(path_text)
    absolute_path = os.path.abspath(path_text)
    path_parts = Path(absolute_path).parts
    uid, gids, identity_complete = _resolve_untrusted_identity(os_user, os_group)
    enforce = _should_enforce_untrusted_paths(uid, identity_complete)

    current_path = path_parts[0]
    current_fd = os.open(
        current_path,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    created = False
    try:
        for index, component in enumerate(path_parts[1:]):
            next_fd, component_created = _open_dir_component(
                current_fd,
                component,
                uid,
                gids,
                enforce,
                create,
                parent_path=current_path,
                identity_complete=identity_complete,
            )
            previous_fd = current_fd
            current_fd = next_fd
            current_path = os.path.join(current_path, component)
            if index == len(path_parts) - 2:
                created = component_created
            os.close(previous_fd)
        return current_fd, created
    except BaseException:
        os.close(current_fd)
        raise


def _set_fs_group_for_posix(  # pragma: posix-only
    file_paths: List[str],
    local_root: str,
    fs_permission_settings: PosixFileSystemPermissionSettings,
) -> None:
    if sys.platform == "win32":
        raise EnvironmentError("This function can only be executed on POSIX systems.")

    os_group = fs_permission_settings.os_group
    dir_mode = fs_permission_settings.dir_mode
    file_mode = fs_permission_settings.file_mode
    gid = _resolve_gid_for_group(os_group)

    # The asset root is opened as a directory with the same no-untrusted-symlink
    # discipline as the paths below it. Its parent is job-writable in the worker's
    # session directory, so a plain open could be redirected to an outside directory.
    root_fd, _ = _open_directory_no_untrusted_symlinks(
        local_root, fs_permission_settings.os_user, os_group
    )
    root_real_path = Path(os.path.realpath(local_root))
    try:
        # A set of unique directory paths (relative to the canonical root, as
        # component tuples) whose group ownership and permissions will be changed.
        dir_rel_parts_to_change: Set[Tuple[str, ...]] = set()

        # 1. Set group ownership and permissions for each file.
        for file_path_str in file_paths:
            # The file path must be relative to the root path (ie. local_root).
            if not _is_relative_to(file_path_str, local_root):
                raise PathOutsideDirectoryError(
                    f"The provided path '{file_path_str}' is not under the root directory: {local_root}"
                )

            try:
                relative_path = Path(os.path.realpath(file_path_str)).relative_to(root_real_path)
            except ValueError as e:
                raise PathOutsideDirectoryError(
                    f"The provided path '{file_path_str}' resolves outside the root "
                    f"directory: {local_root}"
                ) from e
            _change_permission_for_posix_no_follow(
                root_fd, relative_path.parts, gid, file_mode, is_dir=False
            )

            # Collect the parent directories of each file (relative to the canonical
            # root) whose group ownership and permissions will be changed in pass 2.
            # PurePath('.').parts is (), i.e. the root itself.
            for parent in relative_path.parents:
                dir_rel_parts_to_change.add(parent.parts)

        # 2. Set group ownership and permissions for the directories, from root down.
        for dir_rel_parts in dir_rel_parts_to_change:
            _change_permission_for_posix_no_follow(
                root_fd, dir_rel_parts, gid, dir_mode, is_dir=True
            )
    finally:
        os.close(root_fd)


def _set_fs_permission_for_windows(
    file_paths: List[str],
    local_root: str,
    fs_permission_settings: WindowsFileSystemPermissionSettings,
) -> None:
    os_user = fs_permission_settings.os_user
    dir_mode = fs_permission_settings.dir_mode
    file_mode = fs_permission_settings.file_mode

    # A set that stores the unique directory paths where permissions need to be changed.
    dir_paths_to_change_fs_group: Set[Path] = set()

    # 1. Set permissions for each file.
    for file_path_str in file_paths:
        # The file path must be relative to the root path (ie. local_root).
        if not _is_relative_to(file_path_str, local_root):
            raise PathOutsideDirectoryError(
                f"The provided path '{file_path_str}' is not under the root directory: {local_root}"
            )

        # Prefixed rather than trusting the caller to have done it: the paths from
        # _download_files_parallel arrive prefixed, but _set_fs_group is also called with
        # plain paths (download.py:1215,1223,1228). The helper is idempotent, so this is a
        # no-op for the already-prefixed ones. The unprefixed string is kept for the
        # containment check and error message above, which are string comparisons.
        _change_permission_for_windows(
            str(_get_long_path_compatible_path(file_path_str)), os_user, file_mode
        )

        # Add the parent directories of each file to the set of directories whose
        # permissions will be changed.
        path_components = (
            _normalize_windows_path(file_path_str)
            .relative_to(_normalize_windows_path(local_root))
            .parents
        )
        for path_component in path_components:
            path_to_change = Path(local_root).joinpath(path_component)
            dir_paths_to_change_fs_group.add(path_to_change)

    # 2. Set permissions for the directories in the path starting from root.
    for dir_path in dir_paths_to_change_fs_group:
        # Prefixed for the same reason the file paths in pass 1 arrive prefixed:
        # GetFileSecurity/SetFileSecurity go through the Win32 normalization that the
        # \\?\ prefix exists to bypass. These paths are rebuilt from the *unprefixed*
        # local_root, so without this the deeper directories under a >MAX_PATH download
        # root exceed the limit and the win32 call fails as an AssetSyncError.
        _change_permission_for_windows(
            str(_get_long_path_compatible_path(dir_path)), os_user, dir_mode
        )


def _resolve_gid_for_group(os_group: str) -> int:  # pragma: posix-only
    """Resolve a POSIX group name to its gid. Raises AssetSyncError if it does not exist."""
    if sys.platform == "win32":
        raise EnvironmentError("This function can only be executed on POSIX systems.")

    import grp

    try:
        return grp.getgrnam(os_group).gr_gid
    except KeyError as e:
        raise AssetSyncError(
            f"Cannot set file-system group: group '{os_group}' does not exist on this system."
        ) from e


def _change_permission_for_posix_no_follow(  # pragma: posix-only
    root_fd: int,
    relative_parts: Tuple[str, ...],
    gid: int,
    mode: int,
    is_dir: bool,
) -> None:
    """
    Add group ownership (``gid``) and the additive ``mode`` to ``<root_fd>/<relative_parts>``,
    without ever traversing a symbolic link below the root.

    Each path component is opened with ``O_NOFOLLOW`` relative to the previous directory's
    descriptor (an ``openat`` walk), and the ownership/permission change is applied to the
    resulting descriptor with ``fchown``/``fchmod``. Because O_NOFOLLOW guards the component
    being opened, doing it per component guarantees no symlink anywhere in the chain below
    the trusted root is followed, even under a concurrent swap. This closes the TOCTOU race
    in the permission pass (P580777783) and mirrors the O_NOFOLLOW discipline already used by
    ``upload._open_non_symlink_file_binary``.

    Only the current component's descriptor is retained; each parent is closed after its
    child is opened. The caller-owned ``root_fd`` is never closed.

    A target may be a regular file or a directory. VFS setup passes its cache, manifest,
    and log directories through the file pass (file_mode) before the directory pass
    (dir_mode), so a directory is a valid target for either pass. FIFOs, sockets, devices,
    symbolic links, and hard-linked regular files are rejected.

    Raises:
        PathOutsideDirectoryError: if any component below the root is a symbolic link, an
            intermediate component is not a directory, or the target is not a regular
            single-link file or a directory.
    """
    if sys.platform == "win32":
        raise EnvironmentError("This function can only be executed on POSIX systems.")

    current_fd = root_fd
    current_fd_owned = False
    try:
        target_is_dir = is_dir or len(relative_parts) == 0
        for index, component in enumerate(relative_parts):
            is_last = index == len(relative_parts) - 1
            open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
            if not is_last or target_is_dir:
                # Intermediate components must be real directories; a directory target
                # is opened as one. O_DIRECTORY turns "this is a non-directory" into ENOTDIR.
                open_flags |= getattr(os, "O_DIRECTORY", 0)
            else:
                # Do not block on a FIFO swapped in for a downloaded file or directory.
                open_flags |= getattr(os, "O_NONBLOCK", 0)
            try:
                next_fd = os.open(component, open_flags, dir_fd=current_fd)
            except OSError as e:
                # ELOOP: the component is a symlink and O_NOFOLLOW refused it.
                # ENOTDIR: an intermediate component is not a directory (e.g. a symlink to
                # a file, or a file swapped in).
                # ENXIO: the path is a socket or another non-regular file.
                if e.errno in (errno.ELOOP, errno.ENOTDIR, getattr(errno, "ENXIO", -1)):
                    raise PathOutsideDirectoryError(
                        "Refusing to change permissions through a symbolic link or "
                        f"non-regular component '{component}' below the asset root; the "
                        "path is no longer contained within the asset directory."
                    ) from e
                raise
            if current_fd_owned:
                # Keep only the current descriptor; never close the caller's root fd.
                fd_to_close = current_fd
            else:
                fd_to_close = None
            current_fd = next_fd
            current_fd_owned = True
            if fd_to_close is not None:
                os.close(fd_to_close)

        # Verify the opened object is the kind of file the permission pass is meant to
        # change. O_NONBLOCK keeps a FIFO from blocking the root pass; fstat rejects it
        # (and sockets/device nodes) before any ownership or mode change.
        target_stat = os.fstat(current_fd)
        if target_is_dir:
            if not stat.S_ISDIR(target_stat.st_mode):
                raise PathOutsideDirectoryError(
                    "The path below the asset root is not a directory as expected."
                )
        elif stat.S_ISDIR(target_stat.st_mode):
            # VFS setup passes its cache/manifest/log directories through the file
            # pass first. They are valid targets; the directory pass applies dir_mode.
            pass
        elif not stat.S_ISREG(target_stat.st_mode):
            raise PathOutsideDirectoryError(
                "The path below the asset root is neither a regular file nor a directory."
            )
        elif target_stat.st_nlink > 1:
            # A hard link inside the tree can refer to an inode outside it.
            raise PathOutsideDirectoryError(
                "The file below the asset root has multiple hard links and cannot "
                "be safely permissioned."
            )

        # current_fd is the target (root_fd itself when relative_parts is empty).
        os.fchown(current_fd, -1, gid)
        os.fchmod(current_fd, os.fstat(current_fd).st_mode | mode)
    finally:
        if current_fd_owned:
            os.close(current_fd)


def _change_permission_for_windows(
    path: str,
    os_user: str,
    mode: WindowsPermissionEnum,
) -> None:
    if sys.platform != "win32":
        raise EnvironmentError("This function can only be executed on Windows systems.")

    import win32security

    try:
        con_mode = _get_ntsecuritycon_mode(mode)
        # Lookup the user's SID (Security Identifier)
        user_sid = win32security.LookupAccountName(None, os_user)[0]
        # Get existing DACL (Discretionary Access Control List). If dacl is none, create a new one.
        sd = win32security.GetFileSecurity(path, win32security.DACL_SECURITY_INFORMATION)
        dacl = sd.GetSecurityDescriptorDacl()
        if dacl is None:
            dacl = win32security.ACL()
        # Add new ACE (Access Control Entry)
        dacl.AddAccessAllowedAce(win32security.ACL_REVISION, con_mode, user_sid)
        # Set the modified DACL to the security descriptor
        sd.SetSecurityDescriptorDacl(1, dacl, 0)
        win32security.SetFileSecurity(path, win32security.DACL_SECURITY_INFORMATION, sd)
    except win32security.error as e:
        raise AssetSyncError(
            f"Failed to set permissions for file or directory ({path}): {e}"
        ) from e


def _get_ntsecuritycon_mode(mode: WindowsPermissionEnum) -> int:
    """
    Get the NTSecurityCon mode for a WindowsPermissionEnum.
    """
    if sys.platform != "win32":
        raise EnvironmentError("This function can only be executed on Windows systems.")

    import ntsecuritycon as con

    permission_mapping = {
        WindowsPermissionEnum.READ.value: con.FILE_GENERIC_READ,
        WindowsPermissionEnum.WRITE.value: con.FILE_GENERIC_WRITE,
        WindowsPermissionEnum.EXECUTE.value: con.FILE_GENERIC_EXECUTE,
        WindowsPermissionEnum.READ_WRITE.value: con.FILE_GENERIC_READ | con.FILE_GENERIC_WRITE,
        WindowsPermissionEnum.FULL_CONTROL.value: con.FILE_ALL_ACCESS,
    }
    return permission_mapping[mode.value]

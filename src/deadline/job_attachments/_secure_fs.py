# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Descriptor-relative file operations that do not follow untrusted symbolic links.

The worker agent runs some job attachments file operations with more privilege than the
job user, for example as root in a session directory the job user can write. A path the
job user can change must not redirect those operations, so the functions here open each
path component relative to the previous directory descriptor with O_NOFOLLOW and act on
the descriptors they opened. Everything in this module is POSIX-only.

Known limit: opening a directory on a FUSE mount whose server has stopped blocks. A job
user who can mount FUSE file systems with ``allow_other`` in the session directory can
therefore stall these operations, as it could stall the path-based ones before them.
"""

import errno
import logging
import os
import secrets
import stat
import sys
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Callable, DefaultDict, Optional, Set, Tuple

from ._utils import _get_long_path_compatible_path
from .exceptions import PathOutsideDirectoryError
from .models import FileConflictResolution

_download_logger = logging.getLogger("deadline.job_attachments.download")

# Flags for every open of a name the job user may control: never follow a link at the
# name, never block on a FIFO, and never leak the descriptor to a child process. The
# getattr defaults only let the module import on Windows, where nothing here is called.
_NO_FOLLOW_OPEN_FLAGS = (
    getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
)


# The mode open() passes when it creates a file (0o666). The process umask narrows it,
# so a file created with os.open and this mode gets the same permissions as one created
# with open(). It is spelled out from stat constants so that its meaning is visible.
_OPEN_DEFAULT_CREATE_MODE = (
    stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH
)


def _resolve_untrusted_identity(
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


def _should_enforce_untrusted_paths(uid: Optional[int], identity_complete: bool = True) -> bool:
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


def _has_posix_acl(fd: int) -> bool:
    """
    Whether ``fd`` has a POSIX access ACL, which can grant write beyond the mode bits.

    Only Linux POSIX ACLs are detected. Python on macOS has no ``os.getxattr``, so a macOS
    extended ACL is not seen, and NFSv4 ACLs on Linux are not checked either.
    """
    getxattr = getattr(os, "getxattr", None)
    if getxattr is None:
        return False
    try:
        getxattr(fd, "system.posix_acl_access")
        return True
    except OSError:
        return False


def _is_untrusted_writable(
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


def _is_root_trusted_directory(fd: int) -> bool:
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


def _check_symlink_parent_is_trusted(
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


def _reject_parent_references(path_str: str) -> None:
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


def _directory_path_for_fd(fd: int, fallback: str) -> str:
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


def _open_symlink_target_directory(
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

    if not os.path.isabs(target_path):
        raise PathOutsideDirectoryError(f"A symbolic link target is not absolute: {target_path}")
    # Path.parts keeps ".." components. The kernel applies ".." to the directory a link
    # led to, not to the link's own path, so it is followed below from the directory
    # actually reached rather than collapsed textually.
    path_parts = Path(target_path).parts
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    current_path = path_parts[0]
    current_fd = os.open(current_path, directory_flags)
    try:
        for component in path_parts[1:]:
            if component == os.pardir:
                # ".." names the real parent and cannot be replaced, so there is no
                # entry to check. The components after it are checked in that parent.
                parent_path = os.path.dirname(_directory_path_for_fd(current_fd, current_path))
                parent_fd = os.open(os.pardir, directory_flags, dir_fd=current_fd)
                os.close(current_fd)
                current_fd, current_path = parent_fd, parent_path
                continue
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


def _open_dir_component(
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


def _open_directory_no_untrusted_symlinks(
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


def _resolve_gid_for_group(os_group: str) -> int:
    """
    Resolve a POSIX group name to its gid. Raises LookupError, with the message
    ``shutil.chown`` uses, if the group does not exist.
    """
    if sys.platform == "win32":
        raise EnvironmentError("This function can only be executed on POSIX systems.")

    import grp

    try:
        return grp.getgrnam(os_group).gr_gid
    except KeyError as e:
        raise LookupError(f"no such group: {os_group!r}") from e


def _change_permission_for_posix_no_follow(
    root_fd: int,
    relative_parts: Tuple[str, ...],
    gid: int,
    mode: int,
    is_dir: bool,
    refuse_hard_links: bool = True,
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
    and symbolic links are rejected, and so are hard-linked regular files unless
    ``refuse_hard_links`` is False.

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
        elif refuse_hard_links and target_stat.st_nlink > 1:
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


def _open_child_directory_no_follow(dir_fd: int, name: str, create: bool) -> int:
    """
    Open the directory ``name`` below ``dir_fd`` and return its descriptor, creating it
    when ``create`` is set and it is missing. A symbolic link or any other non-directory
    at the name is refused with PathOutsideDirectoryError, whoever owns the directory.
    """
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NO_FOLLOW_OPEN_FLAGS
    while True:
        try:
            return os.open(name, flags, dir_fd=dir_fd)
        except FileNotFoundError:
            if not create:
                raise
            try:
                os.mkdir(name, dir_fd=dir_fd)
            except FileExistsError:
                # Created by someone else since the open; open it again.
                pass
        except OSError as e:
            if e.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PathOutsideDirectoryError(
                    f"Refusing to use '{name}': it is a symbolic link or not a directory."
                ) from e
            raise


def _replace_file_in_subdirectory(base_dir: str, subdirectory: str, name: str, text: str) -> Path:
    """
    Create or replace ``<base_dir>/<subdirectory>/<name>`` with ``text`` and return its
    path. Neither ``subdirectory`` nor ``name`` is ever followed as a symbolic link.

    The worker agent writes local input manifests this way into the session directory,
    which the job user can write. It may run as root or as an agent user other than the
    job user, and it passes no job identity, so the entries below ``base_dir`` are never
    trusted:

    - ``base_dir`` is opened, and created where missing, with the no-untrusted-symlink
      walk. As root, a link on that path is followed only in a directory with owner
      uid 0 that no group, other or ACL entry can write. A non-root caller follows its
      own links there.
    - ``subdirectory`` is opened with O_NOFOLLOW, and created where missing. A link at
      that name is refused.
    - The text goes to a new temporary entry created with O_EXCL and O_NOFOLLOW, in text
      mode with the mode ``open()`` uses, and the entry is renamed over ``name``. Rename
      replaces the directory entry, so a symbolic link or hard link at ``name`` is
      replaced and its target is not written.

    If the job user swaps the temporary entry before the rename, ``name`` refers to an
    entry the job user created, which it could already have put there itself.
    """
    if not _has_privilege_boundary(None, None):
        # Without a privilege boundary the textual collapse of ".." is harmless, and it
        # keeps a caller-configured directory with ".." working as it did.
        base_dir = os.path.abspath(base_dir)
    base_fd, _ = _open_directory_no_untrusted_symlinks(base_dir, None, None, create=True)
    try:
        dir_fd = _open_child_directory_no_follow(base_fd, subdirectory, create=True)
    finally:
        os.close(base_fd)
    try:
        temp_name = _new_random_name(".deadline-manifest-")
        file_fd = _create_file_exclusive_at(dir_fd, temp_name)
        try:
            with os.fdopen(file_fd, "w") as file:
                file.write(text)
            os.rename(temp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            try:
                # Unlink removes the entry itself and never follows a link.
                os.unlink(temp_name, dir_fd=dir_fd)
            except OSError:
                # Best effort: the original error is re-raised below.
                pass
            raise
    finally:
        os.close(dir_fd)
    return Path(base_dir, subdirectory, name)


_DOWNLOAD_FILE_OPEN_FLAGS = (
    os.O_WRONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


_PUBLISH_RENAME = "rename"
"""Publish by renaming the temporary entry over the final name (OVERWRITE)."""
_PUBLISH_LINK_SKIP = "link-skip"
"""Publish under an absent final name; skip if it appeared during the download."""
_PUBLISH_LINK_COPY = "link-copy"
"""Publish under a free copy name; pick the next if it was taken."""

_MAX_COPY_PUBLISH_ATTEMPTS = 100
"""How many copy names a CREATE_COPY publish tries before it gives up."""

_HARD_LINK_UNSUPPORTED_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EPERM", None),
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EMLINK", None),
    )
    if code is not None
)
"""
Errors from os.link that mean the file system has no hard links for this file. FAT32
on Linux returns EPERM, and exFAT on macOS returns ENOTSUP.
"""


def _new_random_name(prefix: str, suffix: str = "") -> str:
    """A name that no other process can predict, for a new entry in a shared directory."""
    return f"{prefix}{secrets.token_hex(8)}{suffix}"


def _new_download_temp_name() -> str:
    return _new_random_name(".deadline-download-")


def _has_stable_inode_identity(dir_fd: int, name: str, file_stat: os.stat_result) -> bool:
    """
    Whether lstat of ``name`` reports the same inode as fstat of the file just created.

    Some file systems (exFAT on macOS) report a placeholder inode number from fstat and
    the real one from lstat, so the two never match. On those, a created entry is
    matched by its type, link count, size and owner instead; see ``_stat_matches``.

    Raises PathOutsideDirectoryError when the entry is gone, or is not the empty regular
    file with one link and this process's owner that was just created: something
    replaced it, and matching by type and size would then accept the replacement.
    """
    try:
        entry_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except OSError as e:
        raise PathOutsideDirectoryError(
            f"The new entry {name} was moved or removed before it could be checked."
        ) from e
    if (entry_stat.st_dev, entry_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino):
        return True
    if not _stat_matches(entry_stat, file_stat, inode_identity=False):
        raise PathOutsideDirectoryError(f"The new entry {name} was replaced before it was used.")
    _download_logger.debug(
        f"lstat and fstat report different inodes for {name}; matching the download by "
        "type, link count, size and owner because this file system has no stable inode "
        "numbers."
    )
    return False


def _stat_matches(
    entry_stat: os.stat_result, file_stat: os.stat_result, inode_identity: bool
) -> bool:
    """
    Whether a directory entry's lstat describes the file whose fstat is ``file_stat``.

    With ``inode_identity`` the device and inode numbers must match. Without it the
    entry must be a regular file with one link, the same size and the same owner. That
    weaker test still refuses a symbolic link, a hard link to another file, a special
    file and a file the job user created, so publishing the entry cannot redirect a
    write.
    """
    if inode_identity:
        return (entry_stat.st_dev, entry_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino)
    return (
        stat.S_ISREG(entry_stat.st_mode)
        and entry_stat.st_nlink == 1
        and entry_stat.st_size == file_stat.st_size
        and entry_stat.st_uid == file_stat.st_uid
    )


def _entry_matches_open_file(dir_fd: int, name: str, file_fd: int, inode_identity: bool) -> bool:
    """Whether the directory entry ``name`` still refers to the file open at ``file_fd``."""
    try:
        entry_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        file_stat = os.fstat(file_fd)
    except OSError:
        return False
    return _stat_matches(entry_stat, file_stat, inode_identity)


class _SecureDownloadTarget:
    """
    A download destination opened relative to a securely opened parent directory.

    The parent directory is opened with the no-untrusted-symlink walk and the file is
    created relative to that descriptor with O_NOFOLLOW, so a symbolic link raced into
    the destination path cannot redirect the write (or the timestamp update) onto a
    file outside the download tree.

    Every download is written to a temporary ``.deadline-download-*`` entry in the same
    directory and published under its final name only after it succeeds, so a killed
    download never leaves a partial file under the final name:

    - OVERWRITE renames the temporary entry over the final name. Rename replaces the
      directory entry and never follows a link there.
    - SKIP and CREATE_COPY hard-link the temporary entry to the final name with
      ``linkat`` (no AT_SYMLINK_FOLLOW), which fails if the final name exists, and then
      unlink the temporary entry. The final name is never replaced. If it appeared
      while the download ran, SKIP discards the download and CREATE_COPY moves on to
      the next copy name. On a file system without hard links, an exclusive create
      reserves the final name instead and the temporary entry is renamed over it.

    The object owns the directory descriptor, the file object, and a duplicate file
    descriptor used for the timestamp update and the identity checks. ``commit`` or
    ``abort`` releases them.
    """

    def __init__(
        self,
        dir_fd: int,
        final_name: str,
        write_name: str,
        path: Path,
        file_fd: int,
        publish_mode: str = _PUBLISH_RENAME,
        next_copy_name: Optional[Callable[[], str]] = None,
    ) -> None:
        self._dir_fd = dir_fd
        self._final_name = final_name
        self._write_name = write_name
        self._publish_mode = publish_mode
        self._next_copy_name = next_copy_name
        self._hard_links_supported = True
        self._inode_identity = True
        self._reservation_stat: Optional[os.stat_result] = None
        self.path = path
        self._closed = False
        try:
            file_stat = os.fstat(file_fd)
            if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_nlink > 1:
                raise PathOutsideDirectoryError(
                    f"The download destination is not a regular, single-link file: {path}"
                )
            self._inode_identity = _has_stable_inode_identity(dir_fd, write_name, file_stat)
            # A duplicate descriptor keeps the file reachable for os.utime and the
            # identity checks even if the transfer library closes the file object.
            self._utime_fd = os.dup(file_fd)
            try:
                self.fileobj: BinaryIO = os.fdopen(file_fd, "wb")
            except BaseException:
                os.close(self._utime_fd)
                raise
        except BaseException:
            # The entry was created by this download. Remove it (only if the name still
            # refers to the file that was created) so a failed setup leaves no orphan.
            if _entry_matches_open_file(dir_fd, write_name, file_fd, self._inode_identity):
                self._unlink_quietly(dir_fd, write_name)
            try:
                os.close(file_fd)
            except OSError:
                # The descriptor is already unusable; the original error is re-raised.
                pass
            raise

    @staticmethod
    def _unlink_quietly(dir_fd: int, name: str) -> None:
        try:
            os.unlink(name, dir_fd=dir_fd)
        except OSError:
            # Cleanup is best effort: the entry may already be gone. Unlink never
            # follows a link, so a failure here cannot affect a file outside the tree.
            pass

    def reset(self) -> None:
        """Discard partial content before a retried download."""
        self.fileobj.seek(0)
        self.fileobj.truncate()

    def _release(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self.fileobj.closed:
                self.fileobj.close()
        finally:
            try:
                os.close(self._utime_fd)
            finally:
                os.close(self._dir_fd)

    def commit(self, mtime: float) -> bool:
        """
        Flush the file, set its timestamps through its descriptor, and publish it.

        Returns True when the file was published under ``self.path``. Returns False when
        a SKIP download found that the final name appeared while it ran; the download
        is then discarded and nothing under the final name changes.
        """
        try:
            if not self.fileobj.closed:
                self.fileobj.close()
            os.utime(self._utime_fd, (mtime, mtime))
            # Publish only the file this download wrote. If the job replaced the
            # temporary entry (for example with a link), do not publish its entry.
            if not self._entry_is_written_file():
                raise PathOutsideDirectoryError(
                    f"The temporary download entry was replaced before it was "
                    f"published: {self.path}"
                )
            if self._publish_mode == _PUBLISH_RENAME:
                self._keep_permissions_of_replaced_file()
                os.rename(
                    self._write_name,
                    self._final_name,
                    src_dir_fd=self._dir_fd,
                    dst_dir_fd=self._dir_fd,
                )
                published = True
            else:
                published = self._publish_without_replacing()
        except BaseException:
            self.abort()
            raise
        if not published:
            self.abort()
            return False
        self._release()
        return True

    def _keep_permissions_of_replaced_file(self) -> None:
        """
        Give the download the permission bits of the regular file it replaces.

        A path-based overwrite writes into the existing file and keeps its mode. The
        rename here replaces the file instead, so the old mode is copied to keep that
        behaviour. The set-user-ID, set-group-ID and sticky bits are not copied, and
        neither is the owner: the file belongs to this process, as any file it creates
        does. Other hard links to the old file keep the old content.
        """
        if sys.platform == "win32":
            raise EnvironmentError("This function can only be executed on POSIX systems.")
        try:
            old_stat = os.stat(self._final_name, dir_fd=self._dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        if stat.S_ISREG(old_stat.st_mode):
            os.fchmod(self._utime_fd, stat.S_IMODE(old_stat.st_mode) & 0o777)

    def _claim_final_name(self) -> None:
        """
        Make the final name refer to the download, failing with FileExistsError if any
        entry already has it. A hard link does it in one step. Without hard links, an
        exclusive create reserves the name and never follows a link there.
        """
        if self._hard_links_supported:
            os.link(
                self._write_name,
                self._final_name,
                src_dir_fd=self._dir_fd,
                dst_dir_fd=self._dir_fd,
                follow_symlinks=False,
            )
            return
        reservation_fd = _create_file_exclusive_at(self._dir_fd, self._final_name, 0o600)
        try:
            self._reservation_stat = os.fstat(reservation_fd)
        finally:
            os.close(reservation_fd)

    def _publish_without_replacing(self) -> bool:
        """Publish under a final name that no other entry had when it was claimed."""
        attempts = 0
        while True:
            try:
                self._claim_final_name()
                break
            except FileExistsError:
                if self._publish_mode == _PUBLISH_LINK_SKIP:
                    return False
                attempts += 1
                if self._next_copy_name is None or attempts >= _MAX_COPY_PUBLISH_ATTEMPTS:
                    raise
                self._final_name = self._next_copy_name()
                self.path = self.path.with_name(self._final_name)
            except OSError as e:
                if not self._hard_links_supported or e.errno not in _HARD_LINK_UNSUPPORTED_ERRNOS:
                    raise
                _download_logger.debug(
                    f"Hard links are not available next to {self.path} ({e}); reserving "
                    "the final name with an exclusive create instead."
                )
                self._hard_links_supported = False

        if not self._hard_links_supported:
            # Rename replaces the reservation's directory entry and never follows a
            # link. If the reservation was swapped meanwhile, only that entry goes.
            try:
                os.rename(
                    self._write_name,
                    self._final_name,
                    src_dir_fd=self._dir_fd,
                    dst_dir_fd=self._dir_fd,
                )
            except BaseException:
                self._remove_empty_reservation()
                raise
            return True

        try:
            os.unlink(self._write_name, dir_fd=self._dir_fd)
        except OSError as e:
            # The file is published; only the extra temporary link is left behind.
            _download_logger.warning(
                f"Could not remove the temporary download entry {self._write_name} "
                f"next to {self.path}: {e}"
            )
        return True

    def _remove_empty_reservation(self) -> None:
        """Remove the final-name reservation after a failed rename, if it is still ours."""
        if self._reservation_stat is None:
            return
        try:
            entry_stat = os.stat(self._final_name, dir_fd=self._dir_fd, follow_symlinks=False)
        except OSError:
            return
        if _stat_matches(entry_stat, self._reservation_stat, self._inode_identity):
            self._unlink_quietly(self._dir_fd, self._final_name)

    def abort(self) -> None:
        """Remove the entry this download created, if it is still the same file."""
        if self._closed:
            return
        try:
            if not self.fileobj.closed:
                self.fileobj.close()
        except OSError:
            # The file is being discarded, so a failed flush loses nothing.
            pass
        try:
            if self._entry_is_written_file():
                self._unlink_quietly(self._dir_fd, self._write_name)
        finally:
            self._release()

    def _entry_is_written_file(self) -> bool:
        """Whether the write name still refers to the file this download created."""
        return _entry_matches_open_file(
            self._dir_fd, self._write_name, self._utime_fd, self._inode_identity
        )


def _entry_exists_at(dir_fd: int, name: str) -> bool:
    """Whether any directory entry (a link included) named ``name`` is below ``dir_fd``."""
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _create_download_file_at(dir_fd: int, name: str) -> int:
    """
    Create ``name`` below ``dir_fd`` exclusively, never following a link there. The
    umask applies to the mode, as it does for the path-based download.
    """
    return os.open(
        name,
        _DOWNLOAD_FILE_OPEN_FLAGS | os.O_CREAT | os.O_EXCL,
        _OPEN_DEFAULT_CREATE_MODE,
        dir_fd=dir_fd,
    )


def _open_secure_download_target(
    local_file_path: Path,
    file_conflict_resolution: Optional[FileConflictResolution],
    collision_lock: Lock,
    collision_file_dict: DefaultDict[str, int],
    os_user: Optional[str] = None,
    os_group: Optional[str] = None,
) -> Optional[_SecureDownloadTarget]:
    """
    Open the destination of one download without following an untrusted symbolic link.

    Returns None when any entry (a link included) already has the name and
    ``file_conflict_resolution`` is SKIP. Every mode writes to a temporary entry that
    ``commit`` publishes; see ``_SecureDownloadTarget``.

    ``os_user``/``os_group`` identify the job user. When they are None and this process
    runs as root, every symbolic link in the parent path is refused, because nothing
    proves the job user cannot replace it. A same-user caller keeps its own link layout.
    """
    # abspath collapses ".." textually while the kernel applies it after following a
    # link, so a path with ".." could pass a link-resolving containment check and
    # still be written elsewhere. Callers normalize manifest paths first.
    path_text = os.fspath(local_file_path)
    _reject_parent_references(path_text)
    absolute_path = os.path.abspath(path_text)
    parent, name = os.path.split(absolute_path)
    if name in ("", ".", ".."):
        raise PathOutsideDirectoryError(f"The download path is not a file: {local_file_path}")

    try:
        dir_fd, _ = _open_directory_no_untrusted_symlinks(parent, os_user, os_group, create=True)
    except PathOutsideDirectoryError:
        raise
    except OSError as e:
        raise OSError(
            f"Failed to create download directory '{parent}': {e}. "
            "If this path was configured on a different operating system, re-run the "
            "download and choose a valid local path when prompted."
        ) from e

    publish_mode: str
    next_copy_name: Optional[Callable[[], str]] = None
    try:
        final_name = name
        if file_conflict_resolution == FileConflictResolution.SKIP:
            if _entry_exists_at(dir_fd, name):
                os.close(dir_fd)
                return None
            publish_mode = _PUBLISH_LINK_SKIP
        elif file_conflict_resolution == FileConflictResolution.OVERWRITE:
            publish_mode = _PUBLISH_RENAME
        elif file_conflict_resolution == FileConflictResolution.CREATE_COPY:
            # Same naming as _get_new_copy_file_path: "<stem> (<n>)<suffix>".
            name_path = Path(name)
            collision_key = str(local_file_path)

            def next_free_copy_name(start_with_name: bool = False) -> str:
                with collision_lock:
                    if start_with_name and not _entry_exists_at(dir_fd, name):
                        return name
                    num = collision_file_dict[collision_key]
                    while True:
                        num += 1
                        candidate = f"{name_path.stem} ({num}){name_path.suffix}"
                        if not _entry_exists_at(dir_fd, candidate):
                            break
                    collision_file_dict[collision_key] = num
                    return candidate

            final_name = next_free_copy_name(start_with_name=True)
            publish_mode = _PUBLISH_LINK_COPY
            next_copy_name = next_free_copy_name
        else:
            raise ValueError(
                f"Unknown choice for file conflict resolution: {file_conflict_resolution}"
            )
        write_name = _new_download_temp_name()
        file_fd = _create_download_file_at(dir_fd, write_name)
    except OSError as e:
        os.close(dir_fd)
        if e.errno in (errno.ELOOP, errno.ENOTDIR, getattr(errno, "ENXIO", -1)):
            raise PathOutsideDirectoryError(
                f"Refusing to write a download through a symbolic link: {local_file_path}"
            ) from e
        raise
    except BaseException:
        os.close(dir_fd)
        raise

    final_path = _get_long_path_compatible_path(local_file_path.parent.joinpath(final_name))
    try:
        return _SecureDownloadTarget(
            dir_fd, final_name, write_name, final_path, file_fd, publish_mode, next_copy_name
        )
    except BaseException:
        os.close(dir_fd)
        raise


def _open_regular_file_at(
    dir_fd: int,
    name: str,
    flags: int,
    description: str,
    mode: int = 0o600,
) -> Tuple[int, os.stat_result]:
    """
    Open ``name`` below ``dir_fd`` without following a link at the name or blocking on a
    FIFO, and return the descriptor with its fstat.

    Anything but a regular file with one link is refused with PathOutsideDirectoryError:
    a hard link can alias a file outside the directory. ``mode`` applies only when
    ``flags`` contains O_CREAT. The caller owns the returned descriptor.
    """
    fd = os.open(name, flags | _NO_FOLLOW_OPEN_FLAGS, mode, dir_fd=dir_fd)
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_nlink > 1:
            raise PathOutsideDirectoryError(
                f"{description} is not a regular file with a single link: {name}"
            )
    except BaseException:
        os.close(fd)
        raise
    return fd, file_stat


def _create_file_exclusive_at(dir_fd: int, name: str, mode: int = _OPEN_DEFAULT_CREATE_MODE) -> int:
    """
    Create ``name`` below ``dir_fd`` for writing and return its descriptor. Fails with
    FileExistsError if any entry, a symbolic link included, already has the name, so a
    planted link is never followed.
    """
    return os.open(
        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_FOLLOW_OPEN_FLAGS, mode, dir_fd=dir_fd
    )


def _ensure_directory_no_untrusted_symlinks(
    path: str,
    os_user: Optional[str],
    os_group: Optional[str],
    mode_if_created: Optional[int] = None,
) -> bool:
    """
    Create the directory ``path`` and any missing parents with the no-untrusted-symlink
    walk, and return whether the last component was created. ``mode_if_created`` is set
    on a newly created directory through its descriptor.
    """
    if sys.platform == "win32":
        raise EnvironmentError("This function can only be executed on POSIX systems.")
    dir_fd, created = _open_directory_no_untrusted_symlinks(path, os_user, os_group, create=True)
    try:
        if created and mode_if_created is not None:
            os.fchmod(dir_fd, mode_if_created)
    finally:
        os.close(dir_fd)
    return created


def _set_group_and_mode_at(dir_fd: int, name: str, gid: int, mode: int, description: str) -> None:
    """
    Set the group and the mode of the regular file ``name`` below ``dir_fd`` through its
    descriptor, refusing a link, a special file or a hard-linked file.
    """
    if sys.platform == "win32":
        raise EnvironmentError("This function can only be executed on POSIX systems.")
    fd, _ = _open_regular_file_at(dir_fd, name, os.O_RDONLY, description)
    try:
        os.fchown(fd, -1, gid)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)

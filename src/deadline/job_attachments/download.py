# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Functions for downloading output from the Job Attachment CAS."""

from __future__ import annotations

import concurrent.futures
import errno
from abc import ABC
import json
import os
import posixpath
import re
import secrets
import stat
import time
from collections import defaultdict
from copy import copy
from datetime import datetime
from dataclasses import replace
from fnmatch import fnmatch
from itertools import chain
from logging import Logger, LoggerAdapter, getLogger
from pathlib import Path
from typing import Any, BinaryIO, Callable, DefaultDict, List, Optional, Tuple, Union

import boto3
from boto3.s3.transfer import ProgressCallbackInvoker
from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError

from .asset_manifests.base_manifest import (
    BaseAssetManifest,
    BaseManifestPath as RelativeFilePath,
)
from .asset_manifests.hash_algorithms import HashAlgorithm
from .asset_manifests.decode import decode_manifest
from .exceptions import (
    COMMON_ERROR_GUIDANCE_FOR_S3,
    AssetSyncError,
    AssetSyncCancelledError,
    JobAttachmentS3BotoCoreError,
    JobAttachmentsS3ClientError,
    PathOutsideDirectoryError,
    JobAttachmentsError,
    MissingAssetRootError,
    VFSFailedToMountError,
)
from .vfs import (
    VFSProcessManager,
    VFS_CACHE_REL_PATH_IN_SESSION,
    VFS_MANIFEST_FOLDER_IN_SESSION,
    VFS_LOGS_FOLDER_IN_SESSION,
    VFS_MANIFEST_FOLDER_PERMISSIONS,
)

from .models import (
    Attachments,
    FileConflictResolution,
    JobAttachmentS3Settings,
    ManifestPathGroup,
)
from .progress_tracker import (
    DownloadSummaryStatistics,
    ProgressReportMetadata,
    ProgressStatus,
    ProgressTracker,
)
from ._aws.aws_clients import (
    get_s3_client,
    get_s3_transfer_manager,
)
from .os_file_permission import (
    FileSystemPermissionSettings,
    PosixFileSystemPermissionSettings,
    WindowsFileSystemPermissionSettings,
    _OPEN_DEFAULT_CREATE_MODE,
    _has_privilege_boundary,
    _open_directory_no_untrusted_symlinks,
    _reject_parent_references,
    _set_fs_group_for_posix,
    _set_fs_permission_for_windows,
)
from ._utils import (
    _get_long_path_compatible_path,
    _is_relative_to,
)
from threading import Lock

download_logger = getLogger("deadline.job_attachments.download")

S3_DOWNLOAD_MAX_CONCURRENCY = 10
WINDOWS_MAX_PATH_LENGTH = 260
TEMP_DOWNLOAD_ADDED_CHARS_LENGTH = 9


def get_manifest_from_s3(
    manifest_key: str, s3_bucket: str, session: Optional[boto3.Session] = None
) -> BaseAssetManifest:
    _, manifest = get_asset_root_and_manifest_from_s3(manifest_key, s3_bucket, session)
    return manifest


def get_asset_root_and_manifest_from_s3(
    manifest_key: str, s3_bucket: str, session: Optional[boto3.Session] = None
) -> Tuple[Optional[str], BaseAssetManifest]:
    asset_root, _, asset_manifest = _get_asset_root_and_manifest_from_s3_with_last_modified(
        manifest_key, s3_bucket, session
    )
    return (asset_root, asset_manifest)


def _get_asset_root_and_manifest_from_s3_with_last_modified(
    manifest_key: str, s3_bucket: str, session: Optional[boto3.Session] = None
) -> Tuple[Optional[str], datetime, BaseAssetManifest]:
    """
    Gets manifest with its asset root and last modified from s3 using the manifest key in s3
    :param manifest_key: key for searching in s3
    :param s3_bucket: s3 bucket
    :param session: boto3 session
    :return: Returns Tuple of asset root, manifest's last modified time and the manifest
    """
    s3_client = get_s3_client(session=session)
    try:
        # Assumption: the manifest is less than 5GB. S3 objects larger than 5GB will be truncated.
        # Using the assumption because it simplifies the code. A large manifest might be:
        # 1 million files * 256 bytes per file path = 256MB so this assumption is safe.
        res = s3_client.get_object(
            Bucket=s3_bucket,
            Key=manifest_key,
        )
        asset_root = _get_asset_root_from_metadata(metadata=res["Metadata"])
        contents = res["Body"].read().decode("utf-8")
        asset_manifest = decode_manifest(contents)
        last_modified = res["LastModified"]

        return (asset_root, last_modified, asset_manifest)
    except ClientError as exc:
        status_code = int(exc.response["ResponseMetadata"]["HTTPStatusCode"])
        status_code_guidance = {
            **COMMON_ERROR_GUIDANCE_FOR_S3,
            403: (
                (
                    "Forbidden or Access denied. Please check your AWS credentials, and ensure that "
                    "your AWS IAM Role or User has the 's3:GetObject' permission for this bucket. "
                )
                if "kms:" not in str(exc)
                else (
                    "Forbidden or Access denied. Please check your AWS credentials and Job Attachments S3 bucket "
                    "encryption settings. If a customer-managed KMS key is set, confirm that your AWS IAM Role or "
                    "User has the 'kms:Decrypt' and 'kms:DescribeKey' permissions for the key used to encrypt the bucket."
                )
            ),
            404: "Not found. Please check your bucket name and object key, and ensure that they exist in the AWS account.",
        }
        raise JobAttachmentsS3ClientError(
            action="downloading binary file",
            status_code=status_code,
            bucket_name=s3_bucket,
            key_or_prefix=manifest_key,
            message=f"{status_code_guidance.get(status_code, '')} {str(exc)}",
        ) from exc
    except BotoCoreError as bce:
        raise JobAttachmentS3BotoCoreError(
            action="downloading binary file",
            error_details=str(bce),
        ) from bce
    except Exception as e:
        raise AssetSyncError(e) from e


def _get_asset_root_from_metadata(metadata: dict[str, str]) -> Optional[str]:
    if "asset-root-json" in metadata:
        return json.loads(metadata["asset-root-json"])
    else:
        return metadata.get("asset-root", None)


def _get_output_manifest_prefix(
    s3_settings: JobAttachmentS3Settings,
    farm_id: str,
    queue_id: str,
    job_id: str,
    step_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """
    Get full prefix for output manifest with given farm id, queue id, job id, step id and task id
    """
    manifest_prefix: str
    if task_id:
        if not step_id:
            raise JobAttachmentsError(
                "Task ID specified, but no Step ID. Job, Step, and Task ID are required to retrieve task outputs."
            )
        manifest_prefix = s3_settings.full_task_output_prefix(
            farm_id, queue_id, job_id, step_id, task_id
        )
    elif step_id:
        manifest_prefix = s3_settings.full_step_output_prefix(farm_id, queue_id, job_id, step_id)
    else:
        manifest_prefix = s3_settings.full_job_output_prefix(farm_id, queue_id, job_id)

    # Previous functions don't terminate the prefix with a '/'. So we'll do it here.
    return f"{manifest_prefix}/"


def _list_s3_objects_with_error_handling(
    s3_bucket: str,
    manifest_prefix: str,
    session: Optional[boto3.Session] = None,
) -> List[dict]:
    """
    List S3 objects with standardized error handling for job attachments.
    Returns a list of all S3 object contents under the given prefix.
    """
    s3_client = get_s3_client(session=session)
    all_contents = []

    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(
            Bucket=s3_bucket,
            Prefix=manifest_prefix,
        )

        for page in page_iterator:
            contents = page.get("Contents", None)
            if contents is None:
                raise JobAttachmentsError(
                    f"Unable to find asset manifest in s3://{s3_bucket}/{manifest_prefix}"
                )
            all_contents.extend(contents)

        return all_contents

    except ClientError as exc:
        status_code = int(exc.response["ResponseMetadata"]["HTTPStatusCode"])
        status_code_guidance = {
            **COMMON_ERROR_GUIDANCE_FOR_S3,
            403: (
                "Forbidden or Access denied. Please check your AWS credentials, and ensure that "
                "your AWS IAM Role or User has the 's3:ListBucket' permission for this bucket."
            ),
            404: "Not found. Please ensure that the bucket and key/prefix exists.",
        }
        raise JobAttachmentsS3ClientError(
            action="listing bucket contents",
            status_code=status_code,
            bucket_name=s3_bucket,
            key_or_prefix=manifest_prefix,
            message=f"{status_code_guidance.get(status_code, '')} {str(exc)}",
        ) from exc
    except BotoCoreError as bce:
        raise JobAttachmentS3BotoCoreError(
            action="listing bucket contents",
            error_details=str(bce),
        ) from bce
    except JobAttachmentsError:
        raise  # pass along JobAttachmentsErrors if we get them
    except Exception as e:
        raise AssetSyncError(e) from e


def _get_tasks_manifests_keys_from_s3(
    manifest_prefix: str,
    s3_bucket: str,
    session: Optional[boto3.Session] = None,
    *,
    select_latest_per_task=True,
) -> List[str]:
    """
    Retrieves manifest keys from S3 by listing objects in a given S3 prefix, usually job or step folders.

    Searches for manifest files matching the regex pattern that captures both:
    - Chunked step manifests: .../job_id/step_id/timestamp_sessionaction_id/
    - Task-based manifests: .../job_id/step_id/task_id/timestamp_sessionaction_id/

    For chunked steps (no task ID), all manifests are included.
    For task-based manifests, behavior depends on select_latest_per_task:
    - If True: selects only the latest session action per task (by timestamp_sessionaction_id alphabetical order)
    - If False: includes all manifests
    """
    manifests_keys = []

    # Separate tracking for task-based vs chunked manifests
    task_prefixes: dict[str, list] = defaultdict(list)

    all_contents = _list_s3_objects_with_error_handling(s3_bucket, manifest_prefix, session)

    step_pattern = re.compile(r"step-.*/.*/.*output.*")
    for content in all_contents:
        key = content["Key"]
        if step_pattern.search(key):
            if "task-" in key:
                parts = key.split("/")
                for i, part in enumerate(parts):
                    if "task-" in part:
                        task_folder = "/".join(parts[: i + 1])
                        task_prefixes[task_folder].append(key)
                        break
            else:
                manifests_keys.append(key)

    # Handle task-based steps
    if select_latest_per_task:
        # TODO: Select all files in the last subfolder (alphabetically) under each "task-{any}" folder.
        # This sorts by timestamp_sessionaction_id, but timestamp comes from WorkerAgent and shouldn't be relied on.
        # Should use S3 LastModified instead.
        for task_folder, files in task_prefixes.items():
            last_subfolder = sorted(
                set(f.split("/")[len(task_folder.split("/"))] for f in files),
                reverse=True,
            )[0]
            manifests_keys += [f for f in files if f.startswith(f"{task_folder}/{last_subfolder}/")]
    else:
        # Include all the keys, not just the latest per task
        manifests_keys += [f for _, files in task_prefixes.items() for f in files]

    return manifests_keys


def get_job_input_paths_by_asset_root(
    s3_settings: JobAttachmentS3Settings,
    attachments: Attachments,
    session: Optional[boto3.Session] = None,
) -> dict[str, ManifestPathGroup]:
    """
    Gets dict of grouped paths of all input files of a given job.
    The grouped paths are separated by asset root.
    Returns a dict of ManifestPathGroups, with the root path as the key.
    """
    inputs: dict[str, ManifestPathGroup] = {}

    for manifest_properties in attachments.manifests:
        if manifest_properties.inputManifestPath:
            key = s3_settings.add_root_and_manifest_folder_prefix(
                manifest_properties.inputManifestPath
            )
            _, asset_manifest = get_asset_root_and_manifest_from_s3(
                manifest_key=key,
                s3_bucket=s3_settings.s3BucketName,
                session=session,
            )

            root_path = manifest_properties.rootPath
            if root_path not in inputs:
                inputs[root_path] = ManifestPathGroup()
            inputs[root_path].add_manifest_to_group(asset_manifest)

    return inputs


def get_job_input_output_paths_by_asset_root(
    s3_settings: JobAttachmentS3Settings,
    attachments: Attachments,
    farm_id: str,
    queue_id: str,
    job_id: str,
    step_id: Optional[str] = None,
    task_id: Optional[str] = None,
    session_action_id: Optional[str] = None,
    session: Optional[boto3.Session] = None,
) -> dict[str, ManifestPathGroup]:
    """
    With given IDs, gets the paths of all input and output files
    of this job. The grouped paths are separated by asset root.
    Returns a dict of ManifestPathGroups, with the root path as the key.
    """
    input_files = get_job_input_paths_by_asset_root(
        s3_settings=s3_settings,
        attachments=attachments,
        session=session,
    )
    output_files = get_job_output_paths_by_asset_root(
        s3_settings=s3_settings,
        farm_id=farm_id,
        queue_id=queue_id,
        job_id=job_id,
        step_id=step_id,
        task_id=task_id,
        session_action_id=session_action_id,
        session=session,
    )

    combined_path_groups: dict[str, ManifestPathGroup] = {}
    for asset_root, path_group in chain(input_files.items(), output_files.items()):
        if asset_root not in combined_path_groups:
            combined_path_groups[asset_root] = path_group
        else:
            combined_path_groups[asset_root].combine_with_group(path_group)

    return combined_path_groups


def _get_new_copy_file_path(
    local_file_name: Path,
    collision_lock: Lock,
    collision_file_dict: DefaultDict[str, int],
) -> Path:
    with collision_lock:
        file_str: str = str(local_file_name)
        num: int = collision_file_dict[file_str]
        new_file_name = local_file_name

        # Iterate until we find a number we don't conflict with
        while True:
            try:
                # Handle multi-process locks with creating and/or opening file to verify if it exists
                with open(new_file_name, "x"):
                    break
            # If file exists we go here and increment num to find a unique path
            except FileExistsError:
                num += 1
                new_file_name = local_file_name.parent.joinpath(
                    f"{local_file_name.stem} ({num}){local_file_name.suffix}"
                )

        collision_file_dict[file_str] = num
        local_file_name = new_file_name
    return local_file_name


def _use_secure_download_writes(os_user: Optional[str], os_group: Optional[str]) -> bool:
    """
    Whether downloads are written through the descriptor-relative POSIX path.

    That path keeps a less privileged job user from redirecting this process's writes
    through a symbolic link, so it is used only across a privilege boundary (see
    ``_has_privilege_boundary``). Callers without one keep the path-based writes, which
    also work on file systems without hard links or stable inode numbers (exFAT, FAT32).
    """
    return _has_privilege_boundary(os_user, os_group)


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


def _new_download_temp_name() -> str:
    return f".deadline-download-{secrets.token_hex(8)}"


def _has_stable_inode_identity(
    dir_fd: int, name: str, file_stat: os.stat_result
) -> bool:  # pragma: posix-only
    """
    Whether lstat of ``name`` reports the same inode as fstat of the file just created.

    Some file systems (exFAT on macOS) report a placeholder inode number from fstat and
    the real one from lstat, so the two never match. On those, a created entry is
    matched by its type, link count and size instead; see ``_entry_matches_open_file``.
    """
    try:
        entry_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except OSError:
        return False
    if (entry_stat.st_dev, entry_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino):
        return True
    download_logger.debug(
        f"lstat and fstat report different inodes for {name}; matching the download by "
        "type, link count and size because this file system has no stable inode numbers."
    )
    return False


def _entry_matches_open_file(
    dir_fd: int, name: str, file_fd: int, inode_identity: bool
) -> bool:  # pragma: posix-only
    """
    Whether the directory entry ``name`` still refers to the file open at ``file_fd``.

    With ``inode_identity`` the device and inode numbers must match. Without it the
    entry must be a regular file with one link and the size of the open file. That
    weaker test still refuses a symbolic link, a hard link to another file and a
    special file, so publishing the entry cannot redirect a write. A job user who
    replaces the temporary entry with a regular file of the same size gets that file
    published, which gives it nothing it could not write under the final name anyway.
    """
    try:
        entry_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        file_stat = os.fstat(file_fd)
    except OSError:
        return False
    if inode_identity:
        return (entry_stat.st_dev, entry_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino)
    return (
        stat.S_ISREG(entry_stat.st_mode)
        and entry_stat.st_nlink == 1
        and entry_stat.st_size == file_stat.st_size
    )


class _SecureDownloadTarget:  # pragma: posix-only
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
        reservation_fd = os.open(
            self._final_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=self._dir_fd,
        )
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
                download_logger.debug(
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
            download_logger.warning(
                f"Could not remove the temporary download entry {self._write_name} "
                f"next to {self.path}: {e}"
            )
        return True

    def _remove_empty_reservation(self) -> None:
        """Remove the final-name reservation after a failed rename, if it is still one."""
        try:
            entry_stat = os.stat(self._final_name, dir_fd=self._dir_fd, follow_symlinks=False)
        except OSError:
            return
        if stat.S_ISREG(entry_stat.st_mode) and entry_stat.st_size == 0:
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


def _entry_exists_at(dir_fd: int, name: str) -> bool:  # pragma: posix-only
    """Whether any directory entry (a link included) named ``name`` is below ``dir_fd``."""
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _create_download_file_at(dir_fd: int, name: str) -> int:  # pragma: posix-only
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


def _open_secure_download_target(  # pragma: posix-only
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


def download_files_in_directory(
    s3_settings: JobAttachmentS3Settings,
    attachments: Attachments,
    farm_id: str,
    queue_id: str,
    job_id: str,
    directory_path: str,
    local_download_dir: str,
    session: Optional[boto3.Session] = None,
    on_downloading_files: Optional[Callable[[ProgressReportMetadata], bool]] = None,
) -> DownloadSummaryStatistics:
    """
    From a given job's input and output files, downloads all files in
    the given directory path.
    (example of `directory_path`: "inputs/subdirectory1")
    (example of `local_download_dir`: "/home/username")
    """
    all_grouped_paths = get_job_input_output_paths_by_asset_root(
        s3_settings=s3_settings,
        attachments=attachments,
        farm_id=farm_id,
        queue_id=queue_id,
        job_id=job_id,
        session=session,
    )

    # Group by hash algorithm all the files that fall under the directory
    files_to_download: DefaultDict[HashAlgorithm, list[RelativeFilePath]] = DefaultDict(list)
    total_bytes = 0
    total_files = 0
    for path_group in all_grouped_paths.values():
        for hash_alg, path_list in path_group.files_by_hash_alg.items():
            files_list = [file for file in path_list if file.path.startswith(directory_path + "/")]
            files_size = sum([file.size for file in files_list])
            total_bytes += files_size
            total_files += len(files_list)
            files_to_download[hash_alg].extend(files_list)

    # Sets up progress tracker to report download progress back to the caller.
    progress_tracker = ProgressTracker(
        status=ProgressStatus.DOWNLOAD_IN_PROGRESS,
        total_files=total_files,
        total_bytes=total_bytes,
        on_progress_callback=on_downloading_files,
    )

    num_download_workers = _get_num_download_workers()

    start_time = time.perf_counter()

    for hash_alg, file_paths in files_to_download.items():
        downloaded_files_paths = _download_files_parallel(
            file_paths,
            hash_alg,
            num_download_workers,
            local_download_dir,
            s3_settings.s3BucketName,
            s3_settings.full_cas_prefix(),
            progress_tracker=progress_tracker,
        )

    progress_tracker.total_time = time.perf_counter() - start_time

    return progress_tracker.get_download_summary_statistics(
        {local_download_dir: downloaded_files_paths}
    )


def download_file(
    file: RelativeFilePath,
    hash_algorithm: HashAlgorithm,
    local_download_dir: str,
    collision_lock: Lock,
    collision_file_dict: DefaultDict[str, int],
    s3_bucket: str,
    cas_prefix: Optional[str],
    s3_client: Optional[BaseClient] = None,
    session: Optional[boto3.Session] = None,
    modified_time_override: Optional[float] = None,
    progress_tracker: Optional[ProgressTracker] = None,
    file_conflict_resolution: Optional[FileConflictResolution] = FileConflictResolution.CREATE_COPY,
    os_user: Optional[str] = None,
    os_group: Optional[str] = None,
) -> Tuple[int, Optional[Path]]:
    """
    Downloads a file from the S3 bucket to the local directory. `modified_time_override` is ignored if the manifest
    version used supports timestamps.

    When this process has a privilege boundary against the job user (it runs as root,
    or as a user other than ``os_user``), the file is created relative to a securely
    opened parent directory and written through that descriptor, so a symbolic link
    raced into the destination path cannot redirect the write. ``os_user``/``os_group``
    name the job user whose links are untrusted; when they are None and this process
    runs as root, every symbolic link in the destination's parent path is refused. A
    process that runs as the job user writes by path, as before.

    Returns a tuple of (size in bytes, filename) of the downloaded file.
    - The file size of 0 means that this file comes from a manifest version that does not provide file sizes.
    - The filename of None indicates that this file has been skipped or has not been downloaded.
    """
    if not s3_client:
        s3_client = get_s3_client(session=session)

    transfer_manager = get_s3_transfer_manager(s3_client=s3_client)

    # The modified time in the manifest is in microseconds, but utime requires the time be expressed in seconds.
    modified_time_override = file.mtime / 1000000  # type: ignore[attr-defined]

    file_bytes = file.size
    # Normalize the manifest path lexically before the containment check, and write to
    # the same normalized path. The check resolves symbolic links; if the write path kept
    # a ".." after an in-tree link, the kernel would apply it from the link target and
    # could leave the download directory. An internal ".." that stays in the tree (for
    # example "a/b/../c") is still accepted.
    relative_path = os.path.normpath(file.path)
    if relative_path == os.pardir or relative_path.startswith(os.pardir + os.sep):
        raise PathOutsideDirectoryError(
            f"The provided path is not under the root directory: {file.path}"
        )
    _ensure_paths_within_directory(str(Path(local_download_dir).resolve()), [relative_path])

    # Python will handle the path separator '/' correctly on every platform.
    local_file_path: Path = _get_long_path_compatible_path(
        Path(os.path.abspath(local_download_dir)).joinpath(relative_path)
    )

    s3_key = (
        f"{cas_prefix}/{file.hash}.{hash_algorithm.value}"
        if cas_prefix
        else f"{file.hash}.{hash_algorithm.value}"
    )

    secure_target: Optional[_SecureDownloadTarget] = None
    download_target: Union[str, BinaryIO]
    if _use_secure_download_writes(os_user, os_group):  # pragma: posix-only
        # The containment check above is path-based. The descriptor-relative open is
        # what prevents a symlink raced into the path from redirecting the write.
        secure_target = _open_secure_download_target(
            local_file_path,
            file_conflict_resolution,
            collision_lock,
            collision_file_dict,
            os_user,
            os_group,
        )
        if secure_target is None:
            return (file_bytes, None)
        local_file_path = secure_target.path
        download_target = secure_target.fileobj
    else:
        local_file_path, skipped = _prepare_path_download_target(
            local_file_path, file_conflict_resolution, collision_lock, collision_file_dict
        )
        if skipped:
            return (file_bytes, None)
        download_target = str(local_file_path)

    try:
        _transfer_download_file(
            transfer_manager,
            s3_bucket,
            s3_key,
            download_target,
            secure_target,
            local_file_path,
            progress_tracker,
        )
    except BaseException:
        if secure_target is not None:
            secure_target.abort()
        raise

    download_logger.debug(f"Downloaded {file.path} to {str(local_file_path)}")
    if secure_target is not None:
        if not secure_target.commit(modified_time_override):
            # SKIP: the destination appeared while this download ran; keep it.
            return (file_bytes, None)
        local_file_path = secure_target.path
    else:
        os.utime(local_file_path, (modified_time_override, modified_time_override))  # type: ignore[arg-type]

    return (file_bytes, local_file_path)


def _prepare_path_download_target(
    local_file_path: Path,
    file_conflict_resolution: Optional[FileConflictResolution],
    collision_lock: Lock,
    collision_file_dict: DefaultDict[str, int],
) -> Tuple[Path, bool]:
    """
    Path-based conflict handling, used on Windows and by callers without a privilege
    boundary against the job user (see ``_use_secure_download_writes``).

    Returns (path, skipped).
    """
    # If the file name already exists, resolve the conflict based on the file_conflict_resolution
    if local_file_path.is_file():
        if file_conflict_resolution == FileConflictResolution.SKIP:
            return (local_file_path, True)
        elif file_conflict_resolution == FileConflictResolution.OVERWRITE:
            pass
        elif file_conflict_resolution == FileConflictResolution.CREATE_COPY:
            copy_local_file_path = _get_new_copy_file_path(
                local_file_path, collision_lock, collision_file_dict
            )

            # Re-run _get_long_path_compatible_path for updated file name after file conflict resolution
            # _get_long_path_compatible_path is idempotent, so it doesn't re-process an existing long path
            local_file_path = _get_long_path_compatible_path(copy_local_file_path)
        else:
            raise ValueError(
                f"Unknown choice for file conflict resolution: {file_conflict_resolution}"
            )

    try:
        local_file_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise OSError(
            f"Failed to create download directory '{local_file_path.parent}': {e}. "
            "If this path was configured on a different operating system, re-run the "
            "download and choose a valid local path when prompted."
        ) from e
    return (local_file_path, False)


def _transfer_download_file(
    transfer_manager: Any,
    s3_bucket: str,
    s3_key: str,
    download_target: Union[str, BinaryIO],
    secure_target: Optional[_SecureDownloadTarget],
    local_file_path: Path,
    progress_tracker: Optional[ProgressTracker],
) -> None:
    """Run the S3 transfer into ``download_target`` and translate its errors."""
    future: concurrent.futures.Future

    def handler(bytes_downloaded):
        nonlocal progress_tracker
        nonlocal future

        if progress_tracker:
            should_continue = progress_tracker.track_progress_callback(bytes_downloaded)
            if not should_continue:
                future.cancel()

    subscribers = [ProgressCallbackInvoker(handler)]

    future = transfer_manager.download(
        bucket=s3_bucket,
        key=s3_key,
        fileobj=download_target,
        subscribers=subscribers,
    )

    try:
        future.result()
    except concurrent.futures.CancelledError as ce:
        if progress_tracker and progress_tracker.continue_reporting is False:
            raise AssetSyncCancelledError("File download cancelled.")
        else:
            raise AssetSyncError("File download failed.", ce) from ce
    except ClientError as exc:

        def process_client_error(exc: ClientError, status_code: int):
            status_code_guidance = {
                **COMMON_ERROR_GUIDANCE_FOR_S3,
                403: (
                    (
                        "Forbidden or Access denied. Please check your AWS credentials, and ensure that "
                        "your AWS IAM Role or User has the 's3:GetObject' permission for this bucket. "
                    )
                    if "kms:" not in str(exc)
                    else (
                        "Forbidden or Access denied. Please check your AWS credentials and Job Attachments S3 bucket "
                        "encryption settings. If a customer-managed KMS key is set, confirm that your AWS IAM Role or "
                        "User has the 'kms:Decrypt' and 'kms:DescribeKey' permissions for the key used to encrypt the bucket."
                    )
                ),
                404: (
                    "Not found. Please check your bucket name and object key, and ensure that they exist in the AWS account."
                ),
            }
            raise JobAttachmentsS3ClientError(
                action="downloading file",
                status_code=status_code,
                bucket_name=s3_bucket,
                key_or_prefix=s3_key,
                message=f"{status_code_guidance.get(status_code, '')} {str(exc)} (Failed to download the file to {str(local_file_path)})",
            ) from exc

        # TODO: Temporary to prevent breaking backwards-compatibility; if file not found, try again without hash alg postfix
        status_code = int(exc.response["ResponseMetadata"]["HTTPStatusCode"])
        if status_code == 404:
            s3_key = s3_key.rsplit(".", 1)[0]
            if secure_target is not None:
                secure_target.reset()
            future = transfer_manager.download(
                bucket=s3_bucket,
                key=s3_key,
                fileobj=download_target,
                subscribers=subscribers,
            )
            try:
                future.result()
            except concurrent.futures.CancelledError as ce:
                if progress_tracker and progress_tracker.continue_reporting is False:
                    raise AssetSyncCancelledError("File download cancelled.")
                else:
                    raise AssetSyncError("File download failed.", ce) from ce
            except ClientError as secondExc:
                status_code = int(exc.response["ResponseMetadata"]["HTTPStatusCode"])
                process_client_error(secondExc, status_code)
        else:
            process_client_error(exc, status_code)
    except BotoCoreError as bce:
        raise JobAttachmentS3BotoCoreError(
            action="downloading file",
            error_details=str(bce),
        ) from bce
    except Exception as e:
        raise AssetSyncError(e) from e


def _download_files_parallel(
    files: List[RelativeFilePath],
    hash_algorithm: HashAlgorithm,
    num_download_workers: int,
    local_download_dir: str,
    s3_bucket: str,
    cas_prefix: Optional[str],
    s3_client: Optional[BaseClient] = None,
    session: Optional[boto3.Session] = None,
    file_mod_time: Optional[float] = None,
    progress_tracker: Optional[ProgressTracker] = None,
    file_conflict_resolution: Optional[FileConflictResolution] = FileConflictResolution.CREATE_COPY,
    os_user: Optional[str] = None,
    os_group: Optional[str] = None,
) -> list[str]:
    """
    Downloads files in parallel using thread pool.
    Returns a list of local paths of downloaded files.

    ``os_user``/``os_group`` identify the job user for the symlink-safe write path in
    download_file.
    """
    downloaded_file_names: list[str] = []
    collision_lock: Lock = Lock()
    collision_file_dict: DefaultDict[str, int] = DefaultDict(int)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_download_workers) as executor:
        futures = {
            executor.submit(
                download_file,
                file,
                hash_algorithm,
                local_download_dir,
                collision_lock,
                collision_file_dict,
                s3_bucket,
                cas_prefix,
                s3_client,
                session,
                file_mod_time,
                progress_tracker,
                file_conflict_resolution,
                os_user,
                os_group,
            ): file
            for file in files
        }
        # surfaces any exceptions in the thread
        for future in concurrent.futures.as_completed(futures):
            file_bytes, local_file_name = future.result()
            if local_file_name:
                # The prefix is deliberately kept here. This list has consumers that feed
                # it straight back into filesystem calls -- _set_fs_group() passes each
                # string to win32security.GetFileSecurity/SetFileSecurity, which go
                # through the Win32 normalization the prefix exists to bypass, so an
                # unprefixed >MAX_PATH path fails there. It is stripped once at the point
                # it is surfaced, in get_download_summary_statistics().
                #
                # Re-applied explicitly rather than relying on resolve() to preserve it:
                # whether resolve() keeps an existing prefix varies by Python version (3.8
                # and 3.9 strip it, 3.10+ keep it). The helper is idempotent, so this is a
                # no-op when resolve() already kept it.
                downloaded_file_names.append(
                    str(_get_long_path_compatible_path(local_file_name.resolve()))
                )
                if progress_tracker:
                    progress_tracker.increase_processed(1, 0)
                    progress_tracker.report_progress()
            else:
                if progress_tracker:
                    progress_tracker.increase_skipped(1, file_bytes)
                    progress_tracker.report_progress()

    # to report progress 100% at the end
    if progress_tracker:
        progress_tracker.report_progress()

    return downloaded_file_names


def download_files(
    files: list[RelativeFilePath],
    hash_algorithm: HashAlgorithm,
    local_download_dir: str,
    s3_settings: JobAttachmentS3Settings,
    session: Optional[boto3.Session] = None,
    progress_tracker: Optional[ProgressTracker] = None,
    file_conflict_resolution: Optional[FileConflictResolution] = FileConflictResolution.CREATE_COPY,
) -> list[str]:
    """
    Downloads all files from the S3 bucket in the Job Attachment settings to the specified directory.
    Returns a list of local paths of downloaded files.
    """
    s3_client = get_s3_client(session=session)
    num_download_workers = _get_num_download_workers()

    file_mod_time: float = datetime.now().timestamp()

    return _download_files_parallel(
        files,
        hash_algorithm,
        num_download_workers,
        local_download_dir,
        s3_settings.s3BucketName,
        s3_settings.full_cas_prefix(),
        s3_client,
        session,
        file_mod_time,
        progress_tracker,
        file_conflict_resolution,
    )


def get_job_output_paths_by_asset_root(
    s3_settings: JobAttachmentS3Settings,
    farm_id: str,
    queue_id: str,
    job_id: str,
    step_id: Optional[str] = None,
    task_id: Optional[str] = None,
    session_action_id: Optional[str] = None,
    session: Optional[boto3.Session] = None,
) -> dict[str, ManifestPathGroup]:
    """
    Gets dict of grouped paths of all output files of a given job.
    The grouped paths are separated by asset root.
    Returns a dict of ManifestPathGroups, with the root path as the key.
    """
    output_manifests_by_root = get_output_manifests_by_asset_root(
        s3_settings,
        farm_id,
        queue_id,
        job_id,
        step_id,
        task_id,
        session_action_id,
        session=session,
    )

    outputs: dict[str, ManifestPathGroup] = {}
    for root, manifests in output_manifests_by_root.items():
        for manifest in manifests:
            if root not in outputs:
                outputs[root] = ManifestPathGroup()
            outputs[root].add_manifest_to_group(manifest)

    return outputs


def get_output_manifests_by_asset_root(
    s3_settings: JobAttachmentS3Settings,
    farm_id: str,
    queue_id: str,
    job_id: str,
    step_id: Optional[str] = None,
    task_id: Optional[str] = None,
    session_action_id: Optional[str] = None,
    session: Optional[boto3.Session] = None,
) -> dict[str, list[BaseAssetManifest]]:
    """
    Gets output manifests grouped by asset root for job, step, or task outputs, handling both chunked and non-chunked steps.

    When session_action_id is provided, retrieves outputs for that specific session action
    by searching S3 paths containing the session action ID. Session action ID is typically
    provided with task ID but is not required.

    When session_action_id is not provided, retrieves all output manifests for the specified
    scope (job, step, or task) and merges them chronologically by asset root. This is used
    for downloading complete job/step/task outputs or syncing step dependencies by WorkerAgent.
    """
    # Handle specific session action ID requests
    if session_action_id:
        if not step_id or not task_id:
            raise JobAttachmentsError(
                "Session Action ID specified, but missing Step ID or Task ID. Job, Step, and Task ID are required to retrieve session action outputs."
            )
        return _get_manifests_by_session_action_id(
            s3_settings,
            farm_id,
            queue_id,
            job_id,
            step_id,
            task_id,
            session_action_id,
            session,
        )

    outputs: DefaultDict[str, list[BaseAssetManifest]] = DefaultDict(list)
    manifest_prefix: str = _get_output_manifest_prefix(
        s3_settings, farm_id, queue_id, job_id, step_id, task_id
    )
    try:
        manifests_keys: list[str] = _get_tasks_manifests_keys_from_s3(
            manifest_prefix, s3_settings.s3BucketName, session=session
        )
    except JobAttachmentsError:
        return outputs

    # Collect all manifests grouped by asset root
    by_root: defaultdict[str, list[Tuple[datetime, BaseAssetManifest]]] = defaultdict(list)

    if manifests_keys:
        # Download manifests with timestamps for chronological merging
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=S3_DOWNLOAD_MAX_CONCURRENCY
        ) as executor:
            futures = []
            for manifest_key in manifests_keys:
                future = executor.submit(
                    _get_asset_root_and_manifest_from_s3_with_last_modified,
                    manifest_key,
                    s3_settings.s3BucketName,
                    session,
                )
                futures.append(future)

            for i, future in enumerate(futures):
                asset_root, last_modified, manifest = future.result()
                if not asset_root:
                    raise MissingAssetRootError(
                        f"Failed to get asset root from metadata of output manifest: {manifests_keys[i]}"
                    )
                by_root[asset_root].append((last_modified, manifest))

    # Merge each asset root chronologically
    # We must merge here while we have LastModified timestamps, since the returned manifests
    # lose this metadata and downstream callers can't merge chronologically.
    for asset_root, manifest_list in by_root.items():
        merged_manifest = _merge_asset_manifests_sorted_asc_by_last_modified(manifest_list)
        if merged_manifest:
            outputs[asset_root].append(merged_manifest)

    return outputs


def _get_output_manifest_files_by_asset_root_with_last_modified(
    s3_settings: JobAttachmentS3Settings,
    output_manifest_paths: List[str],
    session: Optional[boto3.Session] = None,
) -> list[Tuple[str, datetime, BaseAssetManifest]]:
    """
    For a given list of output manifest paths, returns a list of tuples containing
    (asset_root, last_modified, manifest) that exactly mirrors the provided output_manifest_paths.

    Returns:
        A list of tuples containing (asset_root, last_modified, manifest) in the same order as
        the provided output_manifest_paths.
    """
    outputs: List[Tuple[str, datetime, BaseAssetManifest]] = [None] * len(output_manifest_paths)  # type: ignore[list-item]

    with concurrent.futures.ThreadPoolExecutor(max_workers=S3_DOWNLOAD_MAX_CONCURRENCY) as executor:
        # Submit all tasks and store futures in a list that preserves the original order
        futures = []
        for key in output_manifest_paths:
            future = executor.submit(
                _get_asset_root_and_manifest_from_s3_with_last_modified,
                key,
                s3_settings.s3BucketName,
                session,
            )
            futures.append(future)

        # Process results using explicit index-based iteration to ensure order preservation
        for index in range(len(output_manifest_paths)):
            asset_root, last_modified, asset_manifest = futures[index].result()
            if not asset_root:
                raise MissingAssetRootError(
                    f"Failed to get asset root from metadata of output manifest: {output_manifest_paths[index]}"
                )
            outputs[index] = (asset_root, last_modified, asset_manifest)

    return outputs


def download_files_from_manifests(
    s3_bucket: str,
    manifests_by_root: dict[str, BaseAssetManifest],
    cas_prefix: Optional[str] = None,
    fs_permission_settings: Optional[FileSystemPermissionSettings] = None,
    session: Optional[boto3.Session] = None,
    on_downloading_files: Optional[Callable[[ProgressReportMetadata], bool]] = None,
    logger: Optional[Union[Logger, LoggerAdapter]] = None,
    conflict_resolution: FileConflictResolution = FileConflictResolution.CREATE_COPY,
) -> DownloadSummaryStatistics:
    """
    Given manifests, downloads all files from a CAS in each manifest.

    Args:
        s3_bucket: The name of the S3 bucket.
        manifests_by_root: a map from each local root path to a corresponding list of tuples of manifest contents and their path.
        cas_prefix: The CAS prefix of the files.
        session: The boto3 session to use.
        on_downloading_files: a callback to be called to periodically report progress to the caller.
            The callback returns True if the operation should continue as normal, or False to cancel.

    Returns:
        The download summary statistics.
    """
    s3_client = get_s3_client(session=session)
    num_download_workers = _get_num_download_workers()
    file_mod_time = datetime.now().timestamp()

    # Sets up progress tracker to report download progress back to the caller.
    total_size = 0
    total_files = 0
    for manifest in manifests_by_root.values():
        total_files += len(manifest.paths)
        total_size += manifest.totalSize  # type: ignore[attr-defined]
    progress_tracker = ProgressTracker(
        status=ProgressStatus.DOWNLOAD_IN_PROGRESS,
        total_files=total_files,
        total_bytes=total_size,
        on_progress_callback=on_downloading_files,
        logger=logger,
    )
    start_time = time.perf_counter()

    downloaded_files_paths_by_root: DefaultDict[str, list[str]] = DefaultDict(list)

    # The job identity decides which symbolic links the download writes may follow.
    job_os_user: Optional[str] = None
    job_os_group: Optional[str] = None
    if isinstance(fs_permission_settings, PosixFileSystemPermissionSettings):
        job_os_user = fs_permission_settings.os_user or None
        job_os_group = fs_permission_settings.os_group or None

    for local_download_dir, manifest in manifests_by_root.items():
        downloaded_files_paths = _download_files_parallel(
            manifest.paths,
            manifest.hashAlg,
            num_download_workers,
            local_download_dir,
            s3_bucket,
            cas_prefix,
            s3_client,
            session,
            file_mod_time,
            progress_tracker=progress_tracker,
            file_conflict_resolution=conflict_resolution,
            os_user=job_os_user,
            os_group=job_os_group,
        )

        if fs_permission_settings is not None:
            _set_fs_group(
                file_paths=downloaded_files_paths,
                local_root=local_download_dir,
                fs_permission_settings=fs_permission_settings,
            )

        downloaded_files_paths_by_root[local_download_dir].extend(downloaded_files_paths)

    progress_tracker.total_time = time.perf_counter() - start_time
    return progress_tracker.get_download_summary_statistics(downloaded_files_paths_by_root)


def _get_num_download_workers(s3_max_pool_connections: int = 50) -> int:
    """
    Determines the max number of thread workers for downloading multiple files in parallel,
    based on the allowed S3 max pool connections size. If the max worker count is calculated
    to be 0 due to a small pool connections size limit, it returns 1.
    """
    num_download_workers = int(s3_max_pool_connections / S3_DOWNLOAD_MAX_CONCURRENCY)
    if num_download_workers <= 0:
        num_download_workers = 1
    return num_download_workers


def _set_fs_group(
    file_paths: list[str],
    local_root: str,
    fs_permission_settings: FileSystemPermissionSettings,
) -> None:
    """
    Sets file system group ownership and permissions for all files and directories
    in the given paths, starting from root. ``file_paths`` may contain regular files
    or directories; VFS setup passes its cache/manifest/log directories through this
    API. The file pass applies file_mode to each target; the directory pass applies
    dir_mode to the targets' parent directories.

    Raises:
        TypeError: If the `fs_permission_settings` are not specific to the underlying OS.
    """
    if os.name == "posix":
        if not isinstance(fs_permission_settings, PosixFileSystemPermissionSettings):
            raise TypeError(
                "The file system permission settings must be specific to Posix-based system."
            )
        _set_fs_group_for_posix(
            file_paths=file_paths,
            local_root=local_root,
            fs_permission_settings=fs_permission_settings,
        )
    else:  # if os.name is not "posix"
        if not isinstance(fs_permission_settings, WindowsFileSystemPermissionSettings):
            raise TypeError("The file system permission settings must be specific to Windows.")
        _set_fs_permission_for_windows(
            file_paths=file_paths,
            local_root=local_root,
            fs_permission_settings=fs_permission_settings,
        )


def merge_asset_manifests(
    manifests: list[BaseAssetManifest],
) -> BaseAssetManifest | None:
    """Merge files from multiple manifests into a single list, ensuring that each filename
    is unique by keeping the one from the last encountered manifest. (Thus, the steps'
    outputs are downloaded over the input job attachments.)

    Args:
        manifests (list[AssetManifest]): A list of manifests to be merged.

    Raises:
        NotImplementedError: When two manifests have different hash algorithms.  All manifests must use the same hash algorithm.

    Returns:
        AssetManifest | None: A single manifest containing the merged paths of all provided manifests or None if no manifests were provided
    """
    if len(manifests) == 0:
        return None
    elif len(manifests) == 1:
        return manifests[0]

    first_manifest = manifests[0]

    hash_alg: HashAlgorithm = first_manifest.hashAlg
    merged_paths: dict[str, RelativeFilePath] = dict()
    total_size: int = 0

    # Loop each manifest
    for manifest in manifests:
        if manifest.hashAlg != hash_alg:
            raise NotImplementedError(
                f"Merging manifests with different hash algorithms is not supported.  {manifest.hashAlg.value} does not match {hash_alg.value}"
            )

        for path in manifest.paths:
            merged_paths[path.path] = path

    manifest_args: dict[str, Any] = {
        "hash_alg": hash_alg,
        "paths": list(merged_paths.values()),
    }

    total_size = sum([path.size for path in merged_paths.values()])  # type: ignore
    manifest_args["total_size"] = total_size

    output_manifest: BaseAssetManifest = first_manifest.__class__(**manifest_args)

    return output_manifest


def _merge_asset_manifests_sorted_asc_by_last_modified(
    manifests_with_last_modified_timestamps: list[Tuple[datetime, BaseAssetManifest]],
) -> BaseAssetManifest | None:
    """Merge files from multiple manifests into a single list, sorting them by last modified timestamp asc.
    This function first sorts the manifests by their timestamps (oldest first) and then merges them,
    ensuring that newer files overwrite older ones with the same path.

    Args:
        manifests_with_last_modified_timestamps (list[Tuple[datetime, BaseAssetManifest]]): A list of tuples containing
            (timestamp, manifest) to be sorted and merged.

    Raises:
        NotImplementedError: When two manifests have different hash algorithms.
            All manifests must use the same hash algorithm.

    Returns:
        BaseAssetManifest | None: A single manifest containing the merged paths of all provided manifests
            or None if no manifests were provided
    """
    if not manifests_with_last_modified_timestamps:
        return None

    # Sort manifests by timestamp (oldest first)
    sorted_manifests_with_timestamps = sorted(
        manifests_with_last_modified_timestamps, key=lambda x: x[0]
    )

    # Extract just the manifests in the sorted order
    sorted_manifests = [manifest for _, manifest in sorted_manifests_with_timestamps]

    # Use the existing merge function with the sorted manifests
    return merge_asset_manifests(sorted_manifests)


def _write_manifest_to_temp_file(  # pragma: posix-only
    manifest: BaseAssetManifest,
    dir: Path,
    os_user: Optional[str] = None,
    os_group: Optional[str] = None,
) -> str:
    """
    Write a merged manifest into ``dir`` and return its path.

    The directory is opened with the no-untrusted-symlink discipline and the file is
    created relative to that descriptor with O_CREAT|O_EXCL|O_NOFOLLOW. A job user who
    replaces the directory with a symlink cannot redirect this root write elsewhere.
    """
    dir_fd, _ = _open_directory_no_untrusted_symlinks(
        os.fspath(dir), os_user, os_group, create=False
    )
    try:
        file_name = f"deadline-merged-manifest-{secrets.token_hex(16)}.json"
        file_fd = os.open(
            file_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=dir_fd,
        )
        with os.fdopen(file_fd, "w") as file:
            file.write(manifest.encode())
        return os.path.join(os.fspath(dir), file_name)
    finally:
        os.close(dir_fd)


# A manifest read from the job-writable session directory larger than this is refused.
_MAX_MANIFEST_FILE_BYTES = 64 * 1024 * 1024


def _read_manifest_file(  # pragma: posix-only
    input_manifest_path: Path,
    os_user: Optional[str] = None,
    os_group: Optional[str] = None,
):
    """
    Given a manifest path, open the file at that location and decode

    The manifest lives in the job-writable session directory. Its parent is opened with
    the no-untrusted-symlink discipline and the manifest itself is opened relative to
    that descriptor with O_NOFOLLOW|O_NONBLOCK, then verified to be a regular
    single-link file. A job-planted symlink or FIFO cannot redirect or block this read.

    Args:
        input_manifest_path: Path to manifest
        os_user: The user running the job.
        os_group: The group running the job.
    Returns:
        BaseAssetManifest : Single decoded manifest
    """
    manifest_path = os.path.abspath(os.fspath(input_manifest_path))
    manifest_dir = os.path.dirname(manifest_path) or "."
    manifest_name = os.path.basename(manifest_path)
    dir_fd, _ = _open_directory_no_untrusted_symlinks(manifest_dir, os_user, os_group)
    try:
        file_fd = os.open(
            manifest_name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0),
            dir_fd=dir_fd,
        )
        try:
            manifest_stat = os.fstat(file_fd)
            if not stat.S_ISREG(manifest_stat.st_mode):
                raise PathOutsideDirectoryError(
                    f"Manifest path is not a regular file: {input_manifest_path}"
                )
            if manifest_stat.st_nlink > 1:
                raise PathOutsideDirectoryError(
                    "Manifest file has multiple hard links and cannot be safely read: "
                    f"{input_manifest_path}"
                )
            if manifest_stat.st_size > _MAX_MANIFEST_FILE_BYTES:
                raise JobAttachmentsError(
                    f"Manifest file is larger than {_MAX_MANIFEST_FILE_BYTES} bytes and "
                    f"will not be read: {input_manifest_path}"
                )
            with os.fdopen(file_fd, "rb") as input_manifest_file:
                file_fd = -1
                # The file is job-writable and can grow after fstat, so the read itself
                # is bounded too.
                manifest_bytes = input_manifest_file.read(_MAX_MANIFEST_FILE_BYTES + 1)
            if len(manifest_bytes) > _MAX_MANIFEST_FILE_BYTES:
                raise JobAttachmentsError(
                    f"Manifest file is larger than {_MAX_MANIFEST_FILE_BYTES} bytes and "
                    f"will not be read: {input_manifest_path}"
                )
            return decode_manifest(manifest_bytes.decode("utf-8"))
        finally:
            if file_fd >= 0:
                os.close(file_fd)
    finally:
        os.close(dir_fd)


def handle_existing_vfs(
    manifest: BaseAssetManifest,
    session_dir: Path,
    mount_point: str,
    os_user: str,
    os_group: Optional[str] = None,
) -> BaseAssetManifest:
    """
    Combines provided manifest with the input manifest of the running VFS at the
    given mount_point if it exists. Then kills the running process at that mount so
    it can be replaced

    Args:
        manifest: The manifest for the new inputs to be mounted
        mount_point: The local directory where the manifest is to be mounted
        os_user: the user running the job.
        os_group: the group running the job.
    Returns:
        BaseAssetManifest: A single manifest containing the merged paths or the original manifest
    """
    if not VFSProcessManager.is_mount(mount_point, timeout_result=True):
        return manifest

    input_manifest_path: Optional[Path] = VFSProcessManager.get_manifest_path_for_mount(
        session_dir=session_dir,
        mount_point=mount_point,
        os_user=os_user,
        os_group=os_group,
    )
    if input_manifest_path is None:
        # Mounting again over a live mount would stack a second VFS on top of it.
        raise VFSFailedToMountError(
            f"A VFS is already mounted at {mount_point}, but its input manifest could not "
            "be found, so it cannot be replaced."
        )
    input_manifest = _read_manifest_file(input_manifest_path, os_user=os_user, os_group=os_group)

    merged_input_manifest: Optional[BaseAssetManifest] = merge_asset_manifests(
        [input_manifest, manifest]
    )
    manifest = merged_input_manifest if merged_input_manifest is not None else manifest

    killed = VFSProcessManager.kill_process_at_mount(
        session_dir=session_dir, mount_point=mount_point, os_user=os_user
    )
    if not killed and VFSProcessManager.is_mount(mount_point, timeout_result=True):
        raise VFSFailedToMountError(
            f"The existing VFS at {mount_point} could not be shut down, so it cannot be replaced."
        )

    return manifest


def mount_vfs_from_manifests(  # pragma: posix-only
    s3_bucket: str,
    manifests_by_root: dict[str, BaseAssetManifest],
    boto3_session: boto3.Session,
    session_dir: Path,
    os_env_vars: dict[str, str],
    fs_permission_settings: FileSystemPermissionSettings,
    cas_prefix: Optional[str] = None,
    on_mount_complete: Optional[Callable[[bool], None]] = None,
) -> None:
    """
    Given manifests, downloads all files from a CAS in those manifests.

    Args:
        s3_bucket: The name of the S3 bucket.
        manifests_by_root: a map from each local root path to a corresponding list of tuples of manifest contents and their path.
        boto3_session: The boto3 session to use.
        session_dir: the directory that the session is going to use.
        os_env_vars: environment variables to set for launched subprocesses
        cas_prefix: The CAS prefix of the files.
        on_mount_complete: optional callback invoked with a bool indicating whether
            each VFS mount succeeded. Callers can use this for telemetry or logging.

    Returns:
        None
    """
    if not isinstance(fs_permission_settings, PosixFileSystemPermissionSettings):
        raise TypeError("VFS can only be mounted from manifests on posix file systems.")
    vfs_cache_dir: Path = session_dir / VFS_CACHE_REL_PATH_IN_SESSION
    asset_cache_hash_path: Path = vfs_cache_dir
    if cas_prefix is not None:
        asset_cache_hash_path = vfs_cache_dir / cas_prefix
        _ensure_paths_within_directory(str(vfs_cache_dir), [str(asset_cache_hash_path)])

    # Create the VFS directories through the no-untrusted-symlink walk. The session
    # directory is job-writable, so a plain mkdir could follow a planted symlink and
    # create directories outside the session as root.
    cache_dir_fd, _ = _open_directory_no_untrusted_symlinks(
        os.fspath(asset_cache_hash_path),
        fs_permission_settings.os_user,
        fs_permission_settings.os_group,
        create=True,
    )
    os.close(cache_dir_fd)

    _set_fs_group([str(asset_cache_hash_path)], str(vfs_cache_dir), fs_permission_settings)

    manifest_dir: Path = session_dir / VFS_MANIFEST_FOLDER_IN_SESSION
    manifest_dir_fd, _ = _open_directory_no_untrusted_symlinks(
        os.fspath(manifest_dir),
        fs_permission_settings.os_user,
        fs_permission_settings.os_group,
        create=True,
    )
    os.close(manifest_dir_fd)
    manifest_dir_permissions = replace(
        VFS_MANIFEST_FOLDER_PERMISSIONS,
        os_user=fs_permission_settings.os_user,
        os_group=fs_permission_settings.os_group,
    )

    _set_fs_group([str(manifest_dir)], str(manifest_dir), manifest_dir_permissions)

    vfs_logs_dir: Path = session_dir / VFS_LOGS_FOLDER_IN_SESSION
    logs_dir_fd, _ = _open_directory_no_untrusted_symlinks(
        os.fspath(vfs_logs_dir),
        fs_permission_settings.os_user,
        fs_permission_settings.os_group,
        create=True,
    )
    os.close(logs_dir_fd)

    _set_fs_group([str(vfs_logs_dir)], str(vfs_logs_dir), fs_permission_settings)

    for mount_point, manifest in manifests_by_root.items():
        # Validate the file paths to see if they are under the given download directory.
        _ensure_paths_within_directory(
            mount_point,
            [path.path for path in manifest.paths],  # type: ignore
        )
        final_manifest: BaseAssetManifest = handle_existing_vfs(
            manifest=manifest,
            session_dir=session_dir,
            mount_point=mount_point,
            os_user=fs_permission_settings.os_user,
            os_group=fs_permission_settings.os_group,
        )
        # The previous manifest came from the job-writable session directory, so the
        # merged result must be validated again before the VFS serves it.
        _ensure_paths_within_directory(
            mount_point,
            [path.path for path in final_manifest.paths],  # type: ignore
        )

        # Write out a temporary file with the contents of the newly merged manifest
        manifest_path: str = _write_manifest_to_temp_file(
            final_manifest,
            dir=manifest_dir,
            os_user=fs_permission_settings.os_user,
            os_group=fs_permission_settings.os_group,
        )

        vfs_manager: VFSProcessManager = VFSProcessManager(
            s3_bucket,
            boto3_session.region_name,
            manifest_path,
            mount_point,
            fs_permission_settings.os_user,
            os_env_vars,
            getattr(fs_permission_settings, "os_group", ""),
            cas_prefix,
            str(vfs_cache_dir),
            on_mount_complete=on_mount_complete,
        )
        vfs_manager.start(session_dir=session_dir)


def _full_path(root: str, relative: str) -> str:
    """Join root and relative path, normalizing to forward slashes for consistent matching.

    Uses posixpath.join for consistency with _transform_manifests_to_absolute_paths
    in _job_download_helpers.py, which joins roots and manifest paths the same way.
    """
    return posixpath.join(root.replace("\\", "/"), relative)


def _matches_any_filter(file_path: str, filters: list[str]) -> bool:
    """
    Check if a file path matches any of the given filters using glob-style matching.
    Uses fnmatch for pattern matching (supports *, ?, [seq], [!seq]).
    Note: fnmatch's '*' matches across '/' separators, so '*.png' matches 'subdir/frame.png'.
    A filter ending with '/' matches all files under that directory.
    Relative filters (not starting with '/' or '*') are auto-prepended with '*/' so they
    match anywhere under the root — e.g. 'renders/*.exr' matches '*/renders/*.exr'.
    The file_path should be the full path (root + relative).
    """

    def _is_absolute(p: str) -> bool:
        return p.startswith(("/", "*")) or (len(p) >= 2 and p[1] == ":")

    for f in filters:
        if f.endswith("/"):
            pattern = f + "*" if _is_absolute(f) else "*/" + f + "*"
            if fnmatch(file_path, pattern):
                return True
        else:
            pattern = f if _is_absolute(f) else "*/" + f
            if fnmatch(file_path, pattern):
                return True
    return False


def _filter_paths(
    paths_by_root: dict[str, ManifestPathGroup],
    path_filters: list[str],
) -> dict[str, ManifestPathGroup]:
    """
    Filter ManifestPathGroups using glob-style include patterns.
    Filters are matched against the full path (root + relative) to support
    patterns like '*/renders/*.png'.
    """
    filtered: dict[str, ManifestPathGroup] = {}
    for root, group in paths_by_root.items():
        filtered_group = ManifestPathGroup()
        for hash_alg, file_list in group.files_by_hash_alg.items():
            matching = [
                f for f in file_list if _matches_any_filter(_full_path(root, f.path), path_filters)
            ]
            if matching:
                filtered_group.files_by_hash_alg[hash_alg] = matching
                filtered_group.total_bytes += sum(f.size for f in matching)
        if filtered_group.files_by_hash_alg:
            filtered[root] = filtered_group
    return filtered


def filter_manifests(
    manifests_by_root: dict[str, list[BaseAssetManifest]],
    path_filters: list[str],
) -> dict[str, list[BaseAssetManifest]]:
    """
    Filter BaseAssetManifest objects using glob-style include patterns.
    Filters are matched against the full path (root + relative) to support
    patterns like '*/renders/*.png'.
    Returns a new dict with copied manifests whose paths have been filtered;
    empty manifests are removed.
    """
    filtered: dict[str, list[BaseAssetManifest]] = {}
    for root, manifest_list in manifests_by_root.items():
        filtered_manifests = []
        for manifest in manifest_list:
            matching = [
                p
                for p in manifest.paths
                if _matches_any_filter(_full_path(root, p.path), path_filters)
            ]
            if matching:
                filtered_manifest = copy(manifest)
                filtered_manifest.paths = matching
                filtered_manifests.append(filtered_manifest)
        if filtered_manifests:
            filtered[root] = filtered_manifests
    return filtered


def _ensure_paths_within_directory(root_path: str, paths_relative_to_root: list[str]) -> None:
    """
    Validates the given paths to ensure that they are within the given root path.
    If the root path is not an absolute path, raises a ValueError.
    If any path is not under the root directory, raises an PathOutsideDirectoryError.
    """
    if not Path(root_path).is_absolute():
        raise ValueError(f"The provided root path is not an absolute path: {root_path}")

    for path in paths_relative_to_root:
        resolved_path = Path(root_path, path).resolve()
        if not _is_relative_to(resolved_path, Path(root_path).resolve()):
            raise PathOutsideDirectoryError(
                f"The provided path is not under the root directory: {path}"
            )
    return


class _BaseFilterableDownloader(ABC):
    """Base class for downloaders that support root path mapping and glob-style include filtering."""

    def __init__(
        self,
        s3_settings: JobAttachmentS3Settings,
        initial_paths_by_root: dict[str, ManifestPathGroup],
        session: Optional[boto3.Session] = None,
        include_filters: Optional[list[str]] = None,
        manifest_label: Optional[str] = None,
    ) -> None:
        self.s3_settings = s3_settings
        self.session = session
        self._initial_paths_by_root = initial_paths_by_root
        self.paths_by_root: dict[str, ManifestPathGroup] = {}
        self._include_filter_groups: list[list[str]] = []
        self._root_mappings: dict[str, str] = {}
        self._manifest_label = manifest_label
        if include_filters:
            self._include_filter_groups.append(include_filters)
        self._rebuild()

    def _rebuild(self) -> None:
        """Recompute paths_by_root from initial state by applying root mappings then filters."""
        # Start from a deep copy of the initial data so we never mutate it
        rebuilt: dict[str, ManifestPathGroup] = {}
        for root, group in self._initial_paths_by_root.items():
            new_group = ManifestPathGroup()
            for hash_alg, file_list in group.files_by_hash_alg.items():
                new_group.files_by_hash_alg[hash_alg] = [
                    type(f)(path=f.path, hash=f.hash, size=f.size, mtime=f.mtime) for f in file_list
                ]
            new_group.total_bytes = group.total_bytes
            rebuilt[root] = new_group

        # Apply root mappings
        for original_root, new_root in self._root_mappings.items():
            if original_root not in rebuilt:
                continue
            if new_root == original_root:
                continue
            if new_root in rebuilt:
                paths_in_new_root = rebuilt[new_root].get_all_paths()
                for manifest_paths in rebuilt[original_root].files_by_hash_alg.values():
                    for manifest_path in manifest_paths:
                        if manifest_path.path in paths_in_new_root:
                            new_name_prefix = (
                                original_root.replace("/", "_").replace("\\", "_").replace(":", "_")
                            )
                            manifest_path.path = str(
                                Path(manifest_path.path).with_name(
                                    f"{new_name_prefix}_{manifest_path.path}"
                                )
                            )
                rebuilt[new_root].combine_with_group(rebuilt[original_root])
                del rebuilt[original_root]
            else:
                rebuilt = {
                    key if key != original_root else new_root: value
                    for key, value in rebuilt.items()
                }

        # Apply filter groups sequentially (AND between groups, OR within each group)
        for filter_group in self._include_filter_groups:
            rebuilt = _filter_paths(rebuilt, filter_group)

        self.paths_by_root = rebuilt

    def get_paths_by_root(self) -> dict[str, list[str]]:
        """Returns a dict of asset root paths to lists of file paths."""
        return {root: group.get_all_paths() for root, group in self.paths_by_root.items()}

    def apply_include_filters(self, include_filters: list[str]) -> None:
        """Apply glob-style include filters against the current paths.

        Filters are chained — calling this multiple times narrows the result further.
        Filters are reapplied when set_root_path() is called so that absolute path
        filters match against the updated roots.
        """
        self._include_filter_groups.append(include_filters)
        self._rebuild()

    def set_root_path(self, original_root: str, new_root: str) -> None:
        """Changes the root path for downloading files with a custom path.

        Stored include filters are reapplied after the root change so that absolute
        path filters match against the updated root.
        """
        # Need to use absolute to not resolve symlinks, but need normpath to get rid of relative paths, i.e. '..'
        new_root = str(os.path.normpath(Path(new_root).absolute()))

        # Resolve the original_root: it may be an initial root or a previously mapped root.
        # Find the initial root that maps to original_root (or original_root itself if unmapped).
        initial_root = None
        for init_root in self._initial_paths_by_root:
            mapped = self._root_mappings.get(init_root, init_root)
            if mapped == original_root:
                initial_root = init_root
                break

        if initial_root is None:
            label = f"{self._manifest_label} " if self._manifest_label else ""
            raise ValueError(
                f"The root path {original_root} was not found in {label}manifests. Available roots: {list(self.paths_by_root.keys())}"
            )

        if new_root == original_root:
            return

        self._root_mappings[initial_root] = new_root
        self._rebuild()

    def download(
        self,
        file_conflict_resolution: Optional[
            FileConflictResolution
        ] = FileConflictResolution.CREATE_COPY,
        on_downloading_files: Optional[Callable[[ProgressReportMetadata], bool]] = None,
    ) -> DownloadSummaryStatistics:
        """Downloads files from S3 bucket to the asset root(s).

        Args:
            file_conflict_resolution: resolution method for file conflicts.
            on_downloading_files: a callback to periodically report progress.

        Returns:
            The download summary statistics
        """
        total_bytes: int = 0
        total_files: int = 0
        for path_group in self.paths_by_root.values():
            total_bytes += path_group.total_bytes
            total_files += len(path_group.get_all_paths())

        progress_tracker = ProgressTracker(
            status=ProgressStatus.DOWNLOAD_IN_PROGRESS,
            total_files=total_files,
            total_bytes=total_bytes,
            on_progress_callback=on_downloading_files,
        )

        start_time = time.perf_counter()
        downloaded_files_paths_by_root: DefaultDict[str, list[str]] = DefaultDict(list)

        try:
            for root, path_group in self.paths_by_root.items():
                for hash_alg, path_list in path_group.files_by_hash_alg.items():
                    # Validate the file paths to see if they are under the given download directory.
                    _ensure_paths_within_directory(root, [file.path for file in path_list])

                    downloaded_files_paths = download_files(
                        files=path_list,
                        hash_algorithm=hash_alg,
                        local_download_dir=root,
                        s3_settings=self.s3_settings,
                        session=self.session,
                        progress_tracker=progress_tracker,
                        file_conflict_resolution=file_conflict_resolution,
                    )
                    downloaded_files_paths_by_root[root].extend(downloaded_files_paths)
        except AssetSyncCancelledError:
            downloaded_files = progress_tracker.processed_files
            raise AssetSyncCancelledError(
                "Download cancelled. "
                f"(Downloaded {downloaded_files} file{'' if downloaded_files == 1 else 's'} before cancellation.)"
            )

        progress_tracker.total_time = time.perf_counter() - start_time

        return progress_tracker.get_download_summary_statistics(downloaded_files_paths_by_root)


class OutputDownloader(_BaseFilterableDownloader):
    """
    Handler for downloading all output files from the given job, with optional step and task-level granularity.
    If no session is provided the default credentials path will be used, see:
    https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html#configuring-credentials

    Path mapping for cross-OS downloads is handled at the CLI layer via set_root_path(),
    consistent with how queue sync-output applies path mapping externally.
    """

    def __init__(
        self,
        s3_settings: JobAttachmentS3Settings,
        farm_id: str,
        queue_id: str,
        job_id: str,
        step_id: Optional[str] = None,
        task_id: Optional[str] = None,
        session_action_id: Optional[str] = None,
        session: Optional[boto3.Session] = None,
        include_filters: Optional[list[str]] = None,
    ) -> None:
        initial = get_job_output_paths_by_asset_root(
            s3_settings=s3_settings,
            farm_id=farm_id,
            queue_id=queue_id,
            job_id=job_id,
            step_id=step_id,
            task_id=task_id,
            session_action_id=session_action_id,
            session=session,
        )
        super().__init__(s3_settings, initial, session, include_filters, "output")


class InputDownloader(_BaseFilterableDownloader):
    """
    Handler for downloading all input files from a given job, with optional include filtering.

    Uses get_job_input_paths_by_asset_root() to fetch input manifests from the job's
    attachments metadata. Inputs are job-level (no step/task scoping).
    """

    def __init__(
        self,
        s3_settings: JobAttachmentS3Settings,
        attachments: Attachments,
        session: Optional[boto3.Session] = None,
        include_filters: Optional[list[str]] = None,
    ) -> None:
        initial = get_job_input_paths_by_asset_root(
            s3_settings=s3_settings,
            attachments=attachments,
            session=session,
        )
        super().__init__(s3_settings, initial, session, include_filters, "input")


def _get_manifests_by_session_action_id(
    s3_settings: JobAttachmentS3Settings,
    farm_id: str,
    queue_id: str,
    job_id: str,
    step_id: str,
    task_id: str,
    session_action_id: str,
    session: Optional[boto3.Session],
) -> dict[str, list[BaseAssetManifest]]:
    """
    Get manifests for a specific session action ID by searching S3 paths containing the session action ID.

    When session action ID is known, we don't need to search for the "latest" session action based on
    timestamp prefix (which comes from WorkerAgent and can't be trusted). However, we still can't
    directly access the outputs because the S3 path contains an unknown timestamp prefix before the
    session action ID (e.g., .../step_id/task_id/20241225T120000_sessionaction_id/).

    For task-based paths, searches in the task folder first (...job_id/step_id/task_id/) for efficiency.
    This approach is more correct than searching by timestamp prefix since latestSessionActionId is
    typically obtained from GetTask API, guaranteeing the latest outputs.
    For chunked steps, when no task-based manifests found, falls back to step folder (...job_id/step_id/).
    """
    outputs: dict[str, list[BaseAssetManifest]] = defaultdict(list)

    def get_manifests_by_regex(manifest_prefix: str) -> List[str]:
        """Get manifest keys matching the session action ID using regex search."""
        all_contents = _list_s3_objects_with_error_handling(
            s3_settings.s3BucketName, manifest_prefix, session
        )
        manifests_keys = []
        regex_pattern = re.compile(rf".*{re.escape(session_action_id)}.*output.*")
        for content in all_contents:
            if regex_pattern.search(content["Key"]):
                manifests_keys.append(content["Key"])
        return manifests_keys

    # Try task-specific prefix first for efficiency
    task_prefix = _get_output_manifest_prefix(
        s3_settings, farm_id, queue_id, job_id, step_id, task_id
    )

    manifests_keys: Optional[List[str]] = None
    try:
        manifests_keys = get_manifests_by_regex(task_prefix)
    except JobAttachmentsError:
        pass  # Unable to find manifests under task prefix.

    # If no manifests found at task level, fall back to step level
    if not manifests_keys:
        step_prefix = _get_output_manifest_prefix(s3_settings, farm_id, queue_id, job_id, step_id)
        try:
            manifests_keys = get_manifests_by_regex(step_prefix)
        except JobAttachmentsError:
            return outputs

    # Download all found manifests
    with concurrent.futures.ThreadPoolExecutor(max_workers=S3_DOWNLOAD_MAX_CONCURRENCY) as executor:
        futures = [
            executor.submit(
                get_asset_root_and_manifest_from_s3,
                key,
                s3_settings.s3BucketName,
                session,
            )
            for key in manifests_keys
        ]
        for i, future in enumerate(futures):
            asset_root, manifest = future.result()
            if not asset_root:
                raise MissingAssetRootError(
                    f"Failed to get asset root from metadata of output manifest: {manifests_keys[i]}"
                )
            outputs[asset_root].append(manifest)

    return outputs

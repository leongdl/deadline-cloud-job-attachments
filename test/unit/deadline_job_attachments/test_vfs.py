# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Tests for the Asset Synching class for task-level attachments."""

import itertools
import os
import signal
import stat
import sys
from pathlib import Path
import subprocess
import threading
from typing import Union
from unittest.mock import Mock, patch, call, MagicMock

import pytest

import deadline
from deadline.job_attachments.asset_sync import AssetSync
from deadline.job_attachments.exceptions import (
    PathOutsideDirectoryError,
    SystemCommandNotFoundError,
    VFSExecutableMissingError,
    VFSFailedToMountError,
    VFSLaunchScriptMissingError,
)
from deadline.job_attachments import vfs as vfs_module
from deadline.job_attachments.download import handle_existing_vfs
from deadline.job_attachments.models import JobAttachmentS3Settings
from deadline.job_attachments.vfs import (
    VFSProcessManager,
    DEADLINE_VFS_ENV_VAR,
    DEADLINE_VFS_CACHE_ENV_VAR,
    DEADLINE_VFS_EXECUTABLE,
    DEADLINE_VFS_EXECUTABLE_SCRIPT,
    DEADLINE_VFS_INSTALL_PATH,
    DEADLINE_VFS_PID_FILE_NAME,
    DEADLINE_MANIFEST_GROUP_READ_PERMS,
    VFS_LOGS_FOLDER_IN_SESSION,
    VFS_MANIFEST_FOLDER_IN_SESSION,
    _SUDO_SEARCH_DIRECTORIES,
    _find_sudo,
)

TEST_SUDO_PATH = "/usr/bin/sudo"


@pytest.fixture(autouse=True)
def stub_find_sudo():
    """Use a fixed sudo path so tests do not depend on the host having sudo installed."""
    with patch(
        f"{deadline.__package__}.job_attachments.vfs._find_sudo",
        return_value=TEST_SUDO_PATH,
    ):
        yield


# TODO: Remove the skip once we support Windows for AssetSync
@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
class TestVFSProcessmanager:
    @pytest.fixture(autouse=True)
    def setup_and_teardown(
        self,
        request,
        create_s3_bucket,
        default_job_attachment_s3_settings: JobAttachmentS3Settings,
        default_asset_sync: AssetSync,
    ):
        """
        Setup the default queue and s3 bucket for all asset tests.
        Mark test with `no_setup` if you don't want this setup to run.
        After test completes, reset all static VFSProcessManager fields
        """
        if "no_setup" in request.keywords:
            return

        create_s3_bucket(bucket_name=default_job_attachment_s3_settings.s3BucketName)
        self.default_asset_sync = default_asset_sync
        self.s3_settings = default_job_attachment_s3_settings

        yield

        # reset VFSProcessManager fields
        VFSProcessManager.exe_path = None
        VFSProcessManager.launch_script_path = None
        VFSProcessManager.library_path = None
        VFSProcessManager.cwd_path = None

    def test_build_launch_command(
        self,
        tmp_path: Path,
    ):
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        test_os_user = "test-user"
        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        test_executable = os.environ[DEADLINE_VFS_ENV_VAR] + DEADLINE_VFS_EXECUTABLE_SCRIPT

        expected_launch_command = [
            TEST_SUDO_PATH,
            "-E",
            "-u",
            test_os_user,
            test_executable,
            local_root,
            "-f",
            "--clienttype=deadline",
            f"--bucket={self.s3_settings.s3BucketName}",
            f"--manifest={manifest_path}",
            f"--region={os.environ['AWS_DEFAULT_REGION']}",
            "-oallow_other",
        ]
        with patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
            return_value=True,
        ):
            launch_command = process_manager.build_launch_command(mount_point=local_root)
            assert isinstance(launch_command, list)
            assert launch_command == expected_launch_command

        # Create process manager with CAS prefix and a cache path so both optional
        # flags are exercised as single argv tokens.
        test_CAS_prefix: str = "test_prefix"
        test_cache_path: str = f"{session_dir}/cache"
        process_manager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
            cas_prefix=test_CAS_prefix,
            asset_cache_path=test_cache_path,
        )

        # intermediate cleanup
        VFSProcessManager.launch_script_path = None

        expected_launch_command = [
            TEST_SUDO_PATH,
            "-E",
            "-u",
            test_os_user,
            test_executable,
            local_root,
            "-f",
            "--clienttype=deadline",
            f"--bucket={self.s3_settings.s3BucketName}",
            f"--manifest={manifest_path}",
            f"--region={os.environ['AWS_DEFAULT_REGION']}",
            "-oallow_other",
            f"--casprefix={test_CAS_prefix}",
            f"--cachedir={test_cache_path}",
        ]
        with patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
            return_value=True,
        ):
            launch_command = process_manager.build_launch_command(mount_point=local_root)
            assert isinstance(launch_command, list)
            assert launch_command == expected_launch_command

    def test_build_launch_command_keeps_special_characters_in_one_argument(
        self,
        tmp_path: Path,
    ):
        """Paths with spaces or special characters are passed through unchanged."""
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
        session_dir: str = str(tmp_path)
        manifest_path: str = f"{session_dir}/manifest.json"
        test_os_user = "test-user"
        test_executable = os.environ[DEADLINE_VFS_ENV_VAR] + DEADLINE_VFS_EXECUTABLE_SCRIPT

        mount_point: str = "/tmp/asset root/it's $name; a&b `c`"
        cas_prefix: str = "prefix with space;$x`y`"

        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=mount_point,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
            cas_prefix=cas_prefix,
        )

        # intermediate cleanup
        VFSProcessManager.launch_script_path = None

        with patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
            return_value=True,
        ):
            launch_command = process_manager.build_launch_command(mount_point=mount_point)

        assert launch_command == [
            TEST_SUDO_PATH,
            "-E",
            "-u",
            test_os_user,
            test_executable,
            mount_point,
            "-f",
            "--clienttype=deadline",
            f"--bucket={self.s3_settings.s3BucketName}",
            f"--manifest={manifest_path}",
            f"--region={os.environ['AWS_DEFAULT_REGION']}",
            "-oallow_other",
            f"--casprefix={cas_prefix}",
        ]

    def test_find_vfs_with_env_set(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        # verify which is only called when class path is not set
        with patch(f"{deadline.__package__}.job_attachments.vfs.shutil.which") as mock_which:
            mock_which.return_value = "/test/path"
            test_path: Union[os.PathLike, str] = process_manager.find_vfs()

            assert str(test_path) == "/test/path"
            test_path = process_manager.find_vfs()
            mock_which.assert_called_once()

            # Reset VFS path and remove from PATH so other methods are checked
            mock_which.return_value = None
            VFSProcessManager.exe_path = None

            with patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists"
            ) as mock_path_exists:
                mock_path_exists.return_value = False

                with pytest.raises(VFSExecutableMissingError):
                    process_manager.find_vfs()

                # Verify DEADLINE_VFS_ENV_VAR location is checked
                # Verify bin folder is checked as a last resort
                mock_path_exists.assert_has_calls(
                    [
                        call(os.environ[DEADLINE_VFS_ENV_VAR] + f"/bin/{DEADLINE_VFS_EXECUTABLE}"),
                        call(os.path.join(os.getcwd(), f"bin/{DEADLINE_VFS_EXECUTABLE}")),
                    ]
                )

    def test_find_vfs_with_deadline_env_set(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        # verify which is only called when class path is not set
        with patch(f"{deadline.__package__}.job_attachments.vfs.shutil.which") as mock_which:
            mock_which.return_value = "/test/path"
            test_path: Union[os.PathLike, str] = process_manager.find_vfs()

            assert str(test_path) == "/test/path"
            test_path = process_manager.find_vfs()
            mock_which.assert_called_once()

            # Reset VFS path and remove from PATH so other methods are checked
            mock_which.return_value = None
            VFSProcessManager.exe_path = None

            with patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists"
            ) as mock_path_exists:
                mock_path_exists.return_value = False

                with pytest.raises(VFSExecutableMissingError):
                    process_manager.find_vfs()

                # Verify DEADLINE_VFS_ENV_VAR location is checked
                # Verify bin folder is checked as a last resort
                mock_path_exists.assert_has_calls(
                    [
                        call(os.environ[DEADLINE_VFS_ENV_VAR] + f"/bin/{DEADLINE_VFS_EXECUTABLE}"),
                        call(os.path.join(os.getcwd(), f"bin/{DEADLINE_VFS_EXECUTABLE}")),
                    ]
                )

    def find_vfs_with_env_not_set(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        bin_check = os.path.join(os.getcwd(), f"bin/{DEADLINE_VFS_EXECUTABLE}")

        # verify which is only called when class path is not set
        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.shutil.which",
                return_value=None,
            ) as mock_which,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
                side_effect=lambda x: True if x == bin_check else False,
            ) as mock_path_exists,
        ):
            test_path: Union[os.PathLike, str] = process_manager.find_vfs()
            assert str(test_path) == bin_check

            test_path = process_manager.find_vfs()
            mock_which.assert_called_once()
            assert mock_path_exists.call_count == 2

    def test_find_library_path(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        with patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs"
        ) as mock_find_vfs:
            mock_find_vfs.return_value = "/test/directory/path"
            library_path: Union[os.PathLike, str] = process_manager.get_library_path()

            assert str(library_path) == "/test/lib"

            process_manager.get_library_path()

            mock_find_vfs.assert_called_once()

    def test_find_vfs_launch_script_with_env_set(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        vfs_test_path = str((Path(__file__) / "deadline_vfs").resolve())
        os.environ[DEADLINE_VFS_ENV_VAR] = vfs_test_path

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        with patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists"
        ) as mock_os_path_exists:
            mock_os_path_exists.return_value = True
            deadline_vfs_launch_script_path: Union[os.PathLike, str] = (
                process_manager.find_vfs_launch_script()
            )
            assert (
                str(deadline_vfs_launch_script_path)
                == vfs_test_path + DEADLINE_VFS_EXECUTABLE_SCRIPT
            )

            process_manager.find_vfs_launch_script()

            mock_os_path_exists.assert_called_once()

            VFSProcessManager.launch_script_path = None
            mock_os_path_exists.return_value = False

            with pytest.raises(VFSLaunchScriptMissingError):
                process_manager.find_vfs_launch_script()

    def test_find_vfs_launch_script_with_env_not_set(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        # Note that env variable not set
        if DEADLINE_VFS_ENV_VAR in os.environ:
            os.environ.pop(DEADLINE_VFS_ENV_VAR)

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        with patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists"
        ) as mock_os_path_exists:
            mock_os_path_exists.return_value = True
            deadline_vfs_launch_script_path: Union[os.PathLike, str] = (
                process_manager.find_vfs_launch_script()
            )

            # Will return preset vfs install path with exe script path appended since env is not set
            assert (
                str(deadline_vfs_launch_script_path)
                == DEADLINE_VFS_INSTALL_PATH + DEADLINE_VFS_EXECUTABLE_SCRIPT
            )

            process_manager.find_vfs_launch_script()
            mock_os_path_exists.assert_called_once()

            VFSProcessManager.launch_script_path = None
            mock_os_path_exists.return_value = False

            with pytest.raises(VFSLaunchScriptMissingError):
                process_manager.find_vfs_launch_script()

    def test_create_mount_point(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())

        # Create process manager without CAS prefix
        process_manager: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        # Verify mount point is created and others have rwx access to it
        process_manager.create_mount_point(local_root)
        assert os.path.exists(local_root)
        assert bool(os.stat(local_root).st_mode & stat.S_IROTH)
        assert bool(os.stat(local_root).st_mode & stat.S_IWOTH)
        assert bool(os.stat(local_root).st_mode & stat.S_IXOTH)

    def test_pids_recorded_and_killed(
        self,
        tmp_path: Path,
    ):
        session_dir: str = str(tmp_path)
        dest_dir1: str = "assetroot-27bggh78dd2b568ab123"
        local_root1: str = f"{session_dir}/{dest_dir1}"
        manifest_path1: str = f"{local_root1}/manifest.json"
        dest_dir2: str = "assetroot-27bggh78dd23131d221"
        local_root2: str = f"{session_dir}/{dest_dir2}"
        manifest_path2: str = f"{local_root2}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
        test_pid1 = 12345
        test_pid2 = 67890
        test_os_user = "test-user"
        # Create process managers
        process_manager1: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path1,
            mount_point=local_root1,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )
        process_manager2: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path2,
            mount_point=local_root2,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
                return_value="/test/directory/path",
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen",
            ) as mock_popen,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.wait_for_mount",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run"
            ) as mock_subprocess_run,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.get_launch_environ",
                return_value=os.environ,
            ),
        ):
            # start first mock VFS process
            mock_subprocess = MagicMock()
            mock_subprocess.pid = test_pid1
            mock_popen.return_value = mock_subprocess
            process_manager1.start(tmp_path)

            # start second mock VFS process
            mock_subprocess.pid = test_pid2
            process_manager2.start(tmp_path)

            # verify the pids were written to the correct location
            pid_file_path = (tmp_path / DEADLINE_VFS_PID_FILE_NAME).resolve()
            with open(pid_file_path, "r") as pid_file:
                pid_file_contents = pid_file.readlines()
                assert f"{local_root1}:{test_pid1}:{manifest_path1}\n" in pid_file_contents
                assert f"{local_root2}:{test_pid2}:{manifest_path2}\n" in pid_file_contents

            assert os.path.exists(local_root1)
            assert os.path.exists(local_root2)

            VFSProcessManager.kill_all_processes(tmp_path, os_user=test_os_user)
            # Verify all mounts were killed
            mock_subprocess_run.assert_has_calls(
                [
                    call(
                        VFSProcessManager.get_shutdown_args(local_root1, test_os_user),
                        check=True,
                        timeout=vfs_module._FUSERMOUNT_TIMEOUT_SECONDS,
                    ),
                    call(
                        VFSProcessManager.get_shutdown_args(local_root2, test_os_user),
                        check=True,
                        timeout=vfs_module._FUSERMOUNT_TIMEOUT_SECONDS,
                    ),
                ],
                any_order=True,
            )
            with pytest.raises(FileNotFoundError):
                open(pid_file_path, "r")

    def test_process_output_captured(
        self,
        tmp_path: Path,
    ):
        # Test to verify the spawned process output is captured and redirected to log.info

        session_dir: str = str(tmp_path)
        dest_dir1: str = "assetroot-27bggh78dd2b568ab123"
        local_root1: str = f"{session_dir}/{dest_dir1}"
        manifest_path1: str = f"{local_root1}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
        test_pid1 = 12345

        # Create process managers
        process_manager1: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path1,
            mount_point=local_root1,
            os_user="test-user",
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        # start() refuses to launch over an existing mount, so is_mount reports none.
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=False),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
                return_value="/test/directory/path",
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen",
            ) as mock_popen,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.wait_for_mount",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
                return_value=True,
            ),
            patch(f"{deadline.__package__}.job_attachments.vfs.log") as mock_logger,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.get_launch_environ",
                return_value=os.environ,
            ),
        ):
            call_count = 0
            exception_count = 0
            signal = threading.Semaphore(0)

            # Intercept the logging
            def mock_log(str):
                nonlocal call_count
                if str == "a" or str == "b" or str == "c":
                    call_count += 1

            def mock_exception(str):
                nonlocal exception_count
                nonlocal signal
                exception_count += 1
                signal.release()

            # Create a series of mock outputs and signal completion at the end
            def mock_output():
                yield "a".encode("utf-8")
                yield "b".encode("utf-8")
                yield "c".encode("utf-8")
                yield Exception("Test Exception")

            mock_logger.info = Mock(side_effect=mock_log)
            mock_logger.exception = Mock(side_effect=mock_exception)

            mock_subprocess = MagicMock()
            mock_subprocess.pid = test_pid1
            mock_subprocess.stdout = mock_output()
            mock_popen.return_value = mock_subprocess

            # Start the process and wait for our signal to indicate all the outputs have been read
            process_manager1.start(tmp_path)

            # Wait for *up to* 60 seconds at most for the mock outputs to be read by the thread.
            # This should never take that long and failing the timeout should indicate something is wrong.
            assert signal.acquire(blocking=True, timeout=60)

            # Verify all output was logged
            assert call_count == 3
            assert exception_count == 1

    def test_pids_file_behavior(
        self,
        tmp_path: Path,
    ):
        # Test to verify the spawned process output is captured and redirected to log.info

        session_dir: str = str(tmp_path)
        dest_dir1: str = "assetroot-27bggh78dd2b568ab123"
        local_root1: str = f"{session_dir}/{dest_dir1}"
        dest_dir2: str = "assetroot-27bggh78dd23131d221"
        local_root2: str = f"{session_dir}/{dest_dir2}"
        manifest_dir = tmp_path / VFS_MANIFEST_FOLDER_IN_SESSION
        manifest_dir.mkdir()
        manifest_path1 = str(manifest_dir / "manifest1.json")
        manifest_path2 = str(manifest_dir / "manifest2.json")
        Path(manifest_path1).write_text("{}")
        Path(manifest_path2).write_text("{}")
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
        test_pid1 = 12345
        test_pid2 = 67890
        test_os_user = "test-user"

        # Create process managers
        process_manager1: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path1,
            mount_point=local_root1,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )
        process_manager2: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path2,
            mount_point=local_root2,
            os_user=test_os_user,
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
                return_value="/test/directory/path",
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen",
            ) as mock_popen,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.wait_for_mount",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run"
            ) as mock_subprocess_run,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.get_launch_environ",
                return_value=os.environ,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager._is_mount",
                # A mount point is mounted once its VFS has been launched, so start()'s
                # check against launching over an existing mount passes for each start.
                side_effect=lambda path, timeout_result=False: any(
                    str(path) in str(launch) for launch in mock_popen.call_args_list
                ),
            ),
        ):
            # start first mock VFS process
            mock_subprocess = MagicMock()
            mock_subprocess.pid = test_pid1
            mock_popen.return_value = mock_subprocess
            process_manager1.start(tmp_path)

            # Verify only the first processes' pid is written
            assert VFSProcessManager._get_manifest_path_for_mount(
                session_dir=tmp_path, mount_point=local_root1
            ) == Path(manifest_path1)
            assert not VFSProcessManager._get_manifest_path_for_mount(
                session_dir=tmp_path, mount_point=local_root2
            )

            # start second mock VFS process
            mock_subprocess.pid = test_pid2
            process_manager2.start(tmp_path)

            # Verify both pids are written
            assert VFSProcessManager._get_manifest_path_for_mount(
                session_dir=tmp_path, mount_point=local_root1
            ) == Path(manifest_path1)
            assert VFSProcessManager._get_manifest_path_for_mount(
                session_dir=tmp_path, mount_point=local_root2
            ) == Path(manifest_path2)

            # Verify killing process 1 removes pid entry
            assert VFSProcessManager.kill_process_at_mount(
                session_dir=tmp_path, mount_point=local_root1, os_user=test_os_user
            )
            mock_subprocess_run.assert_called_with(
                VFSProcessManager.get_shutdown_args(local_root1, test_os_user),
                check=True,
                timeout=vfs_module._FUSERMOUNT_TIMEOUT_SECONDS,
            )
            assert not VFSProcessManager._get_manifest_path_for_mount(
                session_dir=tmp_path, mount_point=local_root1
            )
            assert VFSProcessManager._get_manifest_path_for_mount(
                session_dir=tmp_path, mount_point=local_root2
            ) == Path(manifest_path2)

            VFSProcessManager.kill_all_processes(tmp_path, os_user=test_os_user)

            mock_subprocess_run.assert_has_calls(
                [
                    call(
                        VFSProcessManager.get_shutdown_args(local_root1, test_os_user),
                        check=True,
                        timeout=vfs_module._FUSERMOUNT_TIMEOUT_SECONDS,
                    ),
                    call(
                        VFSProcessManager.get_shutdown_args(local_root2, test_os_user),
                        check=True,
                        timeout=vfs_module._FUSERMOUNT_TIMEOUT_SECONDS,
                    ),
                ],
                any_order=True,
            )

    def test_manifest_group_set(
        self,
        tmp_path: Path,
    ):
        # Test to verify group ownership of the manifest is set properly on startup

        session_dir: str = str(tmp_path)
        dest_dir: str = "assetroot-27bggh78dd2b568ab123"
        local_root: str = f"{session_dir}/{dest_dir}"
        manifest_path: str = f"{local_root}/manifest.json"
        os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
        test_os_user = "test-user"
        test_os_group = "test-group"

        Path(local_root).mkdir(parents=True, exist_ok=True)
        Path(manifest_path).write_text("{}")

        # Create process manager
        process_manager1: VFSProcessManager = VFSProcessManager(
            asset_bucket=self.s3_settings.s3BucketName,
            region=os.environ["AWS_DEFAULT_REGION"],
            manifest_path=manifest_path,
            mount_point=local_root,
            os_user=test_os_user,
            os_group=test_os_group,
            os_env_vars={"AWS_PROFILE": "test-profile"},
        )

        real_open = os.open

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
                return_value="/test/directory/path",
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen",
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.wait_for_mount",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
                return_value=True,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs._resolve_gid_for_group",
                return_value=1234,
            ) as mock_resolve_gid,
            patch(
                f"{deadline.__package__}.job_attachments.vfs._open_directory_no_untrusted_symlinks",
                side_effect=lambda *args, **kwargs: (real_open(local_root, os.O_RDONLY), False),
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.fchown",
            ) as mock_fchown,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.os.fchmod",
            ) as mock_fchmod,
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.run"),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.get_launch_environ",
                return_value=os.environ,
            ),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager._is_mount",
                # Not mounted before start(), mounted afterwards.
                side_effect=itertools.chain([False], itertools.repeat(True)),
            ),
        ):
            process_manager1.start(tmp_path)

            # The ownership/mode change must be applied to the descriptor opened for
            # the manifest, not through a path-based chown/chmod.
            mock_resolve_gid.assert_called_once_with(test_os_group)
            mock_fchown.assert_called_once()
            fchown_args = mock_fchown.call_args.args
            assert fchown_args[1:] == (-1, 1234)
            mock_fchmod.assert_called_once()
            fchmod_args = mock_fchmod.call_args.args
            assert fchmod_args[1] == DEADLINE_MANIFEST_GROUP_READ_PERMS


@pytest.mark.parametrize("vfs_cache_enabled", [True, False])
def test_launch_environment_has_expected_settings(
    tmp_path: Path,
    vfs_cache_enabled: bool,
):
    # Test to verify when retrieving the launch environment it does not contain os.environ variables (Unless passed in),
    # it DOES contain the VFSProcessManager's environment variables, and aws configuration variables aren't modified
    session_dir: str = str(tmp_path)
    test_mount: str = f"{session_dir}/test_mount"
    manifest_path1: str = f"{session_dir}/manifests/some_manifest.json"
    os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
    if vfs_cache_enabled:
        os.environ[DEADLINE_VFS_CACHE_ENV_VAR] = "V0"
    else:
        os.environ.pop(DEADLINE_VFS_CACHE_ENV_VAR, None)

    provided_vars = {
        "VFS_ENV_VAR": "test-vfs-env-var",
        "AWS_PROFILE": "test-profile",
        "AWS_CONFIG_FILE": "test-config",
        "AWS_SHARED_CREDENTIALS_FILE": "test-credentials",
    }
    # Create process managers
    process_manager: VFSProcessManager = VFSProcessManager(
        asset_bucket="test-bucket",
        region="test-region",
        manifest_path=manifest_path1,
        mount_point=test_mount,
        os_user="test-user",
        os_env_vars=provided_vars,
    )

    # Provided environment variables are passed through
    with patch(
        f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
        return_value="/test/directory/path",
    ):
        launch_env = process_manager.get_launch_environ()

    for key, value in provided_vars.items():
        assert launch_env.get(key) == value

    if vfs_cache_enabled:
        assert launch_env.get(DEADLINE_VFS_CACHE_ENV_VAR) == "V0"
    else:
        assert launch_env.get(DEADLINE_VFS_CACHE_ENV_VAR) is None

    # Base environment variables are not passed through
    assert not launch_env.get(DEADLINE_VFS_ENV_VAR)


def test_wait_for_mount_timeout_returns_false(tmp_path: Path):
    with (
        patch.object(VFSProcessManager, "_is_mount", return_value=False),
        patch.object(VFSProcessManager, "print_log_end") as mock_print_log_end,
    ):
        assert not VFSProcessManager.wait_for_mount(
            mount_path="/test/mount",
            session_dir=tmp_path,
            mount_wait_seconds=0,
        )

    mock_print_log_end.assert_not_called()


def test_print_log_end_uses_captured_process_output(tmp_path: Path, caplog):
    with patch("builtins.open") as mock_open:
        VFSProcessManager.print_log_end(tmp_path)

    mock_open.assert_not_called()
    assert "VFS diagnostics are available through captured process output" in caplog.text


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
def test_vfs_launched_in_session_folder(
    tmp_path: Path,
):
    # Test to verify the cwd of launched vfs is the session folder

    session_dir: str = str(tmp_path)
    dest_dir: str = "assetroot-cwdtest"
    local_root: str = f"{session_dir}/{dest_dir}"
    manifest_path: str = f"{local_root}/manifest.json"
    os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())

    # Create process manager
    process_manager: VFSProcessManager = VFSProcessManager(
        asset_bucket="test-bucket",
        region="test-region",
        manifest_path=manifest_path,
        mount_point=local_root,
        os_user="test-user",
        os_env_vars={"AWS_PROFILE": "test-profile"},
    )

    with (
        # start() refuses to launch over an existing mount.
        patch.object(VFSProcessManager, "_is_mount", return_value=False),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
            return_value="/test/directory/path",
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen",
        ) as mock_popen,
        patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.wait_for_mount",
            return_value=True,
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
            return_value=True,
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.get_launch_environ",
            return_value=os.environ,
        ),
    ):
        process_manager.start(tmp_path)

        launch_command = process_manager.build_launch_command(mount_point=local_root)
        launch_env = process_manager.get_launch_environ()

        assert isinstance(launch_command, list)
        mock_popen.assert_called_once_with(
            args=launch_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=session_dir,  # Was the session folder used as cwd
            env=launch_env,
        )


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
def test_vfs_has_expected_logs_folder(
    tmp_path: Path,
):
    # Test to verify the expected logs folder is returned

    session_dir: str = str(tmp_path)
    dest_dir: str = "assetroot-logsdirtest"
    local_root: str = f"{session_dir}/{dest_dir}"
    manifest_path: str = f"{local_root}/manifest.json"
    os.environ[DEADLINE_VFS_ENV_VAR] = str((Path(__file__) / "deadline_vfs").resolve())
    expected_logs_folder = tmp_path / VFS_LOGS_FOLDER_IN_SESSION

    # Create process manager
    process_manager: VFSProcessManager = VFSProcessManager(
        asset_bucket="test-bucket",
        region="test-region",
        manifest_path=manifest_path,
        mount_point=local_root,
        os_user="test-user",
        os_env_vars={"AWS_PROFILE": "test-profile"},
    )

    assert VFSProcessManager.logs_folder_path(tmp_path) == expected_logs_folder

    with (
        # start() refuses to launch over an existing mount.
        patch.object(VFSProcessManager, "_is_mount", return_value=False),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs",
            return_value="/test/directory/path",
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen",
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.wait_for_mount",
            return_value=True,
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.os.path.exists",
            return_value=True,
        ),
        patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.get_launch_environ",
            return_value=os.environ,
        ),
    ):
        process_manager.start(tmp_path)

        assert process_manager.get_logs_folder() == expected_logs_folder


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
class TestFindSudo:
    SEARCH_DIRECTORIES = f"{deadline.__package__}.job_attachments.vfs._SUDO_SEARCH_DIRECTORIES"

    @staticmethod
    def make_sudo(directory: Path, mode: int = 0o755) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        sudo = directory / "sudo"
        sudo.write_text("#!/bin/sh\n")
        sudo.chmod(mode)
        return str(sudo)

    def test_returns_sudo_from_the_first_directory_that_has_it(self, tmp_path: Path):
        empty = tmp_path / "empty"
        empty.mkdir()
        expected = self.make_sudo(tmp_path / "second")
        self.make_sudo(tmp_path / "third")

        directories = (str(empty), str(tmp_path / "second"), str(tmp_path / "third"))
        with patch(self.SEARCH_DIRECTORIES, directories):
            assert _find_sudo() == expected

    def test_skips_a_sudo_that_is_not_executable(self, tmp_path: Path):
        self.make_sudo(tmp_path / "first", mode=0o644)
        expected = self.make_sudo(tmp_path / "second")

        directories = (str(tmp_path / "first"), str(tmp_path / "second"))
        with patch(self.SEARCH_DIRECTORIES, directories):
            assert _find_sudo() == expected

    def test_does_not_use_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("PATH", str(Path(self.make_sudo(tmp_path / "on_path")).parent))
        empty = tmp_path / "empty"
        empty.mkdir()

        with patch(self.SEARCH_DIRECTORIES, (str(empty),)):
            with pytest.raises(SystemCommandNotFoundError, match="sudo was not found"):
                _find_sudo()

    def test_not_found_error_is_a_file_not_found_error(self):
        assert issubclass(SystemCommandNotFoundError, FileNotFoundError)

    def test_searches_the_nixos_wrapper_directory_before_usr_bin(self):
        assert _SUDO_SEARCH_DIRECTORIES.index("/run/wrappers/bin") < _SUDO_SEARCH_DIRECTORIES.index(
            "/usr/bin"
        )

    def test_unmount_command_uses_the_resolved_sudo(self, tmp_path: Path):
        link_dir = tmp_path / "link"
        link_dir.mkdir()
        (link_dir / "fusermount3").touch()

        with patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager.find_vfs_link_dir",
            return_value=str(link_dir),
        ):
            shutdown_args = VFSProcessManager.get_shutdown_args("/mnt/asset-root", "test-user")

        assert shutdown_args == [
            TEST_SUDO_PATH,
            "-u",
            "test-user",
            str(link_dir / "fusermount3"),
            "-u",
            "/mnt/asset-root",
        ]


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
class TestVfsPidFileSecurity:
    """The VFS pid file and manifest path are job-writable and must not be trusted."""

    def _make_session(self, tmp_path: Path) -> Path:
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        return session_dir

    def test_symlinked_pid_file_does_not_touch_victim(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        victim = tmp_path / "victim"
        victim.write_text("do not touch\n")
        os.chmod(victim, 0o600)
        os.symlink(victim, session_dir / DEADLINE_VFS_PID_FILE_NAME)

        # All readers must refuse the symlink; none may truncate, delete, or write the
        # link target.
        VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")
        # The unsafe directory entry is removed; the link target is untouched.
        assert not (session_dir / DEADLINE_VFS_PID_FILE_NAME).exists()
        assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mnt") is None
        with patch(
            f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager._is_mount",
            return_value=True,
        ):
            assert (
                VFSProcessManager.kill_process_at_mount(session_dir, "/mnt", os_user="test-user")
                is False
            )

        assert victim.read_text() == "do not touch\n"
        assert stat.S_IMODE(os.lstat(victim).st_mode) == 0o600

    def test_fifo_pid_file_does_not_hang(self, tmp_path: Path):
        # The skipif mark already skips this on Windows; this guard tells mypy.
        if sys.platform == "win32":
            pytest.skip("POSIX only.")
        session_dir = self._make_session(tmp_path)
        os.mkfifo(session_dir / DEADLINE_VFS_PID_FILE_NAME)

        def _timeout(signum, frame):
            # RuntimeError, not TimeoutError: TimeoutError is an OSError, and an
            # except OSError in the code under test could swallow a blocking regression.
            raise RuntimeError("VFS pid-file operation blocked on a FIFO")

        old_handler = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, 3)
        try:
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")
            assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mnt") is None
            with patch(
                f"{deadline.__package__}.job_attachments.vfs.VFSProcessManager._is_mount",
                return_value=True,
            ):
                assert (
                    VFSProcessManager.kill_process_at_mount(
                        session_dir, "/mnt", os_user="test-user"
                    )
                    is False
                )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_start_does_not_create_through_symlinked_pid_file(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        victim = tmp_path / "victim"
        os.symlink(victim, session_dir / DEADLINE_VFS_PID_FILE_NAME)

        manager = VFSProcessManager(
            asset_bucket="bucket",
            region="us-west-2",
            manifest_path=str(tmp_path / "manifest.json"),
            mount_point=str(tmp_path / "mount"),
            os_user="test-user",
            os_env_vars={},
        )
        # start() refuses to launch over an existing mount, so is_mount reports none.
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=False),
            patch(
                f"{deadline.__package__}.job_attachments.vfs._find_sudo",
                return_value=TEST_SUDO_PATH,
            ),
            patch.object(VFSProcessManager, "set_manifest_owner"),
            patch.object(VFSProcessManager, "_create_mount_point"),
            patch.object(VFSProcessManager, "find_vfs_launch_script", return_value="/bin/true"),
            patch.object(VFSProcessManager, "get_launch_environ", return_value={}),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen") as mock_popen,
            patch.object(VFSProcessManager, "wait_for_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            mock_popen.return_value.pid = 12345
            with pytest.raises((OSError, PathOutsideDirectoryError)):
                manager.start(session_dir)

        assert not victim.exists()
        # A mount the pid file cannot record would outlive the session.
        mock_shutdown.assert_called_once_with(str(tmp_path / "mount"), "test-user", session_dir)

    def test_manifest_path_must_be_a_direct_child_of_manifest_dir(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        manifest_dir = session_dir / VFS_MANIFEST_FOLDER_IN_SESSION
        manifest_dir.mkdir()
        outside = tmp_path / "outside.json"
        outside.write_text("{}")
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME

        pid_file.write_text(f"/mount:123:{outside}\n")
        assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mount") is None
        # Even when a file with the same name is in the manifest directory.
        (manifest_dir / outside.name).write_text("{}")
        assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mount") is None
        (manifest_dir / outside.name).unlink()

        # A symlinked manifest inside the manifest directory is still refused.
        manifest_link = manifest_dir / "manifest.json"
        manifest_link.symlink_to(outside)
        pid_file.write_text(f"/mount:123:{manifest_link}\n")
        assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mount") is None
        assert outside.read_text() == "{}"

        # A hard-linked manifest is refused because it aliases another inode.
        manifest_link.unlink()
        os.link(outside, manifest_link)
        pid_file.write_text(f"/mount:123:{manifest_link}\n")
        assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mount") is None

        # A regular direct child is accepted.
        manifest_link.unlink()
        manifest_link.write_text("{}")
        pid_file.write_text(f"/mount:123:{manifest_link}\n")
        assert (
            VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mount") == manifest_link
        )


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
class TestVfsPidFileRobustness:
    """Round 3: the pid file is job-writable, so parsing must tolerate bad content."""

    def _make_session(self, tmp_path: Path) -> Path:
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        return session_dir

    def test_kill_process_at_mount_keeps_other_entries_on_separate_lines(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        mount_a, mount_b, mount_c = (str(session_dir / name) for name in ("a", "b", "c"))
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        pid_file.write_text(
            f"{mount_a}:111:/m/a.json\n"
            "\n"
            "not-a-valid-entry\n"
            f"{mount_b}:222:/m/b.json\n"
            f"{mount_c}:333:/m/c.json\n"
        )
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            assert VFSProcessManager.kill_process_at_mount(session_dir, mount_b, "test-user")

        mock_shutdown.assert_called_once_with(mount_b, "test-user", session_dir)
        assert pid_file.read_text() == f"{mount_a}:111:/m/a.json\n{mount_c}:333:/m/c.json\n"

    def test_kill_process_at_mount_preserves_two_remaining_entries(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        pid_file.write_text("/mnt/a:111:/m/a.json\n/mnt/b:222:/m/b.json\n")
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount"),
        ):
            assert not VFSProcessManager.kill_process_at_mount(session_dir, "/mnt/x", "test-user")

        assert pid_file.read_text() == "/mnt/a:111:/m/a.json\n/mnt/b:222:/m/b.json\n"

    def test_kill_all_processes_continues_after_a_shutdown_failure(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        mount_a, mount_b = str(session_dir / "a"), str(session_dir / "b")
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        pid_file.write_text(f"{mount_a}:111:/m/a.json\n\nbroken\n{mount_b}:222:/m/b.json\n")
        with patch.object(
            VFSProcessManager,
            "_shutdown_libfuse_mount",
            side_effect=[RuntimeError("fusermount3 exploded"), True],
        ) as mock_shutdown:
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        assert [c.args for c in mock_shutdown.call_args_list] == [
            (mount_a, "test-user", session_dir),
            (mount_b, "test-user", session_dir),
        ]
        assert not pid_file.exists()

    def test_shutdown_libfuse_mount_survives_called_process_error(self, tmp_path: Path):
        with (
            patch.object(VFSProcessManager, "get_shutdown_args", return_value=["fusermount3"]),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, ["fusermount3"]),
            ),
            patch.object(VFSProcessManager, "wait_for_mount", return_value=True) as mock_wait,
        ):
            assert VFSProcessManager._shutdown_libfuse_mount("/mnt/a", "test-user", tmp_path)
        mock_wait.assert_called_once_with("/mnt/a", tmp_path, mount_wait_seconds=60, expected=False)

    def test_get_manifest_path_skips_blank_and_malformed_lines(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        manifest_dir = session_dir / VFS_MANIFEST_FOLDER_IN_SESSION
        manifest_dir.mkdir()
        manifest = manifest_dir / "manifest.json"
        manifest.write_text("{}")
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            f"\n   \nonly:two\nnocolons\n/mount:123:{manifest}\n"
        )
        assert VFSProcessManager._get_manifest_path_for_mount(session_dir, "/mount") == manifest

    def test_missing_session_dir_is_handled_like_a_missing_pid_file(self, tmp_path: Path):
        missing = tmp_path / "no-such-session"
        VFSProcessManager.kill_all_processes(missing, os_user="test-user")
        assert VFSProcessManager._get_manifest_path_for_mount(missing, "/mnt") is None
        with patch.object(VFSProcessManager, "_is_mount", return_value=True):
            assert VFSProcessManager.kill_process_at_mount(missing, "/mnt", "test-user") is False
        assert not missing.exists()

    def test_start_tolerates_blank_and_malformed_pid_lines(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        other_mount = session_dir / "other"
        pid_file.write_text(f"\nbroken\n{other_mount}:1:/m/o.json\n/outside:2:/m/p.json\n")
        mount_point = str(tmp_path / "mount")
        manager = VFSProcessManager(
            asset_bucket="bucket",
            region="us-west-2",
            manifest_path=str(tmp_path / "manifest.json"),
            mount_point=mount_point,
            os_user="test-user",
            os_env_vars={},
        )
        # start() refuses to launch over an existing mount, so is_mount reports none.
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=False),
            patch(
                f"{deadline.__package__}.job_attachments.vfs._find_sudo",
                return_value=TEST_SUDO_PATH,
            ),
            patch.object(VFSProcessManager, "set_manifest_owner"),
            patch.object(VFSProcessManager, "_create_mount_point") as mock_create_mount_point,
            patch.object(VFSProcessManager, "find_vfs_launch_script", return_value="/bin/true"),
            patch.object(VFSProcessManager, "get_launch_environ", return_value={}),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen") as mock_popen,
            patch.object(VFSProcessManager, "wait_for_mount", return_value=True),
        ):
            mock_popen.return_value.pid = 12345
            manager.start(session_dir)

        # The mount point is created with the job identity, so links are checked.
        mock_create_mount_point.assert_called_once_with(mount_point, "test-user", None)
        # The mount is also recorded outside the job-writable pid file.
        assert VFSProcessManager._take_started_mounts(session_dir) == [mount_point]
        # Blank, malformed and out-of-session lines are dropped, as kill_process_at_mount
        # drops them.
        assert pid_file.read_text() == (
            f"{mount_point}:12345:{tmp_path / 'manifest.json'}\n{other_mount}:1:/m/o.json\n"
        )


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
class TestVfsPidFileRound4:
    """Round 4: the job-writable pid file must not inject options or cause unbounded work."""

    def _make_session(self, tmp_path: Path) -> Path:
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        return session_dir

    def test_is_mount_ends_option_parsing_before_the_path(self):
        with patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.run") as mock_run:
            mock_run.return_value.returncode = 1
            assert not VFSProcessManager._is_mount("--poll")
        mock_run.assert_called_once_with(
            ["findmnt", "--", "--poll"], timeout=vfs_module._FINDMNT_TIMEOUT_SECONDS
        )

    def test_kill_all_processes_ignores_option_like_and_outside_entries(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            "--poll:1:x\n" + "/:1:x\n" * 50 + f"{session_dir}:1:x\nrelative/mnt:1:x\n"
        )
        with (
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.run") as mock_run,
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        mock_shutdown.assert_not_called()
        mock_run.assert_not_called()

    def test_shutdown_never_passes_an_option_like_mount_point(self, tmp_path: Path):
        """End to end through shutdown_libfuse_mount: no argv element is a pid-file option."""
        session_dir = self._make_session(tmp_path)
        mount = str(session_dir / "mnt")
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            f"--poll:1:x\n/:1:x\n/:1:x\n{mount}:2:y\n"
        )
        with (
            patch.object(VFSProcessManager, "get_shutdown_args", side_effect=lambda m, u: [m]),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.run") as mock_run,
            patch(f"{deadline.__package__}.job_attachments.vfs.time.sleep"),
        ):
            mock_run.return_value.returncode = 1
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        argvs = [c.args[0] for c in mock_run.call_args_list]
        assert argvs == [[mount], ["findmnt", "--", mount]]
        assert not any(arg == "--poll" or arg == "/" for argv in argvs for arg in argv)

    def test_kill_all_processes_deduplicates_and_caps_entries(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        lines = [f"{session_dir / f'm{i}'}:{i}:x" for i in range(100)]
        lines[1:1] = [lines[0]] * 10
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text("\n".join(lines) + "\n")
        with patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown:
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        mounts = [c.args[0] for c in mock_shutdown.call_args_list]
        assert len(mounts) == vfs_module._MAX_PID_FILE_ENTRIES
        assert len(set(mounts)) == len(mounts)
        assert mounts[0] == str(session_dir / "m0")

    def test_kill_all_processes_bounds_the_total_wait(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            "".join(f"{session_dir / f'm{i}'}:{i}:x\n" for i in range(10))
        )
        clock = {"now": 1000.0}

        def slow_shutdown(mount, user, session, mount_wait_seconds):
            clock["now"] += mount_wait_seconds
            return False

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.time.monotonic",
                side_effect=lambda: clock["now"],
            ),
            patch.object(
                VFSProcessManager, "_shutdown_libfuse_mount", side_effect=slow_shutdown
            ) as mock_shutdown,
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        waits = [c.kwargs["mount_wait_seconds"] for c in mock_shutdown.call_args_list]
        # The first mount uses the whole budget; the other nine are skipped, not given
        # a zero wait each.
        assert waits == [vfs_module._MAX_TOTAL_SHUTDOWN_WAIT_SECONDS]
        assert not (session_dir / DEADLINE_VFS_PID_FILE_NAME).exists()

    def test_oversized_pid_file_is_refused_by_every_reader(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        mount = str(session_dir / "mnt")

        def make_sparse():
            with open(pid_file, "wb") as f:
                f.write(f"{mount}:1:x\n".encode())
                f.truncate(vfs_module._MAX_PID_FILE_BYTES + 1)

        make_sparse()
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            assert VFSProcessManager._get_manifest_path_for_mount(session_dir, mount) is None
            assert not VFSProcessManager.kill_process_at_mount(session_dir, mount, "test-user")
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")
        mock_shutdown.assert_not_called()

        make_sparse()
        manager = VFSProcessManager(
            asset_bucket="bucket",
            region="us-west-2",
            manifest_path=str(tmp_path / "manifest.json"),
            mount_point=mount,
            os_user="test-user",
            os_env_vars={},
        )
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=False),
            patch.object(VFSProcessManager, "set_manifest_owner"),
            patch.object(VFSProcessManager, "_create_mount_point"),
            patch.object(VFSProcessManager, "find_vfs_launch_script", return_value="/bin/true"),
            patch.object(VFSProcessManager, "get_launch_environ", return_value={}),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen"),
            patch.object(VFSProcessManager, "wait_for_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            with pytest.raises(PathOutsideDirectoryError, match="larger than"):
                manager.start(session_dir)
        mock_shutdown.assert_called_once()

    def test_start_refuses_to_launch_over_an_existing_mount(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        manager = VFSProcessManager(
            asset_bucket="bucket",
            region="us-west-2",
            manifest_path=str(tmp_path / "manifest.json"),
            mount_point=str(session_dir / "mnt"),
            os_user="test-user",
            os_env_vars={},
        )
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "set_manifest_owner") as mock_owner,
            patch.object(VFSProcessManager, "_create_mount_point"),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen") as mock_popen,
        ):
            with pytest.raises(VFSFailedToMountError):
                manager.start(session_dir)

        mock_popen.assert_not_called()
        mock_owner.assert_not_called()
        assert not (session_dir / DEADLINE_VFS_PID_FILE_NAME).exists()

    def test_parse_keeps_a_colon_in_the_mount_point(self):
        assert VFSProcessManager._parse_pid_line("/s/a:b:12:/m/x.json\n") == (
            "/s/a:b",
            "12",
            "/m/x.json",
        )

    def test_parse_rejects_a_newline_in_the_mount_point_and_non_numeric_pids(self):
        assert VFSProcessManager._parse_pid_line("/s/a\rb:12:/m/x.json") is None
        assert VFSProcessManager._parse_pid_line("/s/a:pid:/m/x.json") is None

    def test_kill_process_at_mount_finds_a_mount_point_with_a_colon(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        mount = str(session_dir / "a:b")
        other = str(session_dir / "c")
        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        pid_file.write_text(f"{mount}:12:/m/x.json\n{other}:13:/m/y.json\n")
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            assert VFSProcessManager.kill_process_at_mount(session_dir, mount, "test-user")

        mock_shutdown.assert_called_once_with(mount, "test-user", session_dir)
        assert pid_file.read_text() == f"{other}:13:/m/y.json\n"

    def test_kill_process_at_mount_refuses_a_mount_point_outside_the_session(self, tmp_path: Path):
        session_dir = self._make_session(tmp_path)
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True) as mock_is_mount,
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
        ):
            assert not VFSProcessManager.kill_process_at_mount(session_dir, "/", "test-user")
            assert not VFSProcessManager.kill_process_at_mount(
                session_dir, str(session_dir), "test-user"
            )
        mock_is_mount.assert_not_called()
        mock_shutdown.assert_not_called()


@pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
class TestHandleExistingVfsDoesNotStack:
    def _manifest(self):
        return MagicMock()

    def test_raises_when_the_live_mount_has_no_manifest(self, tmp_path: Path):
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "_get_manifest_path_for_mount", return_value=None),
            patch.object(VFSProcessManager, "kill_process_at_mount") as mock_kill,
        ):
            with pytest.raises(VFSFailedToMountError):
                handle_existing_vfs(self._manifest(), tmp_path, str(tmp_path / "m"), "test-user")
        mock_kill.assert_not_called()

    def test_raises_when_the_live_mount_cannot_be_shut_down(self, tmp_path: Path):
        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(
                VFSProcessManager, "_get_manifest_path_for_mount", return_value=tmp_path / "x"
            ),
            patch(f"{deadline.__package__}.job_attachments.download._read_manifest_file"),
            patch(
                f"{deadline.__package__}.job_attachments.download.merge_asset_manifests",
                return_value=None,
            ),
            patch.object(VFSProcessManager, "kill_process_at_mount", return_value=False),
        ):
            with pytest.raises(VFSFailedToMountError):
                handle_existing_vfs(self._manifest(), tmp_path, str(tmp_path / "m"), "test-user")

    def test_returns_when_the_mount_went_away_on_its_own(self, tmp_path: Path):
        manifest = self._manifest()
        with (
            patch.object(VFSProcessManager, "_is_mount", side_effect=[True, False]),
            patch.object(
                VFSProcessManager, "_get_manifest_path_for_mount", return_value=tmp_path / "x"
            ),
            patch(f"{deadline.__package__}.job_attachments.download._read_manifest_file"),
            patch(
                f"{deadline.__package__}.job_attachments.download.merge_asset_manifests",
                return_value=None,
            ),
            patch.object(VFSProcessManager, "kill_process_at_mount", return_value=False),
        ):
            assert (
                handle_existing_vfs(manifest, tmp_path, str(tmp_path / "m"), "test-user")
                is manifest
            )


class TestVfsSubprocessTimeouts:
    """fusermount3 and findmnt runs are bounded; a timeout is a failure, never a hang."""

    def test_is_mount_returns_false_when_findmnt_times_out(self):
        with patch(
            f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["findmnt"], vfs_module._FINDMNT_TIMEOUT_SECONDS),
        ) as mock_run:
            assert VFSProcessManager._is_mount("/mnt/a") is False
            assert VFSProcessManager._is_mount("/mnt/a", timeout_result=True) is True
        assert all(
            c.kwargs["timeout"] == vfs_module._FINDMNT_TIMEOUT_SECONDS
            for c in mock_run.call_args_list
        )

    def test_start_refuses_to_launch_when_findmnt_times_out(self, tmp_path: Path):
        manager = VFSProcessManager(
            asset_bucket="bucket",
            region="us-west-2",
            manifest_path=str(tmp_path / "manifest.json"),
            mount_point=str(tmp_path / "mount"),
            os_user="test-user",
            os_env_vars={},
        )
        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=subprocess.TimeoutExpired(
                    ["findmnt"], vfs_module._FINDMNT_TIMEOUT_SECONDS
                ),
            ),
            patch.object(VFSProcessManager, "set_manifest_owner"),
            patch.object(VFSProcessManager, "_create_mount_point"),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.Popen") as mock_popen,
        ):
            with pytest.raises(VFSFailedToMountError):
                manager.start(tmp_path)
        mock_popen.assert_not_called()

    def test_wait_for_unmount_does_not_read_a_findmnt_timeout_as_unmounted(self, tmp_path: Path):
        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["findmnt"], 1),
            ),
            patch(f"{deadline.__package__}.job_attachments.vfs.time.sleep"),
        ):
            assert not VFSProcessManager.wait_for_mount(
                "/mnt/a", tmp_path, mount_wait_seconds=2, expected=False
            )
            assert not VFSProcessManager.wait_for_mount(
                "/mnt/a", tmp_path, mount_wait_seconds=2, expected=True
            )

    def test_wait_for_mount_is_bounded_by_wall_clock(self, tmp_path: Path):
        clock = {"now": 1000.0}

        def slow_findmnt(*args, **kwargs):
            clock["now"] += vfs_module._FINDMNT_TIMEOUT_SECONDS
            raise subprocess.TimeoutExpired(["findmnt"], vfs_module._FINDMNT_TIMEOUT_SECONDS)

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=slow_findmnt,
            ) as mock_run,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.time.monotonic",
                side_effect=lambda: clock["now"],
            ),
            patch(f"{deadline.__package__}.job_attachments.vfs.time.sleep"),
        ):
            assert not VFSProcessManager.wait_for_mount(
                "/mnt/a", tmp_path, mount_wait_seconds=60, expected=False
            )
        # 60 seconds of budget at 10 seconds per findmnt, not 61 findmnt runs.
        assert mock_run.call_count == 60 // vfs_module._FINDMNT_TIMEOUT_SECONDS

    def test_shutdown_returns_false_when_fusermount_times_out(self, tmp_path: Path):
        with (
            patch.object(VFSProcessManager, "get_shutdown_args", return_value=["fusermount3"]),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["fusermount3"], 30),
            ) as mock_run,
            patch.object(VFSProcessManager, "wait_for_mount") as mock_wait,
        ):
            assert (
                VFSProcessManager._shutdown_libfuse_mount("/mnt/a", "test-user", tmp_path) is False
            )
        mock_run.assert_called_once_with(
            ["fusermount3"], check=True, timeout=vfs_module._FUSERMOUNT_TIMEOUT_SECONDS
        )
        mock_wait.assert_not_called()

    def test_fusermount_timeout_is_capped_by_the_remaining_wait(self, tmp_path: Path):
        with (
            patch.object(VFSProcessManager, "get_shutdown_args", return_value=["fusermount3"]),
            patch(f"{deadline.__package__}.job_attachments.vfs.subprocess.run") as mock_run,
            patch.object(VFSProcessManager, "wait_for_mount", return_value=True),
        ):
            VFSProcessManager._shutdown_libfuse_mount(
                "/mnt/a", "test-user", tmp_path, mount_wait_seconds=5
            )
            VFSProcessManager._shutdown_libfuse_mount(
                "/mnt/a", "test-user", tmp_path, mount_wait_seconds=0
            )
        assert [c.kwargs["timeout"] for c in mock_run.call_args_list] == [5, 1]

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_all_processes_continues_past_a_timed_out_mount(self, tmp_path: Path):
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        mounts = [str(session_dir / f"m{i}") for i in range(3)]
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            "".join(f"{m}:{i}:x\n" for i, m in enumerate(mounts))
        )
        with (
            patch.object(VFSProcessManager, "get_shutdown_args", side_effect=lambda m, u: [m]),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["fusermount3"], 30),
            ) as mock_run,
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        assert [c.args[0] for c in mock_run.call_args_list] == [[m] for m in mounts]
        assert not (session_dir / DEADLINE_VFS_PID_FILE_NAME).exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_all_processes_shuts_down_its_own_mounts_before_pid_file_entries(
        self, tmp_path: Path
    ):
        """
        The job controls the pid file and can put entries first that use the whole
        budget. A mount this process started must still be shut down.
        """
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        own_mount = str(session_dir / "own")
        VFSProcessManager._remember_started_mount(session_dir, own_mount)
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            "".join(f"{session_dir / f'junk{i}'}:{i}:x\n" for i in range(10))
        )
        clock = {"now": 1000.0}

        def slow_shutdown(mount, user, session, mount_wait_seconds):
            clock["now"] += mount_wait_seconds
            return False

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.time.monotonic",
                side_effect=lambda: clock["now"],
            ),
            patch.object(
                VFSProcessManager, "_shutdown_libfuse_mount", side_effect=slow_shutdown
            ) as mock_shutdown,
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        shut_down = [c.args[0] for c in mock_shutdown.call_args_list]
        assert shut_down[0] == own_mount
        assert VFSProcessManager._take_started_mounts(session_dir) == []

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_all_processes_shuts_down_its_own_mounts_without_a_pid_file(self, tmp_path: Path):
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        own_mount = str(session_dir / "own")
        VFSProcessManager._remember_started_mount(session_dir, own_mount)
        # The job replaced the pid file with a link, which the reader refuses.
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).symlink_to(tmp_path / "elsewhere")

        with patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown:
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        assert [c.args[0] for c in mock_shutdown.call_args_list] == [own_mount]
        assert not (session_dir / DEADLINE_VFS_PID_FILE_NAME).is_symlink()

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_pid_file_mount_points_are_not_resolved_in_this_process(
        self, tmp_path: Path, monkeypatch
    ):
        """
        Resolving a job-controlled path stats it in the agent process, which blocks with
        no time limit below a FUSE mount whose server the job stopped. Only findmnt and
        fusermount3, which run with time limits, may look at the paths.
        """
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        mount = str(session_dir / "mnt")
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(f"{mount}:1:x\n")

        def no_resolve(path, *args, **kwargs):
            raise AssertionError(f"resolved a job-controlled path in process: {path}")

        monkeypatch.setattr(os.path, "realpath", no_resolve)
        with (
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown,
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")
            (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(f"{mount}:1:x\n")
            assert VFSProcessManager.kill_process_at_mount(session_dir, mount, "test-user")

        assert [c.args[0] for c in mock_shutdown.call_args_list] == [mount, mount]

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_all_processes_shuts_down_its_own_mounts_without_a_session_directory(
        self, tmp_path: Path
    ):
        session_dir = tmp_path / "gone"
        own_mount = str(session_dir / "own")
        VFSProcessManager._remember_started_mount(session_dir, own_mount)

        with patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown:
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        assert [c.args[0] for c in mock_shutdown.call_args_list] == [own_mount]
        assert VFSProcessManager._take_started_mounts(session_dir) == []

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_every_own_mount_is_tried_and_none_twice(self, tmp_path: Path):
        """
        Each mount this process started gets an attempt even after the budget is spent,
        with a wait that is never negative, and one listed in the pid file too is not
        shut down twice.
        """
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        first, second = str(session_dir / "own1"), str(session_dir / "own2")
        # The spelling with a trailing slash names the same session directory.
        VFSProcessManager._remember_started_mount(session_dir, first)
        VFSProcessManager._remember_started_mount(Path(f"{session_dir}/"), second)
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            f"{second}:2:x\n{session_dir / 'other'}:3:x\n"
        )
        clock = {"now": 1000.0}

        def slow_shutdown(mount, user, session, mount_wait_seconds):
            clock["now"] += mount_wait_seconds + 5
            return False

        with (
            patch(
                f"{deadline.__package__}.job_attachments.vfs.time.monotonic",
                side_effect=lambda: clock["now"],
            ),
            patch.object(
                VFSProcessManager, "_shutdown_libfuse_mount", side_effect=slow_shutdown
            ) as mock_shutdown,
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        assert [c.args[0] for c in mock_shutdown.call_args_list] == [first, second]
        assert [c.kwargs["mount_wait_seconds"] for c in mock_shutdown.call_args_list] == [
            vfs_module._MAX_TOTAL_SHUTDOWN_WAIT_SECONDS,
            0,
        ]

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_process_at_mount_forgets_the_mount(self, tmp_path: Path):
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        mount = str(session_dir / "own")
        VFSProcessManager._remember_started_mount(session_dir, mount)
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(f"{mount}:1:x\n")

        with (
            patch.object(VFSProcessManager, "_is_mount", return_value=True),
            patch.object(VFSProcessManager, "_shutdown_libfuse_mount"),
        ):
            assert VFSProcessManager.kill_process_at_mount(session_dir, mount, "test-user")

        assert os.path.abspath(session_dir) not in VFSProcessManager._started_mounts

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_a_new_pid_file_is_readable_by_its_owner_only(self, tmp_path: Path):
        if sys.platform == "win32":
            pytest.skip("POSIX only")
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        session_fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
        old_umask = os.umask(0o000)
        try:
            os.close(VFSProcessManager._open_pid_file_at(session_fd, os.O_RDWR | os.O_CREAT))
        finally:
            os.umask(old_umask)
            os.close(session_fd)

        pid_file = session_dir / DEADLINE_VFS_PID_FILE_NAME
        assert stat.S_IMODE(os.stat(pid_file).st_mode) == 0o600

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_pid_file_size_limit_counts_bytes(self, tmp_path: Path):
        """Two-byte UTF-8 characters must not let twice the limit through."""
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        text = "\u00e9" * (vfs_module._MAX_PID_FILE_BYTES // 2 + 1)
        assert len(text) <= vfs_module._MAX_PID_FILE_BYTES < len(text.encode("utf-8"))
        with open(tmp_path / "growing", "wb") as growing:
            growing.write(text.encode("utf-8"))
        with open(tmp_path / "growing", "rb") as file:
            with pytest.raises(PathOutsideDirectoryError, match="larger than"):
                VFSProcessManager._read_pid_file_lines(file)

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_all_processes_returns_on_windows(self, tmp_path: Path, monkeypatch):
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(f"{session_dir / 'm'}:1:x\n")
        monkeypatch.setattr(vfs_module._sys, "platform", "win32")

        with patch.object(VFSProcessManager, "_shutdown_libfuse_mount") as mock_shutdown:
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        mock_shutdown.assert_not_called()
        assert (session_dir / DEADLINE_VFS_PID_FILE_NAME).exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="VFS doesn't currently support Windows")
    def test_kill_all_processes_stops_when_the_total_budget_is_spent(self, tmp_path: Path):
        """A pid file full of entries whose commands time out must not stall cleanup."""
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        entries = vfs_module._MAX_PID_FILE_ENTRIES
        (session_dir / DEADLINE_VFS_PID_FILE_NAME).write_text(
            "".join(f"{session_dir / f'm{i}'}:{i}:x\n" for i in range(entries))
        )
        clock = {"now": 1000.0}

        def slow_command(args, **kwargs):
            # Each fusermount3 and findmnt run uses its whole timeout.
            clock["now"] += kwargs["timeout"]
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])

        with (
            patch.object(VFSProcessManager, "get_shutdown_args", side_effect=lambda m, u: [m]),
            patch(
                f"{deadline.__package__}.job_attachments.vfs.subprocess.run",
                side_effect=slow_command,
            ) as mock_run,
            patch(
                f"{deadline.__package__}.job_attachments.vfs.time.monotonic",
                side_effect=lambda: clock["now"],
            ),
            patch(f"{deadline.__package__}.job_attachments.vfs.time.sleep"),
        ):
            VFSProcessManager.kill_all_processes(session_dir, os_user="test-user")

        shut_down = {c.args[0][0] for c in mock_run.call_args_list if c.args[0][0] != "findmnt"}
        assert 0 < len(shut_down) < entries
        # The last mount may start just before the budget ends and run its commands to
        # their timeouts, so allow one fusermount3 and one findmnt beyond the budget.
        overrun = vfs_module._FUSERMOUNT_TIMEOUT_SECONDS + vfs_module._FINDMNT_TIMEOUT_SECONDS
        assert clock["now"] - 1000.0 <= vfs_module._MAX_TOTAL_SHUTDOWN_WAIT_SECONDS + overrun
        assert not (session_dir / DEADLINE_VFS_PID_FILE_NAME).exists()


class TestPublicVFSSignaturesStayAsInMainline:
    """The public methods keep their signatures and use the defaults of the private ones."""

    def test_is_mount_counts_a_timeout_as_not_mounted(self):
        with patch.object(VFSProcessManager, "_is_mount", return_value=False) as private:
            assert VFSProcessManager.is_mount("/m") is False
        private.assert_called_once_with("/m")

    def test_create_mount_point_passes_no_job_identity(self):
        with patch.object(VFSProcessManager, "_create_mount_point") as private:
            VFSProcessManager.create_mount_point("/m")
        private.assert_called_once_with("/m")

    def test_get_manifest_path_for_mount_passes_no_job_identity(self, tmp_path):
        with patch.object(
            VFSProcessManager, "_get_manifest_path_for_mount", return_value=None
        ) as private:
            assert VFSProcessManager.get_manifest_path_for_mount(tmp_path, "/m") is None
        private.assert_called_once_with(tmp_path, "/m")

    def test_shutdown_libfuse_mount_uses_the_default_wait(self, tmp_path):
        with patch.object(
            VFSProcessManager, "_shutdown_libfuse_mount", return_value=True
        ) as private:
            assert VFSProcessManager.shutdown_libfuse_mount("/m", "job-user", tmp_path)
        private.assert_called_once_with("/m", "job-user", tmp_path)

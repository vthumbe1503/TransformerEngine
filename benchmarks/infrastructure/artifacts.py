"""Record the measured source, loaded binaries, machine, and benchmark protocol."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess


def command_output(arguments, cwd=None):
    """Run a read-only provenance query; preserve an unavailable query as None."""
    try:
        return subprocess.check_output(
            arguments, cwd=cwd, text=True, stderr=subprocess.DEVNULL, timeout=20
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def file_hash(path):
    """Hash a file without loading a shared library into host memory twice."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def suite_hash(directory):
    """Identify uncommitted benchmark implementations as well as committed ones."""
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.py")):
        if path.name.startswith("test_"):
            continue
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def loaded_cudnn_libraries():
    """Actual process mappings supplement declared library versions and search paths."""
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return []
    return sorted(
        {line.split()[-1] for line in maps.read_text().splitlines() if "/libcudnn" in line}
    )


def untracked_source_hashes(root):
    """Include new source files that git diff omits, without hashing generated results."""
    listing = command_output(
        [
            "git",
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "transformer_engine",
            "build_tools",
        ],
        root,
    )
    return {
        name: file_hash(root / name)
        for name in (listing or "").splitlines()
        if Path(name).suffix in (".py", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".cmake")
        and (root / name).is_file()
    }


def environment(root, suite_directory, torch, image, image_digest):
    """Reject accidental imports of the image's preinstalled TE."""
    import transformer_engine
    import transformer_engine.pytorch
    import transformer_engine_torch
    from transformer_engine.common import _get_shared_object_file

    paths = {
        "python": transformer_engine.__file__,
        "pytorch": transformer_engine.pytorch.__file__,
        "extension": transformer_engine_torch.__file__,
        "core": str(_get_shared_object_file("core")),
    }
    for name, path in paths.items():
        if not Path(path).resolve().is_relative_to(root):
            raise RuntimeError(f"Imported {name} outside requested TE root {root}: {path}")
    cpu_model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith(("model name", "CPU part")):
                cpu_model = line.split(":", 1)[-1].strip()
                break
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        import cudnn

        frontend = {"version": getattr(cudnn, "__version__", None), "path": cudnn.__file__}
    except ImportError:
        frontend = None
    diff = command_output(["git", "diff", "HEAD", "--binary"], root)
    return {
        "hostname": platform.node(),
        "cpu_model": cpu_model,
        "cpu_arch": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn_runtime": torch.backends.cudnn.version(),
        "cudnn_frontend": frontend,
        "gpu": {
            "name": properties.name,
            "uuid": str(getattr(properties, "uuid", "unavailable")),
            "capability": [properties.major, properties.minor],
        },
        "gpu_state": command_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.limit",
                "--format=csv,noheader",
            ]
        ),
        "gpu_configuration": command_output(
            ["nvidia-smi", "--query-gpu=uuid,driver_version,power.limit", "--format=csv,noheader"]
        ),
        "image": image,
        "image_digest": image_digest,
        "relevant_env": {
            key: value
            for key, value in sorted(os.environ.items())
            if key.startswith(("NVTE_", "OMP_", "MKL_", "CUDNN_"))
            or key
            in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_DEVICE_MAX_CONNECTIONS",
                "CUDA_MODULE_LOADING",
                "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_ALLOC_CONF",
                "LD_LIBRARY_PATH",
                "CCACHE_DIR",
            )
        },
        "scheduler": {
            key: os.environ.get(key)
            for key in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURMD_NODENAME")
        },
        "te_root": str(root),
        "te_sha": command_output(["git", "rev-parse", "HEAD"], root),
        "te_status": command_output(["git", "status", "--short", "--branch"], root),
        "te_diff_sha256": hashlib.sha256((diff or "").encode()).hexdigest(),
        "untracked_source_sha256": untracked_source_hashes(root),
        "imports": paths,
        "binary_sha256": {name: file_hash(paths[name]) for name in ("core", "extension")},
        "benchmark_sha256": suite_hash(suite_directory),
        "benchmark_git_sha": command_output(["git", "rev-parse", "HEAD"], suite_directory),
    }


def write_result(path, payload):
    """Replace complete JSON atomically so interrupted runs retain their last result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

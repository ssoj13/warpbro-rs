"""Build native CUDA images from the exact PTX exported by the release binary."""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as src:
        sha = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(chunk)
        return sha.hexdigest()


def assemble(sources, archs, cache: Path, env):
    """Cache each module separately, including the compiler and flags in its key."""
    tool = env.get("CUDA_OXIDE_PTXAS") or shutil.which("ptxas", path=env["PATH"])
    if not tool:
        raise RuntimeError("Native CUDA build requires ptxas on PATH or CUDA_OXIDE_PTXAS")
    tool_hash = digest(Path(tool))
    inputs = [(src, digest(src)) for src in sources]
    tasks = [(src, sha, arch) for arch in archs for src, sha in inputs]
    if not tasks:
        raise RuntimeError("No CUDA modules or target architectures supplied")
    cache.mkdir(parents=True, exist_ok=True)

    def compile_one(task):
        src, sha, arch = task
        flags = [f"-arch={arch}", "-O3", "--split-compile=3"]
        key = hashlib.sha256("\0".join([sha, tool_hash, *flags]).encode()).hexdigest()
        output = cache / f"{key}.cubin"
        receipt = output.with_suffix(".sha256")
        if output.is_file() and receipt.is_file() and digest(output) == receipt.read_bytes().hex():
            print(f"CUDA reuse {arch} {src.name}", flush=True)
        else:
            print(f"CUDA assemble {arch} {src.name}", flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                image = Path(tmp) / output.name
                subprocess.run([tool, *flags, str(src), "-o", str(image)], env=env, check=True)
                with image.open("rb") as data:
                    if data.read(4) != b"\x7fELF":
                        raise RuntimeError(f"Invalid ptxas output for {src}")
                image_hash = bytes.fromhex(digest(image))
                image.replace(output)
                receipt.write_bytes(image_hash)
            print(f"CUDA ready {arch} {src.name}", flush=True)
        return sha, arch, output

    # One family can take several GiB. ptxas parallelizes within a module.
    return [compile_one(task) for task in tasks]


def targets(args, release_archs, env):
    """Explicit targets work on a GPU-less builder. Never guess a local SM."""
    manual = release_archs if args.cubins else args.cubin_arch
    if manual is not None:
        archs = [s.strip() for s in manual.split(",")]
        if not all(re.fullmatch(r"sm_[0-9]{2,3}", s) for s in archs):
            raise ValueError("Expected CUDA architectures such as sm_86,sm_89")
        return list(dict.fromkeys(archs))
    if args.ptx_only or args.no_gpu:
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            env=env, text=True, capture_output=True, timeout=10, check=True,
        )
        caps = result.stdout.splitlines()
        if caps and all(re.fullmatch(r"[0-9]{1,2}\.[0-9]", s.strip()) for s in caps):
            return list(dict.fromkeys("sm_" + s.strip().replace(".", "") for s in caps))
    except (OSError, subprocess.SubprocessError):
        pass
    print("CUDA device discovery unavailable. Using embedded PTX. Set --cubin-arch to override.")
    return []


def publish(exe: Path, images, *, binary=None):
    """Replace only a managed image tree, preserving the last set on staging errors."""
    dest = exe.with_suffix(".cuda")
    marker = ".warpbro-aot"
    if dest.exists() and (dest.is_symlink() or not (dest / marker).is_file()):
        raise RuntimeError(f"Unmanaged CUDA directory: {dest}")
    if binary is None and not images and not dest.exists():
        return
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        staged = Path(tmp) / exe.name
        if binary is not None:
            shutil.copy2(binary, staged)
        ready = Path(tmp) / "ready"
        old = Path(tmp) / "old"
        if images:
            ready.mkdir()
            (ready / marker).touch()
            for sha, arch, source in images:
                folder = ready / arch
                folder.mkdir(exist_ok=True)
                out = folder / f"{sha}.cubin"
                shutil.copyfile(source, out)
                shutil.copyfile(source.with_suffix(".sha256"), out.with_suffix(".sha256"))
                if digest(out) != out.with_suffix(".sha256").read_bytes().hex():
                    raise RuntimeError(f"CUDA image checksum mismatch: {out.name}")
        if dest.exists():
            dest.rename(old)
        try:
            if images:
                ready.rename(dest)
            if binary is not None:
                _replace_binary(staged, exe)
        except OSError:
            if images and not ready.exists():
                dest.rename(ready)
            if old.exists():
                old.rename(dest)
            raise


def _replace_binary(staged: Path, exe: Path):
    """On Windows a running executable can be renamed but cannot be overwritten."""
    try:
        staged.replace(exe)
    except PermissionError:
        if os.name != "nt" or not exe.is_file():
            raise
        retired = exe.with_name(f"{exe.name}.{staged.parent.name}.old")
        exe.rename(retired)
        try:
            staged.replace(exe)
        except OSError:
            retired.rename(exe)
            raise
        try:
            retired.unlink()
        except PermissionError:
            pass


def stage(exe: Path, archs, env):
    """Use only the release executable's actual payload, never stale PTX dumps."""
    if not archs:
        publish(exe, [])
        return []
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        inputs = Path(tmp) / "ptx"
        try:
            subprocess.run([str(exe), "--export-cuda-ptx", str(inputs)], check=True, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"PTX export failed for {exe}. Rebuild an older release with python bootstrap.py i -f"
            ) from exc
        images = assemble(sorted(inputs.glob("*.ptx")), archs, exe.parent.parent / "warpbro-aot", env)
    publish(exe, images)
    return images

"""Install a minimal, pinned NVCC toolkit in a fresh CI runner's temporary directory."""

from hashlib import sha256
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

# NVIDIA redistrib manifests 12.8.1 (Windows) and 13.1.1 (Linux).
WINDOWS = {
    "cuda_cccl": ("12.8.90", "bd8548fa1ae82f92910bebc3079e14bd58c5a92aa64596d46bd610a478cb39d7"),
    "cuda_cudart": ("12.8.90", "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b"),
    "cuda_nvcc": ("12.8.93", "9fdc70b4271ed9aad4d64cd7076a7d96ec36512d074b9995fe638de669197391"),
}
LINUX = {
    "cuda_cccl": ("13.1.115", "b0fff2704e59d4e6f6f4b7b5b64f96a7bf86760a5696fd6cb6936f8f9cd92d4c"),
    "cuda_crt": ("13.1.115", "e2861bbc6400815be6689cdc84afddfedc51103189888c8e51a2e9543e55a5b3"),
    "cuda_cudart": ("13.1.80", "b626f4790f46bc9324a1047f2fbcc9a42bc4a722b053056e61cc00da54ad6f32"),
    "cuda_nvcc": ("13.1.115", "858a74e6caa36fc9b4fa1ec5e8d38f568ab8046ef93dca9ba8b3f01dee09f30d"),
    "libnvvm": ("13.1.115", "9038a2bf1237d9decdf99d90c4b43639536c9dbe4b3a40d1e6add5413a02096f"),
}


def install(destination):
    destination.mkdir()
    windows = sys.platform == "win32"
    platform = "windows-x86_64" if windows else "linux-x86_64"
    extension = "zip" if windows else "tar.xz"
    for package, (version, digest) in (WINDOWS if windows else LINUX).items():
        name = f"{package}-{platform}-{version}-archive"
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{package}/{platform}"
        with tempfile.TemporaryDirectory() as work:
            archive = Path(work) / f"{name}.{extension}"
            urllib.request.urlretrieve(f"{url}/{archive.name}", archive)
            if sha256(archive.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"unexpected NVIDIA archive digest for {package}")
            if windows:
                with zipfile.ZipFile(archive) as data:
                    data.extractall(work)
            else:
                with tarfile.open(archive) as data:
                    data.extractall(work, filter="data")
            shutil.copytree(Path(work) / name, destination, dirs_exist_ok=True, symlinks=True)
    if not windows:
        (destination / "lib64").symlink_to("lib", target_is_directory=True)


if __name__ == "__main__":
    install(Path(sys.argv[1]))

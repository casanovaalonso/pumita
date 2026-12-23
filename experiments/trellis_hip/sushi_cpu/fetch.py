"""Fetch pinned portable tools, sources and Caldera reader below build/stq-cpu."""
import hashlib
import subprocess

from build import BUILD, FILES, SUSHI, ZIG

CALDERA = "52bef0b1751db3b2adfcc7ad9a484d63db241ffb"
ZIG_URL = "https://ziglang.org/download/0.17.1/zig-x86_64-windows-0.17.1.zip"
ZIG_HASH = "b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e"
HASHES = {
    "LICENSE": "cc36db77e37befda5a489f2f9e56df94f673406d2ea5f4232211d06e32271a02",
    "src/trellis_spec.zig": "bc45ebe4fb0b43eb001a52b837d7ac1d0392ee0275c5afa6f096e5d73769766c",
    "src/trellis/sources/expert_trellis.zig": "19449954600ecd1fce8df27b2b76a1b9be5ac4be08d74ec58144b1fa6dc24024",
    "src/trellis/sources/codebook_tables.zig": "4484f26450818ff608a7e59782f5b1ae2cedcb8820ade3c855266cda8f9d3ce8",
    "src/trellis/sources/test_expect.zig": "f0b89652beb2bb9734b05697d622d9244d026efedb84cdef57c17c4459e8c8bd",
    "src/bento/core/test_expect.zig": "9cbd3e335c6f91d0c591379211f83c921a2f70ad6f107cde81a8e7d4fa1e764c",
    "src/bento/core/safetensors.zig": "7b1efb3b18fe29fd9100ed9fc6cb25021c54c6fd1758e664e71422b8b0d1a6fe",
    "src/bento/codecs/types.zig": "152f3a3de1d67e0721d046f36d49f4af4aceb7c15c1c1470bf29d6b0e8e78f5f",
    "src/bento/codecs/encode.zig": "7436edffd0cedc78da2683252c8d1ad833b8b5acfcf32f62b6ca654ba4afff11",
    "src/bento/codecs/encode_common.zig": "b54d7a7e90adc3208a3a3d7b4e4daeaba43a106af383252142b05bd31d40a9a0",
    "src/bento/codecs/pair_search.zig": "002e2a1228f6bf0ebe825fa10025e35c31b80d5f79a810c4d0f5d642697a836b",
    "src/bento/codecs/quantize.zig": "23b13aaae2cb80dc8fbe5af59ff9521422a921640a176e53036d71b36320f587",
}
READER = {
    "exl3.py": "a96b2e53d6722d20bd7a19ccb95719374efeb4f0969584f1efc1cdf0da676b33",
    "stq.py": "49f309632feeb32bb0b62db91ebc2aedf1e43a03ebf84981046653860af9b96d",
}


def fetch(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    dest = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if dest != path:
        subprocess.run(["curl.exe", "-fsSL", "--retry", "2", "-o", dest, url], check=True)
    with dest.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {dest}")
    if dest != path:
        dest.rename(path)


def main():
    archive = BUILD / "zig.zip"
    fetch(archive, ZIG_URL, ZIG_HASH)
    if not ZIG.exists():
        subprocess.run(["tar.exe", "-xf", archive], cwd=BUILD, check=True)
    for path in FILES:
        fetch(BUILD / "sushi" / path,
              f"https://raw.githubusercontent.com/beamivalice/sushi/{SUSHI}/{path}", HASHES[path])
    for name, digest in READER.items():
        fetch(BUILD / "caldera" / name,
              f"https://raw.githubusercontent.com/yassinsolim/caldera/{CALDERA}/tools/convert/{name}",
              digest)


if __name__ == "__main__":
    main()

import ctypes as c
import hashlib
import json
import os
import re
from pathlib import Path

ENTRY = "attention"
FLAGS = ("--std=c++17",)
MAX_PTX = 2 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build_id(meta):
    return digest(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode())


def validate_source(source):
    if not isinstance(source, str):
        raise ValueError("Expected CUDA text")
    raw = source.encode()
    if not raw or len(raw) > 65536 or b"\0" in raw:
        raise ValueError("Expected 1 to 65536 bytes of CUDA source without NULs")
    return raw


def compile_ptx(source, arch):
    if not re.fullmatch(r"[0-9]{2,3}", arch):
        raise ValueError("Expected a numeric CUDA compute capability")
    raw = validate_source(source)
    lib = c.CDLL(os.environ.get("ARENA_NVRTC", "libnvrtc.so.12"))
    lib.nvrtcGetErrorString.restype = c.c_char_p

    def check(code):
        if code != 0:
            raise RuntimeError(lib.nvrtcGetErrorString(code).decode())

    major, minor = c.c_int(), c.c_int()
    check(lib.nvrtcVersion(c.byref(major), c.byref(minor)))
    handle = c.c_void_p()
    check(lib.nvrtcCreateProgram(c.byref(handle), raw, b"attention.cu", 0, None, None))

    def read(label):
        size = c.c_size_t()
        check(getattr(lib, "nvrtcGet" + label + "Size")(handle, c.byref(size)))
        if not 0 < size.value <= MAX_PTX:
            raise ValueError("NVRTC output size exceeded")
        buf = c.create_string_buffer(size.value)
        check(getattr(lib, "nvrtcGet" + label)(handle, buf))
        return buf.raw.rstrip(b"\0")

    try:
        includes = os.environ.get(
            "ARENA_CUDA_INCLUDES", "/usr/local/cuda/include"
        ).split(os.pathsep)
        flags = [
            *FLAGS,
            f"--gpu-architecture=compute_{arch}",
            *(f"-I{x}" for x in includes),
        ]
        options = (c.c_char_p * len(flags))(*(s.encode() for s in flags))
        if lib.nvrtcCompileProgram(handle, len(flags), options):
            raise ValueError(read("ProgramLog").decode(errors="replace")[:2500])
        data = read("PTX")
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(handle)))
    return data, dict(
        entry=ENTRY,
        source_sha256=digest(raw),
        ptx_sha256=digest(data),
        nvrtc=f"{major.value}.{minor.value}",
        flags=flags,
    )


def save(folder, source, data, meta):
    if (
        not data
        or len(data) > MAX_PTX
        or meta["entry"] != ENTRY
        or meta["source_sha256"] != digest(source.encode())
        or meta["ptx_sha256"] != digest(data)
    ):
        raise ValueError("Mismatched kernel artifacts")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "attention.cu").write_text(source)
    (folder / "attention.ptx").write_bytes(data)
    (folder / "build.json").write_text(json.dumps(meta, indent=2) + "\n")


def load(folder: Path):
    meta = json.loads((folder / "build.json").read_text())
    source = (folder / "attention.cu").read_bytes()
    data = (folder / "attention.ptx").read_bytes()
    if (
        not data
        or len(data) > MAX_PTX
        or meta["entry"] != ENTRY
        or digest(source) != meta["source_sha256"]
        or digest(data) != meta["ptx_sha256"]
    ):
        raise ValueError("Source or PTX changed since compilation")
    return meta, data

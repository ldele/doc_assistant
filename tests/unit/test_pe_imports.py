"""`scripts.pe_imports`: the DLLs a frozen backend imports that a clean Windows would not provide.

0.8.1's clean-machine run installed an engine that died at import: torch_cpu.dll needed
VCRUNTIME140_THREADS.dll, present on the build box and absent on a fresh Windows. The PE files
here are built in the test, so the checks run on any OS.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
from scripts.pe_imports import pe_imports, unresolved_imports, windows_provides


def _pe(imports: list[str]) -> bytes:
    """A minimal PE32+ file whose import table names ``imports``: one section at RVA 0x1000."""
    section_rva, raw_at = 0x1000, 0x200
    descriptors = 20 * (len(imports) + 1)
    names = b""
    rvas = []
    for name in imports:
        rvas.append(section_rva + descriptors + len(names))
        names += name.encode("ascii") + b"\0"
    body = b"".join(struct.pack("<IIIII", 0, 0, 0, rva, 0) for rva in rvas) + b"\0" * 20 + names
    pe = 0x40
    head = bytearray(raw_at)
    head[0:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, pe)
    head[pe : pe + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", head, pe + 4, 0x8664, 1, 0, 0, 0, 240, 0x2022)
    opt = pe + 24
    struct.pack_into("<H", head, opt, 0x20B)
    struct.pack_into("<II", head, opt + 112 + 8, section_rva, len(body))  # the import directory
    section = (b".idata", len(body), section_rva, len(body), raw_at)
    struct.pack_into("<8sIIII", head, opt + 240, *section)
    return bytes(head) + body


def test_the_import_table_is_read_in_order() -> None:
    assert pe_imports(_pe(["KERNEL32.dll", "VCRUNTIME140_THREADS.dll"])) == [
        "KERNEL32.dll",
        "VCRUNTIME140_THREADS.dll",
    ]


def test_a_file_that_is_not_a_pe_has_no_imports() -> None:
    assert pe_imports(b"not a binary at all, just text") == []
    assert pe_imports(b"MZ" + b"\0" * 100) == []


def test_an_import_neither_bundled_nor_from_windows_is_named_with_who_needs_it(
    tmp_path: Path,
) -> None:
    lib = tmp_path / "_internal" / "torch" / "lib"
    lib.mkdir(parents=True)
    torch_cpu = _pe(["c10.dll", "KERNEL32.dll", "VCRUNTIME140_THREADS.dll"])
    (lib / "torch_cpu.dll").write_bytes(torch_cpu)
    (lib / "c10.dll").write_bytes(_pe(["api-ms-win-crt-runtime-l1-1-0.dll"]))
    missing = unresolved_imports(tmp_path, provided={"kernel32.dll"})
    assert missing == {"VCRUNTIME140_THREADS.dll": ["_internal/torch/lib/torch_cpu.dll"]}


def test_a_bundled_dll_resolves_wherever_it_sits(tmp_path: Path) -> None:
    (tmp_path / "_internal").mkdir()
    (tmp_path / "_internal" / "vcruntime140_threads.dll").write_bytes(b"MZ")
    (tmp_path / "engine.exe").write_bytes(_pe(["VCRUNTIME140_THREADS.dll"]))
    assert unresolved_imports(tmp_path, provided=set()) == {}


def test_the_vc_runtime_in_system32_does_not_count_as_windows(tmp_path: Path) -> None:
    for name in ("kernel32.dll", "vcruntime140_threads.dll", "MSVCP140.dll", "ucrtbase.dll"):
        (tmp_path / name).write_bytes(b"")
    assert windows_provides(tmp_path) == {"kernel32.dll", "ucrtbase.dll"}


@pytest.mark.skipif(sys.platform != "win32", reason="reads this machine's System32")
def test_a_real_system_dll_imports_are_read() -> None:
    import os

    system32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    names = [n.lower() for n in pe_imports((system32 / "vcruntime140.dll").read_bytes())]
    assert "kernel32.dll" in names

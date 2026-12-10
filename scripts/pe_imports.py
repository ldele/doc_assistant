"""The DLLs a frozen backend's binaries import that a clean Windows would not provide.

The 0.8.1 clean-machine run (RG-012, 2026-12-10) installed a build whose engine died at import:
torch 2.14's ``torch_cpu.dll`` imports ``VCRUNTIME140_THREADS.dll``, a part of the Visual C++
runtime that the build box had in System32 and a fresh Windows does not. Every gate on the build
box passed, because the build box can load it. This module reads each binary's import table and
names what is neither in the bundle nor part of Windows, so the freeze and the release preflight
fail on the build box instead of on a user's machine (the KI-34 shape: a bundle that starts here
and nowhere else).

*Part of Windows* is approximated by the build box's System32 minus the Visual C++ runtime, which
a redistributable installs there: the one family of DLLs a developer box always has and a clean
box never does. Delay-loaded imports are not read, since a missing one fails only when called.
"""

from __future__ import annotations

import struct
from pathlib import Path

#: DLL name prefixes a Visual C++ redistributable puts in System32. Present on a build box, absent
#: on a clean Windows, so finding one there proves nothing.
VC_RUNTIME_PREFIXES = ("vcruntime", "msvcp", "vcomp", "concrt", "vccorlib", "mfc")

#: The binaries whose imports are read.
_BINARY_SUFFIXES = (".dll", ".pyd", ".exe")


def pe_imports(data: bytes) -> list[str]:
    """The DLL names in a PE file's import table, in table order; [] when it is not a PE file or
    has no import table."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        return []
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe : pe + 4] != b"PE\0\0":
        return []
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    directories = opt + (112 if magic == 0x20B else 96)  # PE32+ or PE32
    import_rva = struct.unpack_from("<I", data, directories + 8)[0]
    if import_rva == 0:
        return []
    table = opt + optional_size
    spans = [struct.unpack_from("<8xIIII", data, table + 40 * i) for i in range(sections)]

    def offset(rva: int) -> int | None:
        for virtual_size, address, raw_size, raw_at in spans:
            if address <= rva < address + max(virtual_size, raw_size):
                return rva - address + raw_at
        return None

    at = offset(import_rva)
    names: list[str] = []
    while at is not None and at + 20 <= len(data):
        name_rva = struct.unpack_from("<IIIII", data, at)[3]
        if name_rva == 0:
            break
        name_at = offset(name_rva)
        if name_at is None:
            break
        end = data.index(b"\0", name_at)
        names.append(data[name_at:end].decode("ascii", errors="replace"))
        at += 20
    return names


def windows_provides(system_dir: Path) -> set[str]:
    """Lower-cased DLL names a clean Windows is taken to provide: ``system_dir``'s files, the
    Visual C++ runtime left out."""
    if not system_dir.is_dir():
        return set()
    return {
        p.name.lower()
        for p in system_dir.iterdir()
        if not p.name.lower().startswith(VC_RUNTIME_PREFIXES)
    }


def unresolved_imports(backend: Path, provided: set[str]) -> dict[str, list[str]]:
    """Each imported DLL found neither in ``backend`` nor in ``provided``, with the binaries
    (relative to ``backend``) that import it. API sets (``api-ms-``, ``ext-ms-``) resolve in the
    loader and are never files."""
    bundled: set[str] = set()
    binaries: list[Path] = []
    for path in backend.rglob("*"):
        if path.is_file():
            bundled.add(path.name.lower())
            if path.suffix.lower() in _BINARY_SUFFIXES:
                binaries.append(path)
    missing: dict[str, list[str]] = {}
    for path in sorted(binaries):
        for name in pe_imports(path.read_bytes()):
            low = name.lower()
            if low in bundled or low in provided or low.startswith(("api-ms-", "ext-ms-")):
                continue
            missing.setdefault(name, []).append(path.relative_to(backend).as_posix())
    return missing

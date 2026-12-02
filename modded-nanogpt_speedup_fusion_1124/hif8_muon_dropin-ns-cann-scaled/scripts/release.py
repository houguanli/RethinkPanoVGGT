"""Reproducible source manifest and archive; excludes environments and binaries."""

import argparse
import ast
import gzip
import hashlib
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {".gitignore", "MANIFEST.in", "NOTICE.md", "README.md", "SOURCE_PROVENANCE.json",
             "install.sh", "moun_companding_complete.py", "setup.py", "IMPLEMENTATION_CN.md"}
DIRECTORIES = {"configs", "docs", "hif8_muon_dropin", "scripts", "tests", "upstream",
               "examples", "origin_code", "reference_sources", "nano_gpt"}


def package_version():
    tree=ast.parse((ROOT/"setup.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="setup":
            for item in node.keywords:
                if item.arg=="version":
                    return ast.literal_eval(item.value)
    raise ValueError("setup.py has no literal package version")


def source_files():
    result = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if relative.parts[0] not in DIRECTORIES and str(relative) not in TOP_FILES:
            continue
        if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo", ".so", ".o"}:
            continue
        if path.is_symlink():
            raise ValueError("release must not follow symlinks: " + str(relative))
        if path.is_file():
            result.append(path)
    return sorted(result, key=lambda path: path.relative_to(ROOT).as_posix())


def manifest():
    return "".join("{}  {}\n".format(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(ROOT))
                   for path in source_files())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    destination = ROOT / "SHA256SUMS"
    expected = manifest()
    if args.verify or args.archive:
        if not destination.is_file() or destination.read_text() != expected:
            raise SystemExit("source manifest mismatch; regenerate deliberately before releasing changed sources")
        print("SOURCE_MANIFEST_VERIFIED", len(source_files()))
    else:
        destination.write_text(expected)
        print("SOURCE_MANIFEST_WRITTEN", len(source_files()))
    if args.archive:
        folder = ROOT / "dist"
        folder.mkdir(exist_ok=True)
        archive = folder / ("hif8_muon_dropin-"+package_version()+"-source.tar.gz")
        with archive.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as tar:
                    for path in sorted(source_files() + [destination]):
                        entry = tar.gettarinfo(str(path), arcname="hif8_muon_dropin/" + str(path.relative_to(ROOT)))
                        entry.uid = entry.gid = entry.mtime = 0
                        entry.uname = entry.gname = ""
                        entry.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                        with path.open("rb") as stream:
                            tar.addfile(entry, stream)
        print("SOURCE_ARCHIVE", archive)
        print("SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

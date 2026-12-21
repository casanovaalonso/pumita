"""Build a static local P05 trial into a fresh staging directory."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import stat
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pe import VC_RUNTIME, audit_pe

application = {"ggml-base.dll", "quant-amd.exe"}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def plain(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            "Expected regular unlinked input: " + path.name)


def check_tree(folder, names):
    plain(folder, True)
    require([p.name for p in folder.iterdir()] == ["bin"], "Expected only bin/ in core")
    plain(folder / "bin", True)
    entries = list((folder / "bin").iterdir())
    require({p.name for p in entries} == names, "Unexpected or missing file under bin/")
    for path in entries:
        plain(path)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inspect(folder, tool, runtime=None):
    report = audit_pe(folder, dumpbin=tool, redist=runtime)
    require(report["ok"] and not report["missing"], "; ".join(report["errors"]))
    return report


def package_core(root: Path, redist: Path, out: Path, *, tool: Path | None = None) -> dict:
    """Stage an audited core. The PowerShell caller owns final publication."""
    core = out / "core"
    archive = out / "quant-amd-core.zip"
    require(sys.platform == "win32", "Expected a native Windows build host")
    check_tree(root, application)
    plain(redist, True)
    require(redist.name.lower() == "microsoft.vc145.crt" and redist.parent.name.lower() == "x64"
            and redist.resolve() == redist.absolute(), "Expected an unlinked x64 Microsoft.VC145.CRT")
    require(not any(out.resolve().is_relative_to(p.resolve()) for p in (root, redist)),
            "Output must be outside the supplied input trees")
    require(not out.exists() and not out.is_symlink(), "Output directory must be new")
    plan = inspect(root, tool, redist)
    vc = set(plan["copy_vc"])
    require(vc <= VC_RUNTIME and vc == set(plan["required_vc_runtime"]), "Unexpected VC dependency plan")
    names = application | vc
    paths = sorted("bin/" + name for name in names)
    require(sorted(plan["files"]) == paths, "Unexpected PE inventory")
    out.mkdir(parents=True, exist_ok=False)
    (core / "bin").mkdir(parents=True)
    for relative in paths:
        name = Path(relative).name
        source = redist / name if name in vc else root / relative
        plain(source)
        target = core / relative
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        require(sha(target) == plan["files"][relative]["sha256"], "Input changed during copy")

    check_tree(core, names)
    actual = inspect(core, tool)
    require(not actual["copy_vc"] and all(plan[k] == actual[k] for k in
            ("files", "required_vc_runtime", "external")), "Staged dependency graph differs from plan")
    files = actual["files"]
    # cli.cpp checks this embedded digest at runtime. Reject mismatched builds
    # even if the two individual PE import tables are valid.
    pin = files["bin/ggml-base.dll"]["sha256"].encode("ascii")
    require(pin in (core / "bin/quant-amd.exe").read_bytes(), "ggml-base.dll differs from embedded pin")
    with ZipFile(archive, "x") as z:
        for relative in paths:
            entry = ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 0
            entry.external_attr = 0x20
            z.writestr(entry, (core / relative).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)

    check_tree(core, names)
    with ZipFile(archive) as z:
        require(z.namelist() == paths, "Unexpected ZIP entries")
        for relative in paths:
            info = files[relative]
            with z.open(relative) as stream:
                require(z.getinfo(relative).file_size == info["bytes"] and
                        file_digest(stream, "sha256").hexdigest() == info["sha256"] == sha(core / relative),
                        "ZIP or staging integrity failure")

    inventory = dict(schema="amd-portable-core-v1", status="local_trial", publishable=False,
                     blockers=["license_review_and_notices_pending", "clean_host_validation_pending"],
                     zip=archive.name, zip_sha256=sha(archive), zip_bytes=archive.stat().st_size,
                     installed_bytes=sum(item["bytes"] for item in files.values()),
                     files=files, required_vc_runtime=actual["required_vc_runtime"],
                     external=actual["external"], audit="static_imports_only")
    with (out / "inventory.json").open("xb") as stream:
        stream.write((json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode())
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--redist", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--dumpbin", type=Path)
    args = parser.parse_args()
    inventory = package_core(args.root, args.redist, args.staging, tool=args.dumpbin)
    keys = ("status", "publishable", "zip_sha256", "zip_bytes", "installed_bytes")
    print(json.dumps({key: inventory[key] for key in keys}))


if __name__ == "__main__":
    main()

"""Check the product guides against the CLI, catalog and exact offline archive."""

import argparse
import posixpath
import re
import shlex
import sys
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pumita.runtime import catalog  # noqa: E402

LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
GUIDES = ("pumita-windows.md", "pumita-models.md", "pumita-api.md")
PLAN_ACTIONS = ("example", "inspect", "calibrate", "plan")


def compatibility():
    req = catalog.ENGINE_REQUIREMENTS
    rows = [
        f"Catalog v{catalog.VERSION} · {req['platform']} · {req['device']} ({req['architecture']}) · "
        f"{req['backend']} {req['sdk']} · Caldera H64 reader ({req['model']})",
        "",
        "| Model | Alias | Expert codecs | Complete file | Pinned revision |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for alias, pack in catalog.OFFICIAL.items():
        identity = catalog.download_identity(alias)
        url = identity["url"].split("/resolve/")[0] + "/tree/" + pack["revision"]
        codecs = " + ".join(c.upper() for c in pack["codecs"])
        rows.append(f"| `{pack['name']}` | `{alias}` | {codecs} | {pack['bytes'] / 2**30:.2f} GiB "
                    f"| [{pack['revision'][:10]}]({url}) |")
    rows += ["", "SHA-256 of each complete file", ""]
    rows.extend(f"- {p['name']} · `{p['sha256']}`" for p in catalog.OFFICIAL.values())
    return "\n".join(rows)


def lines(text, *, code=False):
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith(("```", "~~~")):
            fence = None if fence == line[:3] else line[:3]
        elif code == bool(fence):
            yield number, line


def relative(path, target):
    return posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(target)))


def links(files, exists, *, anchors=True):
    """Check inline Markdown links in product guides without following external URLs."""
    checked = 0
    for path, text in files.items():
        for number, line in lines(text):
            for _, target in LINK.findall(line):
                if target.startswith(("https://", "http://", "mailto:")):
                    continue
                dest, _, anchor = target.partition("#")
                name = relative(path, dest) if dest else path
                if name.startswith(("../", "/")) or not exists(name):
                    raise ValueError(f"{path}:{number} missing {target}")
                if anchors and anchor and name in files:
                    headings = [h.lstrip("# ").lower() for _, h in lines(files[name]) if h.startswith("#")]
                    if unquote(anchor) not in {re.sub(r"[^\w -]", "", h).replace(" ", "-") for h in headings}:
                        raise ValueError(f"{path}:{number} unknown section {target}")
                checked += 1
    return checked


def commands(text):
    """Parse documented CLI arguments only. Never pass Markdown to a shell."""
    for _, line in lines(text, code=True):
        if line.startswith(("pumita ", "./pumita.cmd ", ".\\pumita.cmd ")):
            yield shlex.split(line, posix=False)[1:]


def planner(text):
    run = [argv for argv in commands(text) if argv[0] in PLAN_ACTIONS]
    # The isolated check writes only these relative files in a fresh directory.
    expected = [
        ["example", "demo", "--dataset", "captures"],
        ["inspect", "demo"],
        ["calibrate", "demo", "--dataset", "captures", "--output", "stats.json"],
        ["plan", "stats.json", "--bpw", "2.75"],
    ]
    if run != expected:
        raise ValueError("Unexpected eight-expert example. Check the paths, order and precision.")
    return run


def check_plan(result):
    expected = dict(payload_bytes=270336, expert_bytes=270432, q4_matrices=6, h64_matrices=18)
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Tutorial byte budget or matrix count changed. Expected {expected}")


def check_cards(directory):
    block = compatibility()
    for alias, pack in catalog.OFFICIAL.items():
        name = catalog.filename(alias).removesuffix(".basalt")
        path = directory / name / "README.md"
        text = path.read_text(encoding="utf-8")
        if text.count(block) != 1 or catalog.download_identity(alias)["url"] not in text:
            raise ValueError(f"{path} lacks the shared matrix or its pinned model link")
        if f"{pack['bytes']:,} bytes" not in text:
            raise ValueError(f"Check the complete file size in {path}")
    print(f"{len(catalog.OFFICIAL)} model cards match the catalog")


def check_source():
    from pumita.cli import parser

    paths = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "docs/qwen4-amd-windows.md",
                                       "docs/legacy-experiments.md", "THIRD_PARTY_NOTICES.md")]
    paths.extend(sorted((ROOT / "docs").glob("pumita-*.md")))
    files = {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8") for path in paths}
    count = links(files, lambda name: (ROOT / name).exists())
    if files["docs/pumita-models.md"].count(compatibility()) != 1:
        raise ValueError("Refresh the compatibility block from the runtime catalog")
    planner(files["docs/pumita-quickstart.md"])
    planner(files["docs/pumita-windows.md"])
    cli = parser()
    examples = 0
    for path, text in files.items():
        for argv in commands(text):
            # Expand the documented PowerShell array for the Qwen capture inputs.
            if "@inputs" in argv and path == "docs/pumita-qwen4.md":
                inputs = re.search(r"^\$inputs = @\((.+)\)$", text, re.MULTILINE)
                if inputs is None:
                    raise ValueError(f"{path} missing the capture input array")
                i = argv.index("@inputs")
                argv[i:i+1] = re.findall(r'"([^"]+)"', inputs[1])
            cli.parse_args(argv)
            examples += 1
    print(f"{len(files)} guides, {count} local links, {examples} CLI argument lists checked")


def offline_reference(path, data, members):
    """Keep the upstream docs API intact. Identify references to source-only files."""
    def expand(match):
        label, target = match.groups()
        if target.startswith(("#", "https://", "http://", "mailto:")):
            return match.group()
        name = relative(path, target.split("#")[0])
        if name in members or any(n.startswith(name + "/") for n in members):
            return match.group()
        if path.startswith("caldera/"):
            repo = "Caldera"
            source = name.removeprefix("caldera/")
            allowed = name.startswith("caldera/") and (
                source.startswith(("tools/", "include/", "src/", "tests/", "cmake/"))
                or source in ("CONTRIBUTING.md", "SECURITY.md")
            )
        else:
            repo = "Pumita"
            source = name
            allowed = name in ("deps/sources.lock.json", "deps/reader-vulkan-luid.patch",
                               "results/trellis-amd/trellis2-decode.patch")
        if not allowed:
            raise ValueError(f"{path} missing offline target {target}")
        return f"{label} ({repo} source tree, `{source}`)"

    text = data.decode("utf-8")
    original = text.splitlines(keepends=True)
    for index, _ in lines(text):
        original[index - 1] = LINK.sub(expand, original[index - 1])
    return "".join(original).encode("utf-8")


def kit_guides():
    for name in GUIDES:
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        if name == "pumita-windows.md":
            for guide in GUIDES[1:]:
                text = text.replace("](" + guide, "](docs/" + guide)
            yield "START.md", text.encode("utf-8")
        else:
            yield "docs/" + name, text.replace("](pumita-windows.md", "](../START.md").encode("utf-8")
    yield "examples/chat.py", (ROOT / "examples/chat.py").read_bytes()


def check_zip(z):
    names = set(z.namelist())
    for name in ("START.md", "docs/pumita-models.md", "docs/pumita-api.md", "examples/chat.py"):
        if "Pumita/" + name not in names:
            raise ValueError(f"Missing kit file {name}")
    files = {n: z.read(n).decode("utf-8-sig") for n in names if n.lower().endswith(".md")}
    dirs = {n.rsplit("/", 1)[0] for n in names}
    count = links(files, lambda name: name in names or name in dirs, anchors=False)
    first_run = {k: v for k, v in files.items() if not k.startswith("Pumita/caldera/")}
    links(first_run, names.__contains__)
    planner(files["Pumita/START.md"])
    if compatibility() not in files["Pumita/docs/pumita-models.md"].replace("\r\n", "\n"):
        raise ValueError("Outdated model matrix in kit")
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path)
    ap.add_argument("--cards", type=Path, help="Local model card staging directory")
    ap.add_argument("--matrix", action="store_true", help="Print the shared GitHub and model-card block")
    args = ap.parse_args()
    if args.matrix:
        print(compatibility())
    else:
        check_source()
        if args.cards:
            check_cards(args.cards)
        if args.kit:
            with ZipFile(args.kit) as archive:
                print(f"{check_zip(archive)} local ZIP links checked")

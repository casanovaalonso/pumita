"""Local MCP server for this project over stdio."""
from pathlib import Path
import os
import subprocess
import sys

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
READ_DIRS = {"docs", "tools", "tests", "src", "shaders", "data", "refs"}
WRITE_DIRS = {"docs", "tools", "tests", "src", "shaders"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".cpp", ".hpp", ".h", ".c", ".glsl", ".comp", ".txt", ".cmake"}
mcp = FastMCP("quantizame-esta")


def project_path(name: str, writing: bool = False) -> Path:
    path = (ROOT / name).resolve()
    try:
        rel = path.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("Ruta fuera del proyecto") from exc
    allowed = WRITE_DIRS if writing else READ_DIRS
    if not rel.parts or not (rel.parts[0] in allowed or
                             (len(rel.parts) == 1 and rel.name == "CMakeLists.txt")):
        raise ValueError("Path outside permitted directories")
    if writing and path.suffix.lower() not in TEXT_SUFFIXES:
        raise ValueError("Only source and documentation text files can be written")
    return path


@mcp.tool()
def list_files(folder: str = "docs") -> list[str]:
    """List up to 300 files in a project directory."""
    path = project_path(folder)
    if not path.is_dir():
        raise ValueError("Expected a directory")
    return [str(p.relative_to(ROOT)).replace(os.sep, "/") for p in
            sorted(path.rglob("*")) if p.is_file() and p.resolve().is_relative_to(ROOT)
            and "__pycache__" not in p.parts][:300]


@mcp.tool()
def read_text(path: str, start_line: int = 1, max_lines: int = 200) -> str:
    """Read lines from a project text file."""
    p = project_path(path)
    if p.suffix.lower() not in TEXT_SUFFIXES and p.name != "CMakeLists.txt":
        raise ValueError("Unsupported text file")
    if p.stat().st_size > 4_000_000:
        raise ValueError("File too large")
    lines = p.read_text(encoding="utf-8-sig").splitlines()
    start = max(1, start_line) - 1
    return "\n".join(lines[start:start + min(max(1, max_lines), 500)])


@mcp.tool()
def write_text(path: str, content: str) -> str:
    """Create a source or documentation file without overwriting existing files."""
    p = project_path(path, True)
    if len(content) > 500_000:
        raise ValueError("Content too large")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)
    return "File created"


@mcp.tool()
def replace_text(path: str, old: str, new: str) -> str:
    """Replace one unique match in an existing editable file."""
    p = project_path(path, True)
    if not old or len(new) > 500_000 or p.stat().st_size > 4_000_000:
        raise ValueError("Invalid input")
    content = p.read_text(encoding="utf-8-sig")
    if content.count(old) != 1:
        raise ValueError("The original text must appear exactly once")
    p.write_text(content.replace(old, new, 1), encoding="utf-8")
    return "Replacement complete"


@mcp.tool()
def run_tests() -> str:
    """Run local project tests with unittest using the current Python interpreter."""
    result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                            cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=180)
    return f"Exit code {result.returncode}\n{(result.stdout + result.stderr)[-30000:]}"


if __name__ == "__main__":
    mcp.run(transport="stdio")

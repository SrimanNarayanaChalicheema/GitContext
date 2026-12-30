import ast
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import quote

from tree_sitter_language_pack import get_parser


LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript",
    ".tsx": "tsx", ".go": "go", ".rs": "rust", ".java": "java",
    ".cs": "csharp", ".c": "c", ".h": "c", ".cpp": "cpp",
    ".cc": "cpp", ".hpp": "cpp", ".rb": "ruby", ".php": "php",
    ".kt": "kotlin", ".swift": "swift", ".sh": "bash",
}
DEFINITIONS = {
    "function_definition", "function_declaration", "method_definition",
    "method_declaration", "constructor_declaration", "class_definition",
    "class_declaration", "interface_declaration", "struct_item", "impl_item",
    "struct_definition", "struct_declaration", "function_item", "trait_item",
    "local_function_statement", "singleton_method", "method", "class", "module",
    "function", "arrow_function", "function_expression", "generator_function_declaration",
    "type_declaration", "protocol_declaration", "struct_specifier", "class_specifier",
}
WRAPPERS = {
    "decorated_definition", "export_statement", "lexical_declaration",
    "variable_declaration", "variable_declarator", "assignment", "expression_statement",
}
GITHUB_REPO = re.compile(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+)/?\Z", re.ASCII)
CHUNK_SIZE = 2400
MAX_FILE_BYTES = 256_000


@dataclass(frozen=True)
class Chunk:
    path: str
    commit: str
    kind: str
    symbol: str
    text: str
    start_line: int | None = None
    end_line: int | None = None
    url: str | None = None


def git(directory: Path, *args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "--no-pager", "-c", "core.quotePath=false", *args], cwd=directory,
        input=data, capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def github_url(source: str) -> str | None:
    match = GITHUB_REPO.fullmatch(source)
    if match:
        return "https://github.com/" + match[1].removesuffix(".git")
    return None


@contextmanager
def checkout(source: str):
    if source.startswith("https://github.com/") and (url := github_url(source)):
        with TemporaryDirectory(prefix="gitcontext-") as directory:
            root = Path(directory)
            git(root, "clone", "--quiet", "--no-checkout", "--", url, ".")
            yield root, url
        return

    directory = Path(source)
    if not directory.is_dir():
        raise ValueError("repository must be a local Git directory or a public GitHub HTTPS URL")
    root = Path(git(directory, "rev-parse", "--show-toplevel").decode().rstrip("\r\n"))
    try:
        origin = git(root, "config", "--get", "remote.origin.url").decode().strip()
    except RuntimeError:
        origin = ""
    yield root, github_url(origin)


def blob_groups(root: Path, commit: str):
    entries = []
    for entry in git(root, "ls-tree", "-rlz", commit).split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, oid, size = metadata.split()
        path = name.decode("utf-8", errors="replace")
        if mode in {b"100644", b"100755"} and kind == b"blob" and int(size) <= MAX_FILE_BYTES:
            entries.append((path, oid))

    for offset in range(0, len(entries), 32):
        group = entries[offset:offset + 32]
        data = git(root, "cat-file", "--batch", data=b"\n".join(oid for _, oid in group) + b"\n")
        cursor = 0
        for path, _ in group:
            header_end = data.index(b"\n", cursor)
            size = int(data[cursor:header_end].split()[-1])
            start = header_end + 1
            content = data[start:start + size]
            cursor = start + size + 1
            if b"\0" in content:
                continue
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield path, content, text


def definition_ranges(node, source: bytes, parent: str = ""):
    for child in node.named_children:
        definition = child
        name = None
        while definition.type in WRAPPERS:
            name = definition.child_by_field_name("name") or definition.child_by_field_name("left") or name
            definition = (
                definition.child_by_field_name("definition")
                or definition.child_by_field_name("declaration")
                or definition.child_by_field_name("value")
                or definition.child_by_field_name("right")
                or (definition.named_children[0] if len(definition.named_children) == 1 else None)
            )
            if definition is None:
                break
        if definition is not None and definition.type in DEFINITIONS:
            name = definition.child_by_field_name("name") or name
            if name is None:
                declarator = definition.child_by_field_name("declarator")
                while declarator is not None:
                    name = declarator
                    declarator = declarator.child_by_field_name("declarator")
            symbol = source[name.start_byte:name.end_byte].decode("utf-8", errors="replace") if name else definition.type
            symbol = f"{parent}.{symbol}" if parent else symbol
            start = child.start_point.row
            end = child.end_point.row + bool(child.end_point.column)
            body = definition.child_by_field_name("body")
            if body is not None and end - start > 1 and definition.type in {
                "class", "class_definition", "class_declaration", "impl_item",
                "interface_declaration", "trait_item", "struct_declaration",
            }:
                members = [item for item in definition_ranges(body, source, symbol) if item[0] > start]
                cursor = start
                for member_start, member_end, member in members:
                    if member_start >= cursor:
                        if member_start > cursor:
                            yield cursor, member_start, symbol
                        yield member_start, member_end, member
                        cursor = member_end
                if cursor < end:
                    yield cursor, end, symbol
            else:
                yield start, end, symbol


def sections(path: str, content: bytes, text: str):
    lines = text.split("\n")
    extension = PurePosixPath(path).suffix.lower()
    language = LANGUAGES.get(extension)
    if language:
        root = get_parser(language).parse(content).root_node
        ranges = list(definition_ranges(root, content))
    elif extension in {".md", ".rst", ".txt"} or PurePosixPath(path).name.lower() == "readme":
        headings = [(i, line.lstrip("# ").strip()) for i, line in enumerate(lines) if re.match(r"^#{1,6} ", line)]
        ranges = [(i, headings[j + 1][0] if j + 1 < len(headings) else len(lines), title)
                  for j, (i, title) in enumerate(headings)]
    else:
        ranges = []

    cursor = 0
    for start, end, symbol in ranges:
        # Multiple definitions may share a physical line.
        if start < cursor:
            continue
        yield from bounded_sections(lines, cursor, start, "")
        yield from bounded_sections(lines, start, end, symbol)
        cursor = end
    yield from bounded_sections(lines, cursor, len(lines), "")


def bounded_sections(lines: list[str], start: int, end: int, symbol: str):
    block = []
    size = 0
    first = start
    for index in range(start, end):
        line = lines[index].rstrip("\r")
        if block and size + len(line) + 1 > CHUNK_SIZE:
            if any(part.strip() for part in block):
                yield first + 1, index, symbol, "\n".join(block)
            block = []
            size = 0
            first = index
        if len(line) > CHUNK_SIZE:
            for offset in range(0, len(line), CHUNK_SIZE):
                yield index + 1, index + 1, symbol, line[offset:offset + CHUNK_SIZE]
            first = index + 1
        else:
            block.append(line)
            size += len(line) + 1
    if any(part.strip() for part in block):
        yield first + 1, end, symbol, "\n".join(block)


def source_chunks(root: Path, commit: str, url: str | None):
    for path, content, text in blob_groups(root, commit):
        for start, end, symbol, excerpt in sections(path, content, text):
            link = f"{url}/blob/{commit}/{quote(path)}#L{start}-L{end}" if url else None
            yield Chunk(path, commit, "source", symbol, excerpt, start, end, link)


def diff_path(header: str) -> str:
    if header.startswith('"'):
        header = ast.literal_eval(header)
    return header[2:]


def history_chunks(root: Path, commit: str, url: str | None, limit: int):
    commits = git(root, "rev-list", f"--max-count={limit}", commit).decode().splitlines()
    for revision in commits:
        output = git(
            root, "show", "--format=%B%x00", "--first-parent", "--diff-merges=first-parent",
            "--no-renames", "--no-ext-diff", "--no-textconv", "--no-color", "--no-notes", "--no-show-signature",
            "--src-prefix=a/", "--dst-prefix=b/", revision,
        ).decode("utf-8", errors="replace")
        message, _, patch = output.partition("\0")
        message = message.strip()[:CHUNK_SIZE // 3]
        link = f"{url}/commit/{revision}" if url else None
        for change in re.split(r"(?m)^diff --git ", patch)[1:]:
            halves = re.split(r"(?m)(?=^@@ )", change)
            if len(halves) < 2:
                continue
            headers = halves[0].splitlines()
            old, new = headers[-2:]
            if not (old.startswith("--- ") and new.startswith("+++ ")):
                continue
            path = diff_path((old if new == "+++ /dev/null" else new)[4:].rstrip("\t"))
            for hunk in halves[1:]:
                lines = hunk.splitlines()
                for _, _, _, text in bounded_sections(lines, 0, len(lines), lines[0]):
                    yield Chunk(path, revision, "history", lines[0], f"{message}\n\n{text}", url=link)

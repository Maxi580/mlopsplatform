import fnmatch
import re

from pydantic_ai import Tool

from mlp_core import config


class DocumentTools:
    """The file tools over an Endpoint's Documents, which the model and its Subagents may call."""

    def __init__(self, documents: list):
        self.documents = {document.name: document for document in documents}

    def tools(self) -> list[Tool]:
        return [Tool(self.list_documents), Tool(self.grep_documents), Tool(self.read_document)]

    def list_documents(self, pattern: str = "*") -> str:
        """Lists the documents with their pages, size and characters.

        Args:
            pattern: A glob the names must match, such as *.pdf; all by default.
        """
        found = [d for d in self.documents.values() if fnmatch.fnmatch(d.name, pattern)]
        listed = [f"{described(document)}, {len(document.text)} characters" for document in found]
        return "\n".join(listed) or f"No document matches {pattern}"

    def grep_documents(self, pattern: str, document: str = "*", context_lines: int = 0) -> str:
        """Finds the lines matching a regular expression, ignoring case, with their line number,
        page and the lines around them.

        Args:
            pattern: A Python regular expression, such as refund|return.
            document: The document to search, or a glob of names; all by default.
            context_lines: How many lines before and after each match to show too.
        """
        # 1. The lines that match.
        try:
            expression = re.compile(pattern, re.IGNORECASE)
        except re.error as error:
            return f"error: invalid pattern: {error}"
        matches = [
            (found, index)
            for found in self.documents.values()
            if fnmatch.fnmatch(found.name, document)
            for index, line in enumerate(found.lines)
            if expression.search(line)
        ]

        # 2. The first ones, each with where it is and the lines around it.
        around = max(0, min(context_lines, config.DOCUMENT_GREP_MAX_CONTEXT_LINES))
        blocks = []
        for found, index in matches[: config.DOCUMENT_GREP_MAX_MATCHES]:
            page = found.line_pages[index]
            where = f"{found.name}, line {index + 1}" + (f", page {page}" if page else "")
            shown = range(max(index - around, 0), min(index + around + 1, len(found.lines)))
            blocks.append(f"{where}:\n" + "\n".join(f"{n + 1}\t{found.lines[n]}" for n in shown))
        more = len(matches) - config.DOCUMENT_GREP_MAX_MATCHES
        if more > 0:
            blocks.append(f"…{more} more; narrow the pattern")
        return "\n\n".join(blocks) or f"No line matches {pattern}"

    def read_document(self, document: str, offset: int = 1, limit: int = 2000) -> str:
        """Reads a document's numbered lines; for more, call again with the offset it says.

        Args:
            document: The document's name.
            offset: The first line to read, counting from 1.
            limit: How many lines to read, at most 2000.
        """
        found = self.documents.get(document)
        if found is None:
            return f"error: no Document {document}; list_documents names them"
        start = max(offset, 1) - 1
        if start >= len(found.lines):
            return f"error: {document} has {len(found.lines)} lines"
        end = min(start + min(limit, config.DOCUMENT_READ_MAX_LINES), len(found.lines))
        shown, characters = [], 0
        for index in range(start, end):
            # Cut short, so even one long line goes out and the next call moves on.
            line = f"{index + 1}\t{found.lines[index]}"[: config.DOCUMENT_READ_MAX_CHARACTERS - 1]
            if characters + len(line) + 1 > config.DOCUMENT_READ_MAX_CHARACTERS:
                break
            shown.append(line)
            characters += len(line) + 1
        following = start + len(shown)
        if following < len(found.lines):
            shown.append(f"…call again with offset={following + 1}")
        return "\n".join(shown)


def described(document) -> str:
    """`handbook.pdf: 12 pages, 340.0 KB`."""
    pages = f"{document.pages} pages, " if document.pages else ""
    return f"{document.name}: {pages}{size_text(document.size)}"


def size_text(size: float) -> str:
    units = ["B", "KB", "MB", "GB"]
    index = 0
    while size >= 1024 and index < len(units) - 1:
        size /= 1024
        index += 1
    return f"{size} B" if index == 0 else f"{size:.1f} {units[index]}"

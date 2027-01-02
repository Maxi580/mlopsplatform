import io
import json
import sys

from pypdf import PdfReader


def main() -> None:
    """Prints the text of each page of the PDF on stdin as a JSON list, within a memory cap."""
    # Linux only; on Windows, where only tests run, the cap is left out.
    if sys.platform != "win32":
        import resource

        cap = int(sys.argv[1]) * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    reader = PdfReader(io.BytesIO(sys.stdin.buffer.read()))
    print(json.dumps([page.extract_text() or "" for page in reader.pages]))


if __name__ == "__main__":
    main()

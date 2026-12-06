"""
Stage 1: Section-aware chunking for travel guide markdown.

Unlike naive char-count chunking, this splits on the document's own
`## Section` headers (Understand, Get in, See, Eat, Stay safe, etc.) so
each chunk is a coherent, self-contained unit of travel advice. This
matters for retrieval: a question about "is it safe at night" should
pull the whole Stay safe section, not an arbitrary 800-character slice
that cuts it in half.

Also extracts the `## Tags` section separately — it's metadata (budget
level, mobility, best-for) used for matching vague queries to
destinations, not content to retrieve and show the user.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    destination: str  # e.g. "Lisbon"
    section: str  # e.g. "Eat"
    metadata: dict = field(default_factory=dict)


def parse_markdown(text: str) -> tuple[str, dict[str, str]]:
    """
    Parse a '# Title' + '## Section' markdown doc into (title, {section: body}).
    """
    lines = text.strip().split("\n")
    title = ""
    sections: dict[str, list[str]] = {}
    current_section = None

    for line in lines:
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        header_match = re.match(r"^##\s+(.+)$", line)
        if header_match:
            current_section = header_match.group(1).strip()
            sections[current_section] = []
            continue
        if current_section is not None:
            sections[current_section].append(line)

    joined = {name: "\n".join(body_lines).strip() for name, body_lines in sections.items()}
    return title, joined


def chunk_destination_file(file_path: str | Path) -> tuple[list[Chunk], str]:
    """
    Parse one destination markdown file into section-level Chunks, plus
    return the raw Tags section text separately (for destination matching,
    not for retrieval).
    """
    path = Path(file_path)
    text = path.read_text(encoding="utf-8")
    title, sections = parse_markdown(text)

    tags_text = sections.pop("Tags", "")

    chunks = []
    for section_name, body in sections.items():
        if not body.strip():
            continue
        chunks.append(
            Chunk(
                id=str(uuid.uuid4()),
                text=f"{title} — {section_name}\n\n{body}",
                destination=title,
                section=section_name,
            )
        )
    return chunks, tags_text


def chunk_destination_text(destination_name: str, title: str, sections: dict[str, str]) -> list[Chunk]:
    """
    Same as chunk_destination_file, but for content fetched live (e.g. from
    the Wikivoyage API) rather than read from a local .md file.
    """
    chunks = []
    for section_name, body in sections.items():
        if not body.strip() or section_name.lower() == "tags":
            continue
        chunks.append(
            Chunk(
                id=str(uuid.uuid4()),
                text=f"{title} — {section_name}\n\n{body.strip()}",
                destination=destination_name,
                section=section_name,
            )
        )
    return chunks

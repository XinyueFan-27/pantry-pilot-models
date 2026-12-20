"""Build the offline corpus with python -m pantry_pilot_models.rag.corpus."""

import argparse
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml

from . import CONFIG, load_config, write_rows

type Section = tuple[str, int | None, list[str]]


def chunk_text(
    paragraphs: Iterable[str],
    max_words: int = 300,
    overlap_words: int = 40,
    min_words: int = 25,
) -> Iterator[str]:
    """Pack one section, splitting oversized paragraphs and never emitting overlap alone."""
    if not 0 <= overlap_words < max_words or not 1 <= min_words <= max_words:
        raise ValueError("Invalid chunk sizes")
    buf = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if not words:
            continue
        if (
            len(buf) >= min_words
            and len(buf) > overlap_words
            and len(buf) + len(words) > max_words
        ):
            yield " ".join(buf)
            buf = buf[len(buf) - overlap_words :]
        buf.extend(words)
        while len(buf) > max_words:
            yield " ".join(buf[:max_words])
            buf = buf[max_words - overlap_words :]
    if len(buf) >= min_words:
        yield " ".join(buf)


def _metadata(key: str, sources: dict) -> dict:
    source = sources[key]
    return dict(
        source_key=key,
        source_name=source["name"],
        url=source["url"],
        license=source["license"],
    )


def card_chunks(data: dict) -> Iterator[dict]:
    for card in data["cards"]:
        citation = card["sources"][0]
        for lang in ("en", "zh"):
            claim, explain, tip = (
                card[f"{field}_{lang}"] for field in ("claim", "explain", "tip")
            )
            if lang == "en":
                text = f"Myth: {claim.rstrip('.')}. {explain} Tip: {tip}"
            else:
                text = f"误区：{claim} {explain} 建议：{tip}"
            yield dict(
                id=f"card:{card['id']}:{lang}",
                lang=lang,
                kind="card",
                **_metadata(citation["ref"], data["sources"]),
                section=citation["where"],
                page=None,
                text=text,
                index_text=" ".join([text, *card[f"questions_{lang}"]]),
                card_id=card["id"],
                topics=card["topics"],
            )


_SKIP = re.compile(
    r"abbreviations|acknowledg(e)?ments|competing interests|conflicts? of interest|authors?.? contributions|funding|references|declarations|supplementary material",
    re.I,
)


def _walk(node: ET.Element, path: str) -> Iterator[Section]:
    paragraphs = []
    for child in node:
        if child.tag == "sec":
            if paragraphs:
                yield path, None, paragraphs
                paragraphs = []
            title = (
                " ".join("".join(child.find("title").itertext()).split())
                if child.find("title") is not None
                else ""
            )
            if not _SKIP.match(title):
                yield from _walk(child, " > ".join(filter(None, [path, title])))
        elif child.tag in {"p", "list", "boxed-text"}:
            text = " ".join("".join(child.itertext()).split())
            text = re.sub(r" *\[[ ,–-]*\]", "", text)
            if text:
                paragraphs.append(text)
    if paragraphs:
        yield path, None, paragraphs


def xml_sections(path: Path) -> Iterator[Section]:
    root = ET.parse(path).getroot()
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    for node in root.iter():
        for child in list(node):
            if child.tag in {"fig", "table-wrap", "table", "caption", "ref-list"} or (
                child.tag == "xref" and child.get("ref-type") == "bibr"
            ):
                tail = child.tail
                child.clear()
                child.tail = " " + (tail or "")
            elif child.tag in {"p", "list-item", "list"}:
                child.text = " " + (child.text or "")
                child.tail = " " + (child.tail or "")
    abstract = root.find(".//abstract")
    if abstract is not None:
        yield (
            "Position statement",
            None,
            [p for _, _, ps in _walk(abstract, "") for p in ps],
        )
    body = root.find(".//body")
    if body is not None:
        yield from _walk(body, "")


_PAGE = re.compile(
    r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$|Journal of the International Society of Sports Nutrition.*14:20|^Dietary Guidelines for Americans.*\|\s*\d+$",
    re.I,
)


def clean_pages(pages: list[str]) -> list[str]:
    lines = [
        [line.strip() for line in page.splitlines() if line.strip()] for page in pages
    ]
    counts = Counter(line for page in lines for line in set(page))
    result = []
    for page in lines:
        kept = []
        for line in page:
            if line.lower() == "references":
                result.append("\n".join(kept))
                return result
            if _PAGE.search(line) or counts[line] > max(1, len(lines) / 2):
                continue
            kept.append(line)
        result.append(re.sub(r"(?<=\w)-\n(?=[a-z])", "", "\n".join(kept)))
    return result


def _servings(doc) -> Iterator[Section]:
    for number in (2, 3):
        page = doc[number - 1]
        table = page.find_tables().tables[0]
        rows = table.extract()
        if number == 2:
            for food, examples, *amounts in rows[2:]:
                values = ", ".join(
                    f"{k} kcal: {v}" for k, v in zip(rows[0][2:], amounts, strict=True)
                )
                yield (
                    food,
                    number,
                    [
                        f"{food} serving examples: {examples}. Daily servings by calorie level: {values}"
                    ],
                )
            yield (
                "Serving notes",
                number,
                [
                    page.get_text(
                        clip=(0, table.bbox[3], page.rect.width, page.rect.height)
                    ).lstrip("1 \n")
                ],
            )
        else:
            intro = page.get_text(clip=(0, 0, page.rect.width, table.bbox[1]))
            yield (
                "Added sugar limits",
                number,
                [intro, *[" | ".join(row) for row in rows]],
            )


def _protein_page(page) -> str:
    # Native block order preserves columns, except the full-width abstract continuation.
    blocks = page.get_text("dict", flags=0)["blocks"]
    if page.number == 1:
        blocks.sort(key=lambda b: b["bbox"][1] > 280)
    lines = []
    for block in blocks:
        for line in block["lines"]:
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip().replace("\x01", "")
            if page.number == 0 and not 262 <= line["bbox"][1] < 536:
                continue
            if text in {"Acknowledgements", "References"}:
                return "\n".join(lines + ["References"])
            if text in {
                "Abstract",
                "(Continued on next page)",
                "(Continued from previous page)",
            }:
                continue
            if page.number and spans[0]["font"].endswith((".B", "c4c969")):
                if lines and lines[-1].startswith("# ") and text[0:1].islower():
                    lines[-1] += " " + text
                    continue
                text = "# " + text
            lines.append(text)
    return "\n".join(lines)


def pdf_sections(path: Path, key: str, headings: list[str]) -> Iterator[Section]:
    import pymupdf

    with pymupdf.open(path) as doc:
        if key == "DGA_SERVINGS":
            yield from _servings(doc)
            return
        pages = [p.get_text() if key == "DGA" else _protein_page(p) for p in doc]
    title = "Position statement"
    for number, page in enumerate(clean_pages(pages), 1):
        if key == "DGA":
            # This PDF serializes each heading AFTER its bullets.
            page = page.replace("Added Sugars,\n& Refined", "Added Sugars, & Refined")
            lines = []
            for line in page.splitlines():
                if line in headings:
                    yield line, number, re.split(r"(?m)^\+\s+", "\n".join(lines))
                    lines = []
                else:
                    lines.append(line)
            if len(" ".join(lines).split()) >= 25:
                raise ValueError(f"Unrecognized DGA heading on page {number}")
        else:
            parts = re.split(r"(?m)^# (.*)$", page)
            for i in range(0, len(parts), 2):
                if i:
                    title = parts[i - 1]
                yield title, number, [parts[i]]


def build_corpus(cfg: dict) -> list[dict]:
    data = yaml.safe_load(Path(cfg["cards"]).read_text(encoding="utf8"))
    chunks = list(card_chunks(data))
    data["sources"]["DGA_SERVINGS"] = {
        **data["sources"]["DGA"],
        "name": "Dietary Guidelines for Americans: Daily Servings by Calorie Level",
    }
    for key, file in cfg["files"].items():
        path = Path(cfg["raw"]) / file
        sections = (
            xml_sections(path)
            if path.suffix == ".xml"
            else pdf_sections(path, key, cfg["headings"])
        )
        serial = 0
        excluded = set(cfg.get("exclude_sections", []))
        for title, page, paragraphs in sections:
            if title in excluded:
                continue
            for text in chunk_text(paragraphs, **cfg["chunking"]):
                serial += 1
                chunks.append(
                    dict(
                        id=f"{key}:{serial:04}",
                        lang="en",
                        kind="guideline" if key.startswith("DGA") else "position_stand",
                        **_metadata(key, data["sources"]),
                        section=title,
                        page=page,
                        text=text,
                        index_text=f"{title} {text}",
                        card_id=None,
                        topics=[],
                    )
                )
        if not serial:
            raise ValueError(f"No chunks extracted from {path}")
    write_rows(cfg["chunks"], chunks)
    counts = Counter(
        ("cards" if c["card_id"] else c["source_key"], c["lang"]) for c in chunks
    )
    for (source, lang), count in counts.items():
        print(source, lang, count)
    return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    build_corpus(load_config(parser.parse_args().config))

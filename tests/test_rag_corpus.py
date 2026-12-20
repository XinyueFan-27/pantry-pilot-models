import pytest
from pantry_pilot_models.rag.corpus import chunk_text, clean_pages, xml_sections


def test_chunk_text():
    assert list(chunk_text(["a b c", "d e f g h i"], 5, 2, 2)) == [
        "a b c",
        "b c d e f",
        "e f g h i",
    ]
    assert list(chunk_text(["short"])) == []
    assert list(chunk_text(["a b", "c d"], 4, 1, 2)) == ["a b c d"]
    with pytest.raises(ValueError):
        list(chunk_text(["a"], 3, 3, 1))


def test_pages():
    pages = [
        "Header\npro-\ntein\n1\nFooter",
        "Header\nsecond\nPage 2 of 3\nFooter",
        "Header\nJournal of the International Society of Sports Nutrition (2017) 14:20 Page 3 of 25\nthird\nReferences\nnoise",
    ]
    assert clean_pages(pages) == ["protein", "second", "third"]


def test_sections(tmp_path):
    path = tmp_path / "article.xml"
    path.write_text("""<pmc-articleset><article><front><abstract><p>opening</p></abstract></front>
    <body><sec><title>Meal frequency</title><p>before [<xref ref-type="bibr">1</xref>] after</p>
    <sec><title>Hunger</title><p>one two three four five</p>
    <fig><caption><p>noise</p></caption></fig><table-wrap><p>noise</p></table-wrap></sec></sec>
    <sec><title>Competing interests</title><p>noise</p></sec></body></article></pmc-articleset>""")
    sections = list(xml_sections(path))
    assert sections == [
        ("Position statement", None, ["opening"]),
        ("Meal frequency", None, ["before after"]),
        ("Meal frequency > Hunger", None, ["one two three four five"]),
    ]
    assert [c for _, _, p in sections for c in chunk_text(p, 4, 1, 2)] == [
        "before after",
        "one two three four",
        "four five",
    ]

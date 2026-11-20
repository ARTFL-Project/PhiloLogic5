#!/var/lib/philologic5/philologic_env/bin/python3
"""Text Object formatter"""


import os
import sqlite3
from bisect import bisect_left

import regex as re
from lxml import etree, html

from philologic.runtime.DB import DB
from philologic.runtime.FragmentParser import parse as FragmentParserParse
from philologic.runtime.link import make_absolute_query_link
from philologic.utils import convert_entities
from philologic.utils.choice import READINGS, choice_readings_of, choose_readings
from philologic.utils.page_markers import cut_page_marker_start, escape_plain_text, page_markers_to_pb, same_position

BEGIN_MATCH = re.compile(rb"^[^<]*?>")
START_CUTOFF_MATCH = re.compile(rb"^[^ |\n<]+")
END_MATCH = re.compile(rb"<[^>]*?\Z")
# Spaces around hyphens and apostrophes, outside tags: tags match as a whole, and stay as they are
SPACE_MATCH = re.compile(r"(<[^>]*>)| ?([-'])+ ")
TERM_MATCH = re.compile(r"\w+")
STRIP_START_PUNCTUATION = re.compile(r"^[,?;.:!']")
# Attribute values are escaped already, as in the source, but for the double quotes a single-quoted value may have, and
# the ">" that would end a tag for the patterns that skip them
ATTRIBUTE_ESCAPES = str.maketrans({'"': "&quot;", ">": "&gt;"})
HIGHLIGHT = b"<philoHighlight/>"  # inserted in the text of a text object at each highlight, before it is parsed
# The start and end tags of <choice> elements, and the self-closing ones, in the bytes of a text
CHOICE_TAGS = re.compile(rb"<(/?)choice\b[^>]*?(/?)>")
# The elements the formatters insert in a text, where its hits and passages are
INSERTED_TAGS = frozenset(("philoHighlight", "start-passage", "end-passage"))


# Source: https://developer.mozilla.org/en-US/docs/Web/Guide/HTML/HTML5/HTML5_element_list
VALID_HTML_TAGS = set(
    [
        "html",
        "head",
        "title",
        "base",
        "link",
        "meta",
        "style",
        "script",
        "noscript",
        "template",
        "body",
        "section",
        "nav",
        "article",
        "aside",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "footer",
        "address",
        "main",
        "p",
        "hr",
        "pre",
        "blockquote",
        "ol",
        "ul",
        "li",
        "dl",
        "dt",
        "dd",
        "figure",
        "figcaption",
        "div",
        "a",
        "em",
        "strong",
        "small",
        "s",
        "cite",
        "q",
        "dfn",
        "abbr",
        "data",
        "time",
        "code",
        "var",
        "samp",
        "kbd",
        "sub",
        "sup",
        "i",
        "b",
        "u",
        "mark",
        "ruby",
        "rt",
        "rp",
        "bdi",
        "bdo",
        "span",
        "br",
        "wbr",
        "ins",
        "del",
        "img",
        "iframe",
        "embed",
        "object",
        "param",
        "video",
        "audio",
        "source",
        "track",
        "canvas",
        "map",
        "area",
        "svg",
        "math",
        "table",
        "caption",
        "colgroup",
        "col",
        "tbody",
        "thead",
        "tfoot",
        "tr",
        "td",
        "th",
        "form",
        "fieldset",
        "legend",
        "label",
        "input",
        "button",
        "select",
        "datalist",
        "optgroup",
        "option",
        "textarea",
        "keygen",
        "output",
        "progress",
        "meter",
        "details",
        "summary",
        "menuitem",
        "menu",
        "start-passage",
        "end-passage",
    ]
)

# The HTML elements with no end tag
VOID_HTML_TAGS = "area base br col embed hr img input link meta param source track wbr".split()


def to_html(xml):
    """The HTML of a tree, its empty void elements as <br/>: the FragmentParser gives every element a text, which lxml
    writes as <br></br>, and browsers read that </br> as a second line break"""
    for el in xml.iter(*VOID_HTML_TAGS):
        if not el.text and len(el) == 0:
            el.text = None
    return etree.tostring(xml, encoding="unicode")


def get_all_text(element):
    """Get all text"""
    text = ""
    text += element.text
    for child in element:
        text += get_all_text(child)
        text += child.tail
    return text


def xml_to_html_class(element):
    """Convert XML elements to HTML"""
    old_tag = element.tag[:]
    if element.tag == "div1" or element.tag == "div2" or element.tag == "div3":
        element.tag = "div"
    else:
        element.tag = "span"
    element.attrib["class"] = f"xml-{old_tag}"
    return element


def note_content(element):
    """Handle note content"""
    if element.tag != "philoHighlight":
        element = xml_to_html_class(element)
    for child in element:
        child = note_content(child)
    return element


def partial_choices(text):
    """Where the partial <choice> the bytes of a text start in ends (0 if they start in none), and where the one they
    end in starts (None if none): the outermost of those in which they start or end."""
    start_end = 0
    open_starts = []
    for match in CHOICE_TAGS.finditer(text):
        if match.group(2):  # <choice/>
            continue
        if not match.group(1):
            open_starts.append(match.start())
        elif open_starts:
            open_starts.pop()
        else:
            start_end = match.end()
    return start_end, open_starts[0] if open_starts else None


def cut_partial_choices(text, removed_from_start, first_hit, last_hit):
    """The bytes of a text cut of the partial <choice> they start and end in, of which the readings shown can't be told
    from those hidden, and the bytes removed from the start: never past the first and last hits, as the formatters cut
    partial tags."""
    start_end, end_start = partial_choices(text)
    if start_end and removed_from_start + start_end <= first_hit:
        removed_from_start += start_end
        text = text[start_end:]
        if end_start is not None:
            end_start -= start_end
    if end_start is not None and removed_from_start + end_start > last_hit:
        text = text[:end_start]
    return text, removed_from_start


def remove_element(element, keep=()):
    """Remove an element from its tree, but not its tail, which follows the elements of keep (from inside it) instead"""
    parent = element.getparent()
    previous = element.getprevious()
    tail = element.tail or ""
    index = parent.index(element)
    parent.remove(element)
    for offset, kept in enumerate(keep):
        kept.tail = ""
        parent.insert(index + offset, kept)
    if keep:
        keep[-1].tail = tail
    elif previous is not None:
        previous.tail = (previous.tail or "") + tail
    else:
        parent.text = (parent.text or "") + tail


def show_choice_readings(xml):
    """Leave out of the tree of a text the readings of its <choice> elements which it doesn't show (see
    philologic.utils.choice), with what they hold, but for the highlights and passage bounds inserted in them. When the
    reading indexed is not the one shown, the parser indexed its words at the bytes of the text of the one shown, where
    their highlights are: the whole of that is highlighted, once for them all."""
    for choice in list(xml.iter("choice")):
        readings = [child for child in choice if child.tag in READINGS]
        if not readings:
            continue
        shown, indexed = choose_readings([reading.tag for reading in readings])
        for position, reading in enumerate(readings):
            if position != shown:
                inserted = [
                    el
                    for el in reading.iterdescendants()
                    if el.tag in INSERTED_TAGS or (el.tag == "span" and el.get("class") == "passage-marker")
                ]
                remove_element(reading, inserted)
        reading = readings[shown]
        highlights = list(reading.iter("philoHighlight"))
        if indexed != shown and highlights:
            for highlight in highlights:
                remove_element(highlight)
            whole = etree.Element("philoHighlight")
            whole.text = reading.text or ""
            whole.extend(list(reading))
            whole.tail = ""
            reading.text = ""
            reading.append(whole)


def adjust_bytes(bytes, padding):
    """Readjust byte offsets for concordance"""
    ### Called from every report that fetches text and needs highlighting
    start_byte = bytes[0] - padding
    first_hit = bytes[0] - start_byte
    if start_byte < 0:
        first_hit = first_hit + start_byte  ## this is a subtraction really
        start_byte = 0
    new_bytes = []
    for pos, word_byte in enumerate(bytes):
        if pos == 0:
            new_bytes.append(first_hit)
        else:
            new_bytes.append(word_byte - start_byte)
    return new_bytes, start_byte


def escape_plain_text_hits(text, byte_offsets):
    """The bytes of a plain text escaped (see escape_plain_text), and the byte offsets of its hits in them. Escaped
    before anything else: the formatters then read it as the XML text which has the same characters, where the partial
    tags they cut at its ends are no more, and they insert their own tags where the hits are."""
    text, position = escape_plain_text(text)
    if byte_offsets is not None:
        byte_offsets = [position(offset) for offset in byte_offsets]
    return text, byte_offsets


def format_concordance(
    text_in_utf8, word_regex, byte_offsets=None, page_marker_regex=None, file_type="xml", choice_readings=False
):
    """Formatting concordances. The page markers of page_marker_regex are page breaks, which are not shown. The text of
    a file_type "plain_text" is text: its "&", "<" and ">" are shown as they are, and none is taken for a tag. With
    choice_readings, of a database loaded with them (see philologic.utils.choice), only one reading of each <choice> is
    shown."""
    plain_text = file_type == "plain_text"
    if plain_text:
        text_in_utf8, byte_offsets = escape_plain_text_hits(text_in_utf8, byte_offsets)
    removed_from_start = 0
    # The partial tag and word the text may start with are cut, but never past the first hit: a ">" before it is
    # text (OCR has them), not the end of a tag
    first_hit = min(byte_offsets) if byte_offsets else len(text_in_utf8)
    begin = BEGIN_MATCH.search(text_in_utf8)
    if begin and begin.end(0) <= first_hit:
        removed_from_start = len(begin.group(0))
        text_in_utf8 = text_in_utf8[begin.end(0) :]
    start_cutoff = START_CUTOFF_MATCH.search(text_in_utf8)
    if start_cutoff and removed_from_start + start_cutoff.end(0) <= first_hit:
        removed_from_start += len(start_cutoff.group(0))
        text_in_utf8 = text_in_utf8[start_cutoff.end(0) :]
    # Likewise the partial tag the text may end in: a "<" before the last hit is text, and cutting at it takes the hit
    last_hit = max(byte_offsets) if byte_offsets else -1
    end = END_MATCH.search(text_in_utf8)
    if end and removed_from_start + end.start(0) > last_hit:
        text_in_utf8 = text_in_utf8[: end.start(0)]
    # And the page marker it may end in the middle of, which is no page marker line any more
    marker_start = cut_page_marker_start(text_in_utf8, page_marker_regex, escaped=plain_text)
    if marker_start is not None and removed_from_start + marker_start > last_hit:
        text_in_utf8 = text_in_utf8[:marker_start]
    # And the partial <choice> it may start or end in
    if choice_readings:
        text_in_utf8, removed_from_start = cut_partial_choices(text_in_utf8, removed_from_start, first_hit, last_hit)
    if byte_offsets is not None:
        byte_offsets = [b - removed_from_start for b in byte_offsets]
        new_text = b""
        last_offset = 0
        for b in byte_offsets:
            if 0 <= b < len(text_in_utf8):  # at 0 too: the first hit, once the cuts end at it
                new_text += text_in_utf8[last_offset:b] + b"<philoHighlight/>"
                last_offset = b
        text_in_utf8 = new_text + text_in_utf8[last_offset:]
    text = page_markers_to_pb(text_in_utf8.decode("utf8", "ignore"), page_marker_regex, escaped=plain_text)
    xml = FragmentParserParse(text)
    if choice_readings:
        show_choice_readings(xml)
    allowed_tags = set(["philoHighlight", "l", "ab", "ln", "w", "sp", "speaker", "stage", "i", "sc", "scx", "br"])
    for el in xml.iter():
        # Delete lang attributes if present to avoid accessibility issues
        if "lang" in el.attrib:
            del el.attrib["lang"]
        if el.tag == "a": # Convert a tags to span since these should not even be in xml
            el.tag = "span"
            el.attrib["class"] = "xml-a"
        if el.tag.startswith("DIV"):
            el.tag = el.tag.lower()
        if el.tag not in allowed_tags:
            el.tag = "span"
        elif el.tag == "title":
            el.tag = "span"
            el.attrib["class"] = "xml-title"
        elif el.tag == "q":
            el.tag = "span"
            el.attrib["class"] = "xml-q"
        if (
            "id" in el.attrib and el.tag != "l" and el.tag != "w"
        ):  ## kill ids in order to avoid the risk of having duplicate ids in the HTML
            del el.attrib["id"]
        if el.tag == "sc" or el.tag == "scx":
            el.tag = "span"
            el.attrib["class"] = "small-caps"
        elif el.tag == "img":  # Remove img elements from parent in concordances
            el.getparent().remove(el)
        if el.tag == "philoHighlight":
            word_match = re.match(word_regex, el.tail)
            if word_match:
                el.text = el.tail[: word_match.end()]
                el.tail = el.tail[word_match.end() :]
            el.tag = "span"
            el.attrib["class"] = "highlight"
        if el.tag not in VALID_HTML_TAGS:
            el = xml_to_html_class(el)
    output = to_html(xml)
    output = re.sub(r'\A<div class="philologic-fragment">', "", output)
    output = re.sub(r"</div>\Z", "", output)
    output = convert_entities(output)
    output = STRIP_START_PUNCTUATION.sub("", output)
    return output


def format_concordance_distinctive(text_in_utf8, word_regex,
                                    main_byte_offsets, distinctive_byte_offsets, page_marker_regex=None,
                                    file_type="xml"):
    """Concordance formatter that emits two distinct highlight classes. The page markers of page_marker_regex are page
    breaks, which are not shown, and the text of a file_type "plain_text" is text, as in format_concordance.

    Like format_concordance, but accepts two offset sets:
      - main_byte_offsets: query word(s) — rendered with class "highlight"
        (matches the existing concordance treatment).
      - distinctive_byte_offsets: signature/collocate words — rendered with
        class "colloc-explainer".

    Both lists must be byte offsets relative to the same source text. They
    must be disjoint (an offset shouldn't be in both); if they aren't, main
    wins.
    """
    plain_text = file_type == "plain_text"
    if plain_text:  # escaped once, with the offsets of both kinds of hits moved to the same characters
        text_in_utf8, position = escape_plain_text(text_in_utf8)
        main_byte_offsets = [position(offset) for offset in main_byte_offsets or []]
        distinctive_byte_offsets = [position(offset) for offset in distinctive_byte_offsets or []]
    removed_from_start = 0
    # The partial tag and word the text may start with are cut, but never past the first hit: a ">" before it is
    # text (OCR has them), not the end of a tag
    all_offsets = list(main_byte_offsets or []) + list(distinctive_byte_offsets or [])
    first_hit = min(all_offsets) if all_offsets else len(text_in_utf8)
    begin = BEGIN_MATCH.search(text_in_utf8)
    if begin and begin.end(0) <= first_hit:
        removed_from_start = len(begin.group(0))
        text_in_utf8 = text_in_utf8[begin.end(0):]
    start_cutoff = START_CUTOFF_MATCH.search(text_in_utf8)
    if start_cutoff and removed_from_start + start_cutoff.end(0) <= first_hit:
        removed_from_start += len(start_cutoff.group(0))
        text_in_utf8 = text_in_utf8[start_cutoff.end(0):]
    # Likewise the partial tag the text may end in: a "<" before the last hit is text, and cutting at it takes the hit
    last_hit = max(all_offsets) if all_offsets else -1
    end = END_MATCH.search(text_in_utf8)
    if end and removed_from_start + end.start(0) > last_hit:
        text_in_utf8 = text_in_utf8[:end.start(0)]
    # And the page marker it may end in the middle of, which is no page marker line any more
    marker_start = cut_page_marker_start(text_in_utf8, page_marker_regex, escaped=plain_text)
    if marker_start is not None and removed_from_start + marker_start > last_hit:
        text_in_utf8 = text_in_utf8[:marker_start]

    # Build a unified ordered list of (adjusted_offset, kind), main winning ties.
    main_set = set(b - removed_from_start for b in (main_byte_offsets or []))
    sig_set = set(b - removed_from_start for b in (distinctive_byte_offsets or []))
    sig_set -= main_set  # disjoint
    markers = sorted(  # at 0 too: the first hit, once the cuts end at it
        [(b, "M") for b in main_set if 0 <= b < len(text_in_utf8)]
        + [(b, "S") for b in sig_set if 0 <= b < len(text_in_utf8)]
    )

    if markers:
        new_text = b""
        last_offset = 0
        for b, kind in markers:
            tag = b"<philoHighlightMain/>" if kind == "M" else b"<philoHighlightSig/>"
            new_text += text_in_utf8[last_offset:b] + tag
            last_offset = b
        text_in_utf8 = new_text + text_in_utf8[last_offset:]

    text = page_markers_to_pb(text_in_utf8.decode("utf8", "ignore"), page_marker_regex, escaped=plain_text)
    xml = FragmentParserParse(text)
    allowed_tags = set([
        "philoHighlightMain", "philoHighlightSig",
        "l", "ab", "ln", "w", "sp", "speaker", "stage", "i", "sc", "scx", "br",
    ])
    for el in xml.iter():
        if "lang" in el.attrib:
            del el.attrib["lang"]
        if el.tag == "a":
            el.tag = "span"
            el.attrib["class"] = "xml-a"
        if el.tag.startswith("DIV"):
            el.tag = el.tag.lower()
        if el.tag not in allowed_tags:
            el.tag = "span"
        elif el.tag == "title":
            el.tag = "span"
            el.attrib["class"] = "xml-title"
        elif el.tag == "q":
            el.tag = "span"
            el.attrib["class"] = "xml-q"
        if "id" in el.attrib and el.tag != "l" and el.tag != "w":
            del el.attrib["id"]
        if el.tag == "sc" or el.tag == "scx":
            el.tag = "span"
            el.attrib["class"] = "small-caps"
        elif el.tag == "img":
            el.getparent().remove(el)
        if el.tag in ("philoHighlightMain", "philoHighlightSig"):
            cls = "highlight" if el.tag == "philoHighlightMain" else "colloc-explainer"
            word_match = re.match(word_regex, el.tail) if el.tail else None
            if word_match:
                el.text = el.tail[: word_match.end()]
                el.tail = el.tail[word_match.end():]
            el.tag = "span"
            el.attrib["class"] = cls
        if el.tag not in VALID_HTML_TAGS:
            el = xml_to_html_class(el)
    output = to_html(xml)
    output = re.sub(r'\A<div class="philologic-fragment">', "", output)
    output = re.sub(r"</div>\Z", "", output)
    output = convert_entities(output)
    output = STRIP_START_PUNCTUATION.sub("", output)
    return output


def format_strip(text, word_regex, byte_offsets=None, page_marker_regex=None, file_type="xml", choice_readings=False):
    """Remove formatting for HTML rendering, the page markers of page_marker_regex included. The text of a file_type
    "plain_text" is text, and choice_readings show one reading of each <choice>, as in format_concordance.
    Called from KWIC only"""
    plain_text = file_type == "plain_text"
    if plain_text:
        text, byte_offsets = escape_plain_text_hits(text, byte_offsets)
    removed_from_start = 0
    # The partial tag and word the text may start with are cut, but never past the first hit: a ">" before it is
    # text (OCR has them), not the end of a tag
    first_hit = min(byte_offsets) if byte_offsets else len(text)
    begin = BEGIN_MATCH.search(text)
    if begin and begin.end(0) <= first_hit:
        removed_from_start = len(begin.group(0))
        text = text[begin.end(0) :]
    start_cutoff = START_CUTOFF_MATCH.search(text)
    if start_cutoff and removed_from_start + start_cutoff.end(0) <= first_hit:
        removed_from_start += len(start_cutoff.group(0))
        text = text[start_cutoff.end(0) :]
    # Likewise the partial tag the text may end in: a "<" before the last hit is text, and cutting at it takes the hit
    last_hit = max(byte_offsets) if byte_offsets else -1
    end = END_MATCH.search(text)
    if end and removed_from_start + end.start(0) > last_hit:
        text = text[: end.start(0)]
    # And the page marker it may end in the middle of, which is no page marker line any more
    marker_start = cut_page_marker_start(text, page_marker_regex, escaped=plain_text)
    if marker_start is not None and removed_from_start + marker_start > last_hit:
        text = text[:marker_start]
    # And the partial <choice> it may start or end in
    if choice_readings:
        text, removed_from_start = cut_partial_choices(text, removed_from_start, first_hit, last_hit)
    if byte_offsets is not None:
        byte_offsets = [b - removed_from_start for b in byte_offsets]
        new_text = b""
        last_offset = 0
        for b in byte_offsets:
            if 0 <= b < len(text):  # at 0 too: the first hit, once the cuts end at it
                new_text += text[last_offset:b] + b"<philoHighlight/>"
                last_offset = b
        text = new_text + text[last_offset:]
    xml = FragmentParserParse(page_markers_to_pb(text.decode("utf8", "ignore"), page_marker_regex, escaped=plain_text))
    if choice_readings:
        show_choice_readings(xml)
    output = clean_tags(xml, word_regex)
    ## remove spaces around hyphens and apostrophes
    output = SPACE_MATCH.sub(r"\1\2", output)
    return output


def highlight_offsets(byte_offsets, length, request):
    """The byte offsets of the highlights of a text object of length bytes (or of the part of it shown): those in it.
    One before it repeated part of the text, and one past it made an empty highlight at its end, which the client
    scrolled to. But the clients built before windowed=1, which they don't send (see navigation), scroll to the first
    highlight without checking that there is one, and stop with an error, the page half set up, if there is none: they
    keep that empty highlight at the end when none of the offsets is in the text."""
    in_text = [offset for offset in byte_offsets if 0 <= offset < length]
    if byte_offsets and not in_text and request["windowed"] in ("", "0", "false"):
        return [length]
    return in_text


def format_text_object(
    obj,
    text,
    config,
    request,
    word_regex,
    object_start_byte,
    byte_offsets=None,
    note=False,
    images=True,
    start_end_pairs=None,
    window=False,
):
    """Format text objects. With window, the text is the part of the object starting at object_start_byte, and its
    first page image is the one there. The page markers of the page_marker_regex of the object's database are page
    breaks, as <pb> tags. The text of a database of file_type "plain_text" is text, and that of a database loaded with
    choice_readings shows one reading of each <choice>, as in format_concordance."""
    philo_id = obj.philo_id
    plain_text = obj.db.locals["file_type"] == "plain_text"
    choice_readings = choice_readings_of(obj.db.locals)
    position = same_position  # where a byte offset of the file is in the text
    if byte_offsets is not None:
        byte_offsets = highlight_offsets(byte_offsets, len(text), request)
    if plain_text:
        text, position = escape_plain_text(text)
        if byte_offsets is not None:
            byte_offsets = [position(offset) for offset in byte_offsets]
    highlights = []  # where the highlights go in the text, in order
    if byte_offsets is not None:
        highlights = sorted(byte_offsets)
        new_text = b""
        last_offset = 0
        for b in highlights:
            new_text += text[last_offset:b] + HIGHLIGHT
            last_offset = b
        text = new_text + text[last_offset:]

    def passage_position(offset):
        """Where the passage bound at a byte offset of the file is in the highlighted text: after the highlights
        inserted before it (uncounted, each put it 17 bytes early, into a word or a tag), before those at it"""
        at = position(offset)
        return at + len(HIGHLIGHT) * bisect_left(highlights, at)

    if start_end_pairs is not None:
        new_text = b""
        last_offset = 0
        count = -1
        for start_byte, end_byte in start_end_pairs:
            if last_offset >= end_byte:
                continue
            elif last_offset > start_byte:
                start_byte = last_offset
            count += 1
            new_text += (
                text[passage_position(last_offset) : passage_position(start_byte)]
                + b'<span class="passage-marker" '
                + f"""data-offsets="{start_byte+object_start_byte}-{end_byte+object_start_byte}" n="{count}">""".encode(
                    "utf8"
                )
                + b"</span>"
                + f"""<start-passage n="{count}"/>""".encode("utf8")
                + text[passage_position(start_byte) : passage_position(end_byte)]
                + f"""<end-passage n="{count}"/>""".encode("utf8")
            )
            last_offset = end_byte
        text = new_text + text[passage_position(last_offset) :]
    current_obj_img = []
    current_graphic_img = []
    text = (
        "<div>"
        + page_markers_to_pb(text.decode("utf8", "ignore"), obj.db.locals["page_marker_regex"], escaped=plain_text)
        + "</div>"
    )
    xml: etree.Element = FragmentParserParse(text)
    c = obj.db.dbh.cursor()
    passage_number = None
    tei_header = xml.find(".//teiHeader")
    if tei_header is not None:
        tei_header.getparent().remove(tei_header)
    if choice_readings:
        show_choice_readings(xml)
    for el in xml.iter():
        is_page = False
        try:
            # Delete lang attributes if present to avoid accessibility issues
            if "lang" in el.attrib:
                del el.attrib["lang"]
            if el.tag == "a": # Convert a tags to span since these should not even be in xml
                el.tag = "span"
            if el.tag.startswith("DIV"):
                el.tag = el.tag.lower()
            if el.tag == "h1" or el.tag == "h2":
                el.tag = "b"
                el.attrib["class"] = "headword"
                el.attrib["role"] = "heading"
            if el.tag == "sc" or el.tag == "scx":
                el.tag = "span"
                el.attrib["class"] = "small-caps"
            if el.tag == "page":
                el.tag = "pb"
            elif el.tag == "head":
                previous_el = el.getprevious()
                if (
                    previous_el is not None
                    and "class" in previous_el.attrib
                    and previous_el.attrib["class"] == "headword"
                ):
                    el.tag = "span"
                    # Space it from what the headword holds already: "III La prière.", not "IIILa prière."
                    if len(previous_el):
                        if not (previous_el[-1].tail or "")[-1:].isspace():
                            previous_el[-1].tail = (previous_el[-1].tail or "") + " "
                    elif not (previous_el.text or "")[-1:].isspace():
                        previous_el.text = (previous_el.text or "") + " "
                    previous_el.append(el)
                else:
                    el.tag = "b"
                    el.attrib["class"] = "headword"
                    el.attrib["role"] = "heading"
            elif el.tag == "list":
                el.tag = "ul"
            elif el.tag == "title":
                el.tag = "span"
                el.attrib["class"] = "xml-title"
            elif el.tag == "q":
                el.tag = "span"
                el.attrib["class"] = "xml-q"
            elif el.tag == "table":
                el.tag = "span"
                el.attrib["class"] = "xml-table"
            elif el.tag == "ref" or el.tag == "xref":
                if el.attrib["type"] == "note" or el.attrib["type"] == "footnote":
                    if "target" in el.attrib:
                        target = el.attrib["target"]
                        link = make_absolute_query_link(
                            config, request, script_name="/scripts/get_notes.py", target=target
                        )
                        if "n" in el.attrib:
                            el.text = el.attrib["n"]
                        else:
                            el.text = "*"
                        if el.text == "":
                            el.text = "*"
                        el.tag = "span"
                        el.attrib["data-ref"] = link
                        el.attrib["id"] = target.replace("#", "") + "-link-back"
                        # attributes for popover note
                        el.attrib["class"] = "note-ref"
                        el.attrib["tabindex"] = "0"
                        el.attrib["data-toggle"] = "popover"
                        el.attrib["data-container"] = "body"
                        el.attrib["data-placement"] = "right"
                        el.attrib["data-trigger"] = "focus"
                        el.attrib["data-html"] = "true"
                        el.attrib["data-animation"] = "true"
                elif el.attrib["type"] == "cross":
                    c.execute("SELECT philo_id FROM toms WHERE id=? LIMIT 1", (el.attrib["target"],))
                    try:
                        object_id = c.fetchone()[0]
                    except IndexError:
                        el.tag = "span"
                        continue
                    el.tag = "a"
                    el.attrib[
                        "href"
                    ] = f"{request.db_path}/navigate/{'/'.join([i for i in object_id.split() if i != '0'])}"
                    el.attrib["class"] = "xml-ref-cross"
                    del el.attrib["target"]
                elif el.attrib["type"] == "search":
                    el.tag = "a"
                elif el.attrib["type"] == "url":
                    el.tag = "a"
                    el.attrib["href"] = el.attrib["url"]
                    el.attrib["target"] = "_blank"
                    del el.attrib["type"]
            elif el.tag == "note":
                # endnotes
                in_end_note = False
                for ancestor in el.iterancestors():
                    if ancestor.tag.startswith("div"):
                        if "type" in ancestor.attrib:
                            if ancestor.attrib["type"] == "notes":
                                in_end_note = True
                                break
                if note:  # in footnote
                    el.tag = "div"
                elif in_end_note:  # in end note
                    el.tag = "div"
                    el.attrib["class"] = "xml-note"
                    link_back = etree.Element("a")
                    c.execute(
                        "select parent from refs where target=? and parent like ?",
                        (el.attrib["id"], str(philo_id[0]) + " %"),
                    )
                    object_id = c.fetchone()[0]
                    link_back.attrib["link"] = "/navigate/%s%s" % (
                        "/".join([i for i in object_id.split() if i != "0"]),
                        "#%s-link-back" % el.attrib["id"],
                    )
                    link_back.attrib["class"] = "btn btn-sm btn-light link-back"
                    link_back.attrib["role"] = "button"
                    link_back.text = "Go back to text"
                    el.append(link_back)
                else:  ## inline notes
                    el.tag = "span"
                    el.attrib["class"] = "note-content"
                    for child in el:
                        child = note_content(child)
                    # insert an anchor before this element by scanning through the parent
                    parent = el.getparent()
                    for i, child in enumerate(parent):
                        if child == el:
                            attribs = {
                                "class": "note",
                                "tabindex": "0",
                                "data-toggle": "popover",
                                "data-container": "body",
                                "data-placement": "right",
                                "data-trigger": "focus",
                            }
                            parent.insert(i, etree.Element("a", attrib=attribs))
                            new_anchor = parent[i]
                            new_anchor.text = "note"
            elif el.tag == "item":
                el.tag = "li"
            elif el.tag == "img":
                el.attrib["onerror"] = "this.style.display='none'"
            elif el.tag == "pb" and "n" in el.attrib:
                is_page = True
                el.tag = "span"
                el.attrib["class"] = "xml-pb-image"
                if config.page_images_url_root and ("facs" in el.attrib or "id" in el.attrib):
                    if "facs" in el.attrib:
                        img = el.attrib["facs"]
                    else:
                        img = el.attrib["id"]
                    current_obj_img.append(img.split()[0])
                    link_tag = etree.SubElement(el, "a")
                    img_split = img.split()

                    if config.external_page_images:
                        link_tag.attrib[
                            "href"
                        ] = f"{config.page_images_url_root}{img_split[0]}{config.page_image_extension}"  # We add no slash at the end of the URL
                    else:
                        link_tag.attrib["href"] = (
                            os.path.join(config.page_images_url_root, img_split[0]) + config.page_image_extension
                        )
                    if len(img_split) == 2:
                        link_tag.attrib["large-img"] = (
                            os.path.join(config.page_images_url_root, img_split[1]) + config.page_image_extension
                        )
                    else:
                        link_tag.attrib["large-img"] = (
                            os.path.join(config.page_images_url_root, img_split[0]) + config.page_image_extension
                        )
                    link_tag.text = f'page {el.attrib["n"]}'
                    if config.external_page_images:
                        link_tag.attrib["target"] = "_blank"
                    else:
                        link_tag.attrib["class"] = "page-image-link"
                        link_tag.attrib["data-gallery"] = ""
                else:  # the page's number alone, as clients set it off as they like
                    el.text = el.attrib["n"]
                grand_parent = el.getparent().getparent()
                if grand_parent.attrib["class"] == "xml-row":
                    # Move page outside of table row to avoid display issues
                    tail = etree.Element("span")
                    tail.text = el.tail
                    el.tail = ""
                    great_grand_parent = grand_parent.getparent()
                    grand_parent_index = great_grand_parent.index(grand_parent)
                    el_index = el.getparent().index(el)
                    great_grand_parent.insert(grand_parent_index + 1, el)
                    parent.insert(el_index, tail)
            if el.tag == "graphic":
                if config.page_images_url_root:
                    imgs = el.attrib["facs"].split()
                    current_graphic_img.append(imgs[0])
                    el.attrib["src"] = os.path.join(config.page_images_url_root, imgs[0])
                    el.tag = "img"
                    el.attrib["class"] = "inline-img"
                    el.attrib["data-gallery"] = ""
                    el.attrib["inline-img"] = ""
                    el.attrib["alt"] = "illustrative image"
                    if len(imgs) > 1:
                        el.attrib["large-img"] = os.path.join(config.page_images_url_root, imgs[1])
                    else:
                        el.attrib["large-img"] = os.path.join(config.page_images_url_root, imgs[0])
                    del el.attrib["url"]
            elif el.tag == "ptr":
                if "facs" in el.attrib and config.page_images_url_root:
                    el.tag = "a"
                    el.attrib["href"] = os.path.join(config.page_images_url_root, el.attrib["facs"])
                    el.text = el.attrib["rend"]
                    el.attrib["external-img"] = ""
                    el.attrib["class"] = "external-img"
                    el.attrib["large-img"] = el.attrib["href"]
                    del el.attrib["rend"]
                    del el.attrib["facs"]
                    el.attrib["data-gallery"] = ""
            elif el.tag == "philoHighlight":
                word_match = re.match(word_regex, el.tail, re.U)
                if word_match:
                    el.text = el.tail[: word_match.end()]
                    el.tail = el.tail[word_match.end() :]
                el.tag = "span"
                el.attrib["class"] = "highlight"
            elif el.tag == "start-passage":
                passage_number = el.attrib["n"]
                el.tag = "span"
                text_element_wrapper = passage_span(f"passage-{passage_number}", passage_number, el.tail[:])
                el.tail = ""
                parent = el.getparent()
                parent.insert(parent.index(el) + 1, text_element_wrapper)
                parent.remove(el)
                continue
            elif el.tag == "end-passage":
                el.tag = "span"
                el.attrib["id"] = f"end-passage-{passage_number}"
                el.attrib["n"] = passage_number
                passage_number = None
            if el.tag not in VALID_HTML_TAGS:
                el = xml_to_html_class(el)
            if passage_number is not None:
                if is_page is False:
                    if el.text:
                        text_element_wrapper = passage_span(f"passage-{passage_number}", passage_number, el.text[:])
                        el.text = ""
                        el.insert(0, text_element_wrapper)
                    if el.tail:
                        text_element_wrapper = passage_span(f"passage-{passage_number}", passage_number, el.tail[:])
                        el.tail = ""
                        parent = el.getparent()
                        parent.insert(parent.index(el) + 1, text_element_wrapper)
                elif el.tail:
                    text_element_wrapper = passage_span(f"passage-{passage_number}", passage_number, el.tail[:])
                    el.tail = ""
                    parent = el.getparent()
                    parent.insert(parent.index(el) + 1, text_element_wrapper)

        except Exception as exception:
            pass

    if start_end_pairs:
        # Make sure we did not miss element tails
        in_passage = False
        n_marker = ""
        for el in xml.iter():
            match = False
            class_name = ""
            if "class" in el.attrib and el.attrib["class"] == "passage-marker":
                in_passage = True
                n_marker = el.attrib["n"]
                continue
            elif "id" in el.attrib and el.attrib["id"].startswith("end-passage"):
                in_passage = False
                continue
            for child in el:
                if "class" in child.attrib and child.attrib["class"].startswith("passage-"):
                    if el.tail:
                        match = True
                        class_name = child.attrib["class"]
                        try:
                            n_marker = child.attrib["n"]
                        except KeyError:
                            pass
                    if "id " in child.attrib and child.attrib["id"].startswith("end-passage-"):
                        match = False
            if match:
                if isinstance(el.tail, str) and el.tail.strip():
                    text_element_wrapper = passage_span(class_name, n_marker, el.tail[:])
                    el.tail = ""
                    parent = el.getparent()
                    parent.insert(parent.index(el) + 1, text_element_wrapper)
            if in_passage is True and el.tail:
                text_element_wrapper = passage_span(f"passage-{n_marker}", n_marker, el.tail[:])
                el.tail = ""
                parent = el.getparent()
                parent.insert(parent.index(el) + 1, text_element_wrapper)
        # Make sure we do not have trailing spans after end marker
        passages_done = set()
        for el in xml.iter():
            if "id" in el.attrib and el.attrib["id"].startswith("end-passage"):
                passages_done.add(el.attrib["n"])
                continue
            if all(("n" in el.attrib, "class" in el.attrib)) and all(
                (
                    el.attrib["class"].startswith("passage"),
                    el.attrib["n"] in passages_done,
                )
            ):
                del el.attrib["class"]
                del el.attrib["n"]

    output = to_html(xml)
    output = convert_entities(output)

    if note:  ## Notes don't need to fetch images
        return (output, {})
    if not images:
        return (output, {})

    ## Page images
    output, images = page_images(
        config, output, current_obj_img, current_graphic_img, philo_id, start_byte=object_start_byte if window else None
    )
    return output, images


def page_images(config, output, current_obj_img, current_graphic_img, philo_id, start_byte=None):
    """Get page images. start_byte, where the text starts when it is a part of the object, has its first page."""
    # first get first page info in case the object doesn't start with a page tag
    if not config.page_images_url_root:
        return output, {}
    first_page_object = get_first_page(philo_id, config, start_byte=start_byte)
    if not first_page_object["filename"]:
        return output, {}
    if not current_obj_img:
        current_obj_img.append("")
    if first_page_object["start_byte"] and current_obj_img[0] != first_page_object["filename"][0]:
        if first_page_object["filename"]:
            page_href = (
                config.page_images_url_root + "/" + first_page_object["filename"][0] + config.page_image_extension
            )
            if config.external_page_images is False:
                if len(first_page_object["filename"]) == 2:
                    large_img = (
                        config.page_images_url_root
                        + "/"
                        + first_page_object["filename"][1]
                        + config.page_image_extension
                    )
                else:
                    large_img = (
                        config.page_images_url_root
                        + "/"
                        + first_page_object["filename"][0]
                        + config.page_image_extension
                    )
                output = (
                    '<span class="xml-pb-image"><a href="%s" large-img="%s" class="page-image-link" data-gallery>page %s</a></span>'
                    % (page_href, large_img, first_page_object["n"])
                    + output
                )
                if current_obj_img[0] == "":
                    current_obj_img[0] = first_page_object["filename"][0]
                else:
                    current_obj_img.insert(0, first_page_object["filename"][0])
            else:
                output = (
                    '<span class="xml-pb-image"><a href="%s" target="_blank">page %s</a></span>'
                    % (page_href, first_page_object["n"])
                    + output
                )
                return output, {}
        else:
            output = '<span class="xml-pb-image">page ' + str(first_page_object["n"]) + "</span>" + output
    ## Fetch all remaining imgs in document
    all_imgs = get_all_page_images(philo_id, config, current_obj_img)
    all_graphics = get_all_graphics(philo_id, config)
    img_obj = {
        "all_imgs": all_imgs,
        "current_obj_img": current_obj_img,
        "graphics": all_graphics,
        "current_graphic_img": current_graphic_img,
    }
    return output, img_obj


def get_first_page(philo_id, config, start_byte=None):
    """This function will fetch the first page of any given text object in case there's no <pb>
    starting the object: the page of start_byte, if given, for a part of it"""
    db = DB(config.db_path + "/data/")
    c = db.dbh.cursor()
    if len(philo_id) < 9:
        c.execute("select start_byte, end_byte from toms where philo_id=?", (" ".join([str(i) for i in philo_id]),))
        result = c.fetchone()
        if start_byte is None:
            start_byte = result["start_byte"]
        approx_id = f"{philo_id[0]} 0 0 0 0 0 0 %"
        try:
            c.execute(
                "select * from pages where philo_id like ? and CAST(end_byte AS INT) >= ? limit 1",
                (approx_id, start_byte),
            )
        except:
            return {"filename": "", "start_byte": ""}
    else:
        c.execute("select * from pages where philo_id like ? limit 1", (" ".join([str(i) for i in philo_id]),))
    page_result = c.fetchone()
    try:
        filename = page_result["facs"]
    except (IndexError, TypeError):
        filename = ""
    if not filename:
        try:
            filename = page_result["id"] or ""
        except (IndexError, TypeError):
            pass
    try:
        n = page_result["n"] or ""
        page = {
            "filename": filename.split(),
            "n": n,
            "start_byte": page_result["start_byte"],
            "end_byte": page_result["end_byte"],
        }
        return page
    except:  # Let's play it safe
        return {"filename": "", "start_byte": ""}


def get_all_page_images(philo_id, config, current_obj_imgs):
    """Get all page images"""
    if current_obj_imgs[0]:
        # We know there are images
        db = DB(config.db_path + "/data/")
        cursor = db.dbh.cursor()
        approx_id = str(philo_id[0]) + " 0 0 0 0 0 0 %"
        try:
            cursor.execute(
                'select * from pages where philo_id like ? and facs is not null and facs != ""', (approx_id,)
            )
            current_obj_imgs = set(current_obj_imgs)
            all_imgs = [tuple([f"{img}{config.page_image_extension}" for img in i["facs"].split()]) for i in cursor]
        except sqlite3.OperationalError:
            all_imgs = []
        if not all_imgs:
            try:
                cursor.execute(
                    'select * from pages where philo_id like ? and id is not null and id != ""', (approx_id,)
                )
                current_obj_imgs = set(current_obj_imgs)
                all_imgs = [tuple([f"{img}{config.page_image_extension}" for img in i["id"].split()]) for i in cursor]
            except sqlite3.OperationalError:
                return []
        return all_imgs
    else:
        return []


def get_all_graphics(philo_id, config):
    db = DB(config.db_path + "/data/")
    cursor = db.dbh.cursor()
    approx_id = str(philo_id[0]) + " 0 0 0 0 0 0 %"
    try:
        cursor.execute(
            'SELECT facs FROM graphics WHERE philo_id LIKE ? AND facs IS NOT NULL AND facs != "" ORDER BY ROWID',
            (approx_id,),
        )
        graphics = [i["facs"].split() for i in cursor if i["facs"]]
        return graphics
    except sqlite3.OperationalError:
        return []


def clean_tags(element, word_regex):
    """Remove all tags but <w>, which stays a span.xml-w with its attributes, as in concordances"""
    text = ""
    for child in element:
        text += clean_tags(child, word_regex)
    if element.tag == "philoHighlight":
        word_match = re.search(word_regex, element.tail)
        if word_match:
            return (
                '<span class="highlight">'
                + element.text
                + text
                + element.tail[: word_match.end()]
                + "</span>"
                + element.tail[word_match.end() :]
            )
        return '<span class="highlight">' + element.text + text + "</span>" + element.tail
    if element.tag == "w":
        attributes = "".join(f' {k}="{v.translate(ATTRIBUTE_ESCAPES)}"' for k, v in element.items() if k != "lang")
        return f'<span class="xml-w"{attributes}>{element.text}{text}</span>{element.tail}'
    return element.text + text + element.tail


def create_element(content):
    """Fail safe LXML element creation"""
    try:
        return etree.fromstring(content)
    except:
        return html.fromstring(content)


def passage_span(class_name, n, text):
    """The span of class_name and n (of a passage) around text, the text or tail of an element, kept as the others are
    in the tree: escaped, as in the file. Parsed again, its "&lt;" and "&gt;" were a "<" and a ">" which the
    convert_entities of the output made markup of (an "&lt;img onerror=...&gt;" ran), and its "&amp;" a bare "&". An
    empty text is kept too, so that the span has an end tag (<span ...></span>): HTML has no self-closing span, and the
    browser took the <span .../> of an element with no text for an open one, which coloured the rest of its parent as
    the passage, past its end. A passage starting right before a tag or a highlight starts with one."""
    span = etree.Element("span", {"class": class_name, "n": n})
    span.text = text
    return span

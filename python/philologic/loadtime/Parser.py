#!/var/lib/philologic5/philologic_env/bin/python3
"""PhiloLogic5 main parser"""

import os
import string
import sys
from bisect import bisect_right
from collections import Counter

import regex as re
from philologic.loadtime.OHCOVector import CompoundStack
from philologic.utils import (convert_entities, extract_full_date,
                              extract_integer)
from philologic.utils.choice import READINGS, choose_readings
from philologic.utils.ligatures import ligatures_as_letters

DEFAULT_TAG_TO_OBJ_MAP = {
    "div": "div",
    "div1": "div",
    "div2": "div",
    "div3": "div",
    "hyperdiv": "div",
    "front": "div",
    "note": "para",
    "p": "para",
    "sp": "para",
    "lg": "para",
    "epigraph": "para",
    "argument": "para",
    "postscript": "para",
    "opener": "para",
    "closer": "para",
    "stage": "para",
    "castlist": "para",
    "list": "para",
    "q": "para",
    "add": "para",
    "pb": "page",
    "ref": "ref",
    "graphic": "graphic",
    "l": "line",
    "ab": "line",
}

DEFAULT_METADATA_TO_PARSE = {
    "div": ["head", "type", "n", "id", "vol", "div_date"],
    "para": ["who", "speaker", "resp", "id"],  # for <sp> and <add> tags
    "page": ["n", "id", "facs"],
    "ref": ["target", "n", "type"],
    "graphic": ["facs"],
    "line": ["n", "id"],
}

DEFAULT_DOC_XPATHS = {
    "author": [
        ".//sourceDesc/bibl/author[@type='marc100']",
        ".//sourceDesc/bibl/author[@type='artfl']",
        ".//sourceDesc/bibl/author",
        ".//titleStmt/author",
        ".//sourceDesc/biblStruct/monogr/author/name",
        ".//sourceDesc/biblFull/titleStmt/author",
        ".//sourceDesc/biblFull/titleStmt/respStmt/name",
        ".//sourceDesc/biblFull/titleStmt/author",
        ".//sourceDesc/bibl/titleStmt/author",
    ],
    "title": [
        ".//sourceDesc/bibl/title[@type='marc245']",
        ".//sourceDesc/bibl/title[@type='artfl']",
        ".//sourceDesc/bibl/title",
        ".//titleStmt/title",
        ".//sourceDesc/bibl/titleStmt/title",
        ".//sourceDesc/biblStruct/monogr/title",
        ".//sourceDesc/biblFull/titleStmt/title",
    ],
    "author_dates": [".//sourceDesc/bibl/author/date", ".//titlestmt/author/date"],
    "create_date": [
        ".//profileDesc/creation/date",
        ".//fileDesc/sourceDesc/bibl/imprint/date",
        ".//sourceDesc/biblFull/publicationStmt/date",
        ".//profileDesc/dummy/creation/date",
        ".//fileDesc/sourceDesc/bibl/creation/date",
    ],
    "publisher": [
        ".//sourceDesc/bibl/imprint[@type='artfl']",
        ".//sourceDesc/bibl/imprint[@type='marc534']",
        ".//sourceDesc/bibl/imprint/publisher",
        ".//sourceDesc/biblStruct/monogr/imprint/publisher/name",
        ".//sourceDesc/biblFull/publicationStmt/publisher",
        ".//sourceDesc/bibl/publicationStmt/publisher",
        ".//sourceDesc/bibl/publisher",
        ".//publicationStmt/publisher",
        ".//publicationStmp",
    ],
    "pub_place": [
        ".//sourceDesc/bibl/imprint/pubPlace",
        ".//sourceDesc/biblFull/publicationStmt/pubPlace",
        ".//sourceDesc/biblStruct/monog/imprint/pubPlace",
        ".//sourceDesc/bibl/pubPlace",
        ".//sourceDesc/bibl/publicationStmt/pubPlace",
    ],
    "pub_date": [
        ".//sourceDesc/bibl/imprint/date",
        ".//sourceDesc/biblStruct/monog/imprint/date",
        ".//sourceDesc/biblFull/publicationStmt/date",
        ".//sourceDesc/bibFull/imprint/date",
        ".//sourceDesc/bibl/date",
        ".//text/front/docImprint/acheveImprime",
    ],
    "extent": [".//sourceDesc/bibl/extent", ".//sourceDesc/biblStruct/monog//extent", ".//sourceDesc/biblFull/extent"],
    "editor": [
        ".//sourceDesc/bibl/editor",
        ".//sourceDesc/biblFull/titleStmt/editor",
        ".//sourceDesc/bibl/title/Stmt/editor",
    ],
    "text_genre": [".//profileDesc/textClass/keywords[@scheme='genre']/term", ".//SourceDesc/genre"],
    "keywords": [".//profileDesc/textClass/keywords/list/item"],
    "language": [".//profileDesc/language/language"],
    "notes": [".//fileDesc/notesStmt/note", ".//publicationStmt/notesStmt/note"],
    "auth_gender": [".//profileDesc/textClass/keywords[@scheme='authorgender']/term"],
    "collection": [".//seriesStmt/title"],
    "period": [
        ".//profileDesc/textClass/keywords[@scheme='period']/list/item",
        ".//SourceDesc/period",
        ".//sourceDesc/period",
    ],
    "text_form": [".//profileDesc/textClass/keywords[@scheme='form']/term"],
    "structure": [".//SourceDesc/structure", ".//sourceDesc/structure"],
    "idno": [".//publicationStmt/idno/", ".//seriesStmt/idno/"],
}

TAG_EXCEPTIONS = [
    r"<hi[^>]*>",
    r"<emph[^>]*>",
    r"<\/hi>",
    r"<\/emph>",
    r"<orig[^>]*>",
    r"<\/orig>",
    r"<sic[^>]*>",
    r"<\/sic>",
    r"<abbr[^>]*>",
    r"<\/abbr>",
    r"<i>",
    r"</i>",
    r"<sup>",
    r"</sup>",
]

# For Asian script, try using this slightly-modified regex: r"[\p{L}\p{M}\p{N}\p{Po}]+|[&\p{L};]+"
TOKEN_REGEX = r"[\p{L}\p{M}\p{N}]+|[&\p{L};]+"

PUNCTUATION = r"\p{P}+"

# Tags whose content is never indexed. These are added to the suppress_tags defined in load configs.
DEFAULT_SUPPRESS_TAGS = {"gap"}

# Tags which open or close para and div level objects (or their containers). Used to detect when we
# leave the object containing an unclosed suppressed tag.
OBJECT_TAGS = {
    "p",
    "note",
    "epigraph",
    "list",
    "sp",
    "argument",
    "opener",
    "closer",
    "stage",
    "castlist",
    "add",
    "lg",
    "div",
    "div1",
    "div2",
    "div3",
    "hyperdiv",
    "front",
    "body",
    "back",
    "text",
}

CHARS_NOT_TO_INDEX = r"[\[\{\]\}]"

# The elements with no content even without a slash (<pb n="2">), as the FragmentParser of the formatters has them: what
# follows them is in their parent, for the readings of a <choice> as on the text page
CHOICE_EMPTY_TAGS = frozenset(("pb", "lb", "cb", "milestone", "br"))
# A start or end tag, and its name, with its namespace prefix
choice_tag_name = re.compile(r"<(/?)([A-Za-z_:][^\s/>]*)")
NO_CHOICE_STATUS = (True, True, None)  # of the text outside the readings of choices: shown, and indexed where it is

# Pre-compiled regexes used for parsing
join_hyphen_with_lb = re.compile(r"(\&shy;[\n \t]*<lb\/>)", re.I | re.M)
join_hyphen = re.compile(r"(\&shy;[\n \t]*)", re.I | re.M)
text_tag = re.compile(r"<text\W", re.I)
closed_text_tag = re.compile(r"</text\W", re.I)
tei_header_tag = re.compile(r"<teiHeader\b[^>]*(?<!/)>", re.I)
closed_tei_header_tag = re.compile(r"</teiHeader\W", re.I)
doc_body_tag = re.compile(r"<docbody", re.I)
body_tag = re.compile(r"<body\W", re.I)
div_tag = re.compile(r"<div\d*\b", re.I)  # div, div0, div1..., not divGen
closed_div_tag = re.compile(r"<\/div\d*\b", re.I)
# A suppressed tag with an attribute value: div[@type="notes"]
suppressed_with_value = re.compile(r"""([^\s\["']+)\[@([^\s=\]]+)=(["'])(.*)\3\]""")
para_tag = re.compile(r"<p\W", re.I)
quote_tag = re.compile(r"<q[ >]", re.I)
closed_quote_tag = re.compile(r"</q>", re.I)
parag_tag = re.compile(r"<p>", re.I)
parag_with_attrib_tag = re.compile(r"<p ", re.I)
closed_para_tag = re.compile(r"</p>", re.I)
note_tag = re.compile(r"<note\W", re.I)
closed_note_tag = re.compile(r"</note>", re.I)
epigraph_tag = re.compile(r"<epigraph\W", re.I)
closed_epigraph_tag = re.compile(r"</epigraph>", re.I)
list_tag = re.compile(r"<list\W", re.I)
closed_list_tag = re.compile(r"</list>", re.I)
sp_tag = re.compile(r"<sp\W", re.I)
closed_sp_tag = re.compile(r"</sp>", re.I)
speaker_tag = re.compile(r"<speaker\W", re.I)
closed_speaker_tag = re.compile(r"</speaker>")
argument_tag = re.compile(r"<argument\W", re.I)
closed_argument_tag = re.compile(r"</argument>", re.I)
opener_tag = re.compile(r"<opener\W", re.I)
closed_opener_tag = re.compile(r"</opener\W", re.I)
closer_tag = re.compile(r"<closer\W", re.I)
closed_closer_tag = re.compile(r"</closer\W", re.I)
stage_tag = re.compile(r"<stage\W", re.I)
closed_stage_tag = re.compile(r"</stage\W", re.I)
castlist_tag = re.compile(r"<castlist\W", re.I)
closed_castlist_tag = re.compile(r"</castlist\W", re.I)
page_tag = re.compile(r"<pb\W", re.I)
n_attribute = re.compile(r'n="([^"]*)', re.I)
line_group_tag = re.compile(r"<lg\W", re.I)
closed_line_group = re.compile(r"</lg\W", re.I)
line_tag = re.compile(r"<l\W", re.I)
ab_tag = re.compile(r"<ab\W", re.I)
closed_line_tag = re.compile(r"</l\W", re.I)
closed_ab_tag = re.compile(r"</ab\W", re.I)
sentence_tag = re.compile(r"<s\W", re.I)
closed_sentence_tag = re.compile(r"</s\W", re.I)
front_tag = re.compile(r"<front\W", re.I)
closed_front_tag = re.compile(r"</front\W", re.I)
attrib_matcher = re.compile(r"""(\S+)="?((?:.(?!"?\s+(?:\S+)=|[>"]))+.)"?""", re.I)
tag_matcher = re.compile(r"<(\/?\w+)[^>]*>?", re.I)
head_self_close_tag = re.compile(r"<head\/>", re.I)
head_tag = re.compile(r"<head", re.I)
closed_head_tag = re.compile(r"<\/head>", re.I)
any_tag = re.compile(r"<[^>]*>")
# A line break within a word, with the whitespace around it, which TEI ignores
LB_NO_BREAK = r"""\s*<lb\b[^>]*\bbreak=["']no["'][^>]*>\s*"""
apost_ent = re.compile(r"\&apos;", re.I)
macr_ent = re.compile(r"\&([A-Za-z])macr;", re.I)
inverted_ent = re.compile(r"\&inverted([a-zA-Z0-9]);", re.I)
supp_ent = re.compile(r"&supp([a-z0-9]);", re.I)
ligatures_ent = re.compile(r"\&([A-Za-z][A-Za-z])lig;", re.I)
type_attrib = re.compile(r'type="([^"]*)"', re.I)
n_attrib = re.compile(r'(?<![\w:.-])n="([^"]*)"', re.I)
bare_number = re.compile(r"(?:\d+|[IVXLCDM]+|[ivxlcdm]+)(?:[.\-]\d+)*(?:bis|ter|[a-z])?\.?")  # "2", "IV", "3.1", "2bis"
hyper_div_tag = re.compile(r"<hyperdiv\W", re.I)
div_num_tag = re.compile(r"<div(.)", re.I)
char_ents = re.compile(r"\&[a-zA-Z0-9\#][a-zA-Z0-9]*;", re.I)
newline_shortener = re.compile(r"\n\n*")
check_if_char_word = re.compile(r"\p{L}", re.I)
cap_char_or_num = re.compile(r"[A-Z0-9]")  # Capitals
ending_punctuation = re.compile(r"[%s]$" % string.punctuation.replace(")", "").replace("]", ""))
add_tag = re.compile(r"<add\W", re.I)
seg_attrib = re.compile(r"<seg \w+=", re.I)
abbreviation_tag = re.compile(r"""<abbr\b[^>]*?\bexpan=(["'])(.*?)\1[^>]*>(.*?)</abbr>""", re.I | re.S)
TOKEN_CHAR = re.compile(r"[\p{L}\p{M}\p{N}&;]", re.I)  # a character of a TOKEN_REGEX token
# The tags the tag handler does something with (an abbreviation with one inside is left as it is)
TAGS_WITH_HANDLERS = frozenset(
    "text /text q /q p note /note castlist /castlist sp /sp epigraph /epigraph argument /argument opener /opener "
    "closer /closer add /add list /list stage /stage speaker pb lg /lg l /l ab /ab s /s front /front body hyperdiv "
    "div /div index date ref graphic".split()
)
semi_colon_strip = re.compile(r"\A;?(\w+);?\Z")
h_tag = re.compile(r"<h(\d)>", re.I)

## Build a list of control characters to remove
## http://stackoverflow.com/questions/92438/stripping-non-printable-characters-from-a-string-in-python/93029#93029
tab_newline = re.compile(r"[\n|\t]")
control_chars = "".join(
    [i for i in [chr(x) for x in list(range(0, 32)) + list(range(127, 160))] if not tab_newline.search(i)]
)
control_char_re = re.compile(r"[%s]" % re.escape(control_chars))

# Entities regexes
entity_regex = [
    re.compile(r"(\&space;)", re.I),
    re.compile(r"(\&mdash;)", re.I),
    re.compile(r"(\&nbsp;)", re.I),
    re.compile(r"(\&para;)", re.I),
    re.compile(r"(\&sect;)", re.I),
    re.compile(r"(\&ast;)", re.I),
    re.compile(r"(\&commat;)", re.I),
    re.compile(r"(\&ldquo;)", re.I),
    re.compile(r"(\&laquo;)", re.I),
    re.compile(r"(\&rdquo;)", re.I),
    re.compile(r"(\&raquo;)", re.I),
    re.compile(r"(\&lsquo;)", re.I),
    re.compile(r"(\&rsquo;)", re.I),
    re.compile(r"(\&quot;)", re.I),
    re.compile(r"(\&sup[0-9]*;)", re.I),
    re.compile(r"(\&mdash;)", re.I),
    re.compile(r"(\&amp;)", re.I),
    re.compile(r"(\&deg;)", re.I),
    re.compile(r"(\&ndash;)", re.I),
    re.compile(r"(\&copy;)", re.I),
    re.compile(r"(\&gt;)", re.I),
    re.compile(r"(\&lt;)", re.I),
    re.compile(r"(\&frac[0-9]*;)", re.I),
    re.compile(r"(\&pound;)", re.I),
    re.compile(r"(\&colon;)", re.I),
    re.compile(r"(\&hyphen;)", re.I),
    re.compile(r"(\&dash;)", re.I),
    re.compile(r"(\&excl;)", re.I),
    re.compile(r"(\&dagger;)", re.I),
    re.compile(r"(\&ddagger;)", re.I),
    re.compile(r"(\&times;)", re.I),
    re.compile(r"(\&blank;)", re.I),
    re.compile(r"(\&dollar;)", re.I),
    re.compile(r"(\&cent;)", re.I),
    re.compile(r"(\&verbar;)", re.I),
    re.compile(r"(\&quest;)", re.I),
    re.compile(r"(\&hellip;)", re.I),
    re.compile(r"(\&percnt;)", re.I),
    re.compile(r"(\&middot;)", re.I),
    re.compile(r"(\&plusmn;)", re.I),
    re.compile(r"(\&sqrt;)", re.I),
    re.compile(r"(\&sol;)", re.I),
    re.compile(r"(\&sdash;)", re.I),
    re.compile(r"(\&equals;)", re.I),
    re.compile(r"(\&ornament;)", re.I),
    re.compile(r"(\&rule;)", re.I),
    re.compile(r"(\&prime;)", re.I),
    re.compile(r"(\&rsqb;)", re.I),
    re.compile(r"(\&lsqb;)", re.I),
    re.compile(r"(\&punc;)", re.I),
    re.compile(r"(\&cross;)", re.I),
    re.compile(r"(\&diamond;)", re.I),
    re.compile(r"(\&lpunctel;)", re.I),
    re.compile(r"(\&lsemicol;)", re.I),
    re.compile(r"(\&plus;)", re.I),
    re.compile(r"(\&minus;)", re.I),
    re.compile(r"(\&ounce;)", re.I),
    re.compile(r"(\&rindx;)", re.I),
    re.compile(r"(\&lindx;)", re.I),
    re.compile(r"(\&leaf;)", re.I),
    re.compile(r"(\&radic;)", re.I),
    re.compile(r"(\&dram;)", re.I),
    re.compile(r"(\&sun;)", re.I),
]

LINE_SPLITTER = re.compile(r"([^\n]+)")


def byte_positions(text):
    """A function giving the byte (in UTF-8) of character positions of text, asked for in increasing order"""
    if text.isascii():
        return lambda position: position
    last = [0, 0]  # the position last asked for, and its byte

    def byte(position):
        last[1] += len(text[last[0] : position].encode("utf8"))
        last[0] = position
        return last[1]

    return byte


class XMLParser:
    """Parses clean or dirty XML.
    This is a port of the PhiloLogic3 parser originally written by Mark Olsen in Perl.
    """

    # It indexes only one of the readings of a <choice> (see find_choices): the Loader writes it in db.locals.py, for the
    # formatters to show only one of them too
    choice_readings = True

    def __init__(
        self,
        output,
        docid,
        filesize,
        words_to_index=None,
        known_metadata={},
        tag_to_obj_map=DEFAULT_TAG_TO_OBJ_MAP,
        metadata_to_parse=DEFAULT_METADATA_TO_PARSE,
        file_type="xml",
        lowercase_index=True,
        lemmas=None,
        **parse_options,
    ):
        """Initialize class"""
        self.types = ["doc", "div1", "div2", "div3", "para", "sent", "word"]
        self.parallel_type = "page"
        self.output = output
        self.docid = docid
        self.tag_to_obj_map = tag_to_obj_map
        self.metadata_to_parse = {}
        for obj in metadata_to_parse:
            self.metadata_to_parse[obj] = set(metadata_to_parse[obj])

        # Initialize an OHCOVector Stack. operations on this stack produce all parser output.
        self.v = CompoundStack(
            self.types,
            self.parallel_type,
            docid=docid,
            out=output,
            ref="ref",
            line="line",
            graphic="graphic",
            punctuation="punct",
        )

        self.filesize = filesize
        self.known_metadata = known_metadata

        if words_to_index:
            self.words_to_index = words_to_index
            self.defined_words_to_index = True
        else:
            self.defined_words_to_index = False

        if "file_type" in parse_options:
            self.file_type = parse_options["file_type"]
        else:
            self.file_type = "xml"

        # List of global variables used for the tag handler
        if "token_regex" in parse_options:
            self.token_regex = re.compile(r"(%s)" % parse_options["token_regex"], re.I)
        else:
            self.token_regex = re.compile(r"(%s)" % TOKEN_REGEX, re.I)

        if "sentence_breakers" in parse_options:
            self.sentence_breakers = parse_options["sentence_breakers"]
        else:
            self.sentence_breakers = []

        if "punctuation" in parse_options:
            self.punct_regex = re.compile(rf"""{parse_options["punctuation"]}""")
        else:
            self.punct_regex = re.compile(rf"{PUNCTUATION}")

        # Tags in DEFAULT_SUPPRESS_TAGS are always suppressed: load configs can add tags, but not remove these. A tag
        # given with an attribute value (div[@type="notes"]) is suppressed when it has that value.
        suppressed_names = set(DEFAULT_SUPPRESS_TAGS)
        self.suppressed_values = {}  # names of tags suppressed with an attribute value: regexes of their values
        for suppressed in parse_options.get("suppress_tags", []):
            with_value = suppressed_with_value.fullmatch(suppressed.strip()) if suppressed else None
            if with_value:
                name, attribute, _, value = with_value.groups()
                value = re.compile(rf"""\s{re.escape(attribute)}\s*=\s*(["']){re.escape(value)}\1""")
                self.suppressed_values.setdefault(name, []).append(value)
            elif suppressed:
                suppressed_names.add(suppressed)
        for name in suppressed_names & self.suppressed_values.keys():  # suppressed whatever their attributes
            del self.suppressed_values[name]
        self.suppress_tags = suppressed_names | self.suppressed_values.keys()
        self.in_suppressed_tag = False
        self.suppressed_tag_stack = []  # suppressed tags and object tags opened inside a suppressed tag
        # The readings of <choice> elements not both shown and indexed where they are: see find_choices
        self.choice_bounds, self.choice_statuses = [], []
        self.choice_content = None  # the content find_choices reads, before cleanup_content moves tags out of words
        self.line_offsets = []  # with choices, the byte offset of each line of the content

        if "break_apost" in parse_options:
            self.break_apost = parse_options["break_apost"]
        else:
            self.break_apost = True

        if "chars_not_to_index" in parse_options:
            self.chars_not_to_index = re.compile(r"%s" % parse_options["chars_not_to_index"], re.I)
        else:
            self.chars_not_to_index = re.compile(r"%s" % CHARS_NOT_TO_INDEX, re.I)

        if "break_sent_in_line_group" in parse_options:
            self.break_sent_in_line_group = parse_options["break_sent_in_line_group"]
        else:
            self.break_sent_in_line_group = False

        if "tag_exceptions" in parse_options:
            tag_exceptions = parse_options["tag_exceptions"]
        else:
            tag_exceptions = TAG_EXCEPTIONS

        # Tags which don't break words, which div heads lose without a space
        self.in_word_tags = re.compile("|".join([*tag_exceptions, LB_NO_BREAK]), re.I)

        tag_exceptions = "|".join(tag_exceptions)
        try:
            compiled_tag = re.compile(
                rf'({parse_options["token_regex"]})({tag_exceptions})({parse_options["token_regex"]})({tag_exceptions})({parse_options["token_regex"]})?',
                re.I | re.M,
            )
        except:
            compiled_tag = re.compile(
                rf"({TOKEN_REGEX})({tag_exceptions})({TOKEN_REGEX})({tag_exceptions})({TOKEN_REGEX})?", re.I | re.M
            )
        self.tag_exceptions = compiled_tag

        if "join_hyphen_in_words" in parse_options:
            self.join_hyphen_in_words = parse_options["join_hyphen_in_words"]
        else:
            self.join_hyphen_in_words = True

        if "abbrev_expand" in parse_options:
            self.abbrev_expand = parse_options["abbrev_expand"]
        else:
            self.abbrev_expand = True

        if "long_word_limit" in parse_options:
            self.long_word_limit = parse_options["long_word_limit"]
        else:
            self.long_word_limit = 200

        if "flatten_ligatures" in parse_options:
            self.flatten_ligatures = parse_options["flatten_ligatures"]
        else:
            self.flatten_ligatures = True

        self.lemmas = lemmas

        self.metadata_sql_types = parse_options["metadata_sql_types"]

        self.lowercase_index = lowercase_index
        self.in_the_text = False
        self.in_text_quote = False
        self.in_front_matter = False
        self.in_quote_text_tag = False
        self.do_this_para = True
        self.in_a_note = False
        self.no_deeper_objects = False
        self.in_line_group = False
        self.open_div1 = False
        self.open_div2 = False
        self.open_div3 = False
        self.open_para = False
        self.open_sent = False
        self.open_page = False
        self.in_tagged_sentence = False
        self.got_a_div = False
        self.got_a_para = False
        self.context_div_level = 0  # the level of the div we are in
        self.open_div_tags = []  # (name, level, object) of the div tags (and front) not closed yet, innermost last
        self.div_tags_ended = Counter()  # div tags ended by another tag before their end tag, by name
        self.current_tag = "doc"
        self.in_a_word_tag = False
        self.current_div_id = ""
        self.current_div_level = 0
        self.in_seg = False

        self.last_sentence_marker = ""  # Caching the last sentence marker in case we need it for <s> tags

    def parse(self, text_input):
        """Top level function for reading a file and printing out the output."""
        self.input = text_input
        self.content = text_input.read()
        if div_tag.search(self.content):
            self.got_a_div = True
        if para_tag.search(self.content):
            self.got_a_para = True
        self.cleanup_content()

        # Begin by creating a document level object, just call it "text" for now.
        self.v.push("doc", "text", 0)

        # if the parser was created with known_metadata,
        # we can attach it to the newly created doc object here.
        # you can attach metadata to an object at any time between push() and pull().
        for k, v in self.known_metadata.items():
            self.v["doc"][k] = v

        # Split content into a list on newlines.
        self.content = self.content.split("\n")
        # self.content = DocumentContent(self.content)
        self.closed_suppressed_tags = self.find_closed_suppressed_tags()
        if self.choice_content is not None:
            self.choice_bounds, self.choice_statuses = self.find_choices(self.choice_content)
            self.choice_content = None
            self.line_offsets = [0]
            for line in self.content:
                self.line_offsets.append(self.line_offsets[-1] + len(line.encode("utf8")))

        self.bytes_read_in = 0
        self.line_count = 0
        in_tei_header = False
        for line in self.content:
            # Nothing in the TEI header starts the text, even a <text> element in a source description.
            if tei_header_tag.search(line):
                in_tei_header = True
            elif closed_tei_header_tag.search(line):
                in_tei_header = False
            # Let's start indexing words and objects at either the <text
            # of the <docbody tag.  We can add more.
            if self.in_the_text is False and not in_tei_header:
                if text_tag.search(line) or doc_body_tag.search(line) or body_tag.search(line):
                    self.in_the_text = True
                elif self.file_type == "html" and closed_head_tag.search(line):
                    self.in_the_text = True

            self.line_count += 1

            if line.startswith("<"):
                self.bytes_read_in += len(line.encode("utf8"))
                # TODO : implement DUMPXPATHS?
                if self.in_the_text:
                    self.tag_handler(line)
            else:
                self.word_handler(line)
                self.bytes_read_in += len(line.encode("utf8"))

        # if we have an open page, make sure we close it so it is properly stored
        if self.open_page:
            self.v.pull("page", self.bytes_read_in)
            self.open_page = False
        if self.open_div1 is True:
            self.close_div1(self.bytes_read_in)
        self.v["doc"].attrib["philo_doc_id"] = str(self.v["doc"].id[0])
        self.v.pull("doc", self.filesize)

    def cleanup_content(self):
        """Run various clean-ups before parsing."""
        # Replace carriage returns with spaces since they can give us all kinds of difficulties.
        self.content = self.content.replace("\r", " ")

        # Join hyphens
        if self.join_hyphen_in_words:
            self.content = join_hyphen_with_lb.sub(lambda match: "_" * len(match.group(1)), self.content)
            self.content = join_hyphen.sub(lambda match: "_" * len(match.group(1)), self.content)

        # Replace newlines with spaces.  Remember that we have seen lots of
        # tags with newlines, which can make a mess of things.
        self.content = self.content.replace("\n", " ")

        # The <choice> elements are read before abbreviations are expanded and the tags between letters are moved out
        # of words, as the formatters read them, with all their tags: the bytes stay where they were
        if "<choice" in self.content:
            self.choice_content = self.content

        # Abbreviation expander
        self.expansions = []  # (start, end) bytes of each expansion in the content, and the bytes of its parts
        self.expansion_starts = []
        self.word_ends = {}  # the end in the content of words joined across an abbreviation: their end in the file
        if self.abbrev_expand:
            self.content = self.expand_abbreviations(self.content)

        # An experimental inword tag spanner. For selected tags between letters, this replaces the tag with "_"
        # (in order to keep the byte count).  This is to allow indexing of words broken by tags.
        def replace_tag(m):
            if m[-1] is not None:
                return f"""{m[0]}{m[2]}{m[4]}{"_" * len(m[1])}{"_" * len(m[3])}"""
            else:
                return f"""{m[0]}{m[2]}{"_" * (len(m[1])+len(m[3]))}"""

        self.content = self.tag_exceptions.sub(lambda match: replace_tag(match.groups()), self.content)

        # Add newlines to the beginning and end of all tags
        self.content = self.content.replace("<", "\n<").replace(">", ">\n")

    def expand_abbreviations(self, content):
        """content with its abbreviations, as <abbr expan="en">&emacr;</abbr> or <abbr expan="Valerius Maximus">Val.
        Max.</abbr>, replaced by their expansion, which the index has: the letters following one, as in
        pres<abbr expan="en">&emacr;</abbr>t, move after its expansion, to make one word (present), and a space for each
        byte left keeps the byte count. The words of an expansion get the bytes of the abbreviation in the file (see
        file_bytes): of the word it expands, if it has as many words (Valerius gets those of Val.), else all of it."""
        output, position = [], 0
        byte = byte_positions(content)
        for match in abbreviation_tag.finditer(content):
            expansion, abbreviation = match.group(2), match.group(3)
            if match.start() < position or not expansion.strip() or not self.abbreviation_words(abbreviation):
                continue
            if any(self.has_handler(tag) for tag in any_tag.findall(abbreviation)):
                continue  # tags inside it which make objects (as pages): left as it is
            following_end = match.end()
            while following_end < len(content) and TOKEN_CHAR.match(content, following_end):
                following_end += 1
            text = expansion + content[match.end() : following_end]
            start = byte(match.start())
            abbreviation_start = byte(match.start(3))
            replaced_end = byte(following_end)
            text_end = start + len(text.encode("utf8"))
            # The parts of the expansion, and the bytes in the file of what each stands for
            expansion_words = [m.span() for m in re.finditer(r"\S+", expansion)]
            abbreviation_words = self.abbreviation_words(abbreviation)
            if len(expansion_words) != len(abbreviation_words):  # all of the abbreviation for each word
                expansion_words = [(expansion_words[0][0], expansion_words[-1][1])]
                abbreviation_words = [(abbreviation_words[0][0], abbreviation_words[-1][1])]
            parts = []
            for (x_start, x_end), (a_start, a_end) in zip(expansion_words, abbreviation_words):
                parts.append(
                    (
                        start + len(expansion[:x_start].encode("utf8")),
                        start + len(expansion[:x_end].encode("utf8")),
                        abbreviation_start + len(abbreviation[:a_start].encode("utf8")),
                        abbreviation_start + len(abbreviation[:a_end].encode("utf8")),
                    )
                )
            self.expansions.append((start, start + len(expansion.encode("utf8")), parts))
            self.expansion_starts.append(start)
            if following_end > match.end():  # a word joined across the abbreviation ends after the letters following it
                self.word_ends[text_end] = replaced_end
            output += [content[position : match.start()], text, " " * (replaced_end - text_end)]
            position = following_end
        output.append(content[position:])
        return "".join(output)

    @staticmethod
    def has_handler(tag):
        """Whether the tag handler does something with a tag (see TAGS_WITH_HANDLERS)"""
        try:
            name = tag_matcher.findall(tag)[0].lower()
        except IndexError:
            return False
        if re.fullmatch(r"/?div\d*", name):
            name = "/div" if name.startswith("/") else "div"
        return name in TAGS_WITH_HANDLERS

    @staticmethod
    def abbreviation_words(abbreviation):
        """(start, end) of the words of an abbreviation, between spaces, its tags left out (as those of <w>)"""
        words, start, end = [], None, None
        for match in re.finditer(r"<[^>]*>|\s+|[^<\s]+", abbreviation):
            if match.group()[0] == "<":
                continue
            if match.group()[0].isspace():
                if start is not None:
                    words.append((start, end))
                start = None
            else:
                start = match.start() if start is None else start
                end = match.end()
        if start is not None:
            words.append((start, end))
        return words

    def file_bytes(self, start_byte, end_byte):
        """The bytes in the file of a record from start_byte to end_byte in the content: in an expansion of an
        abbreviation (see expand_abbreviations), those of what it stands for"""
        if self.expansions:
            number = bisect_right(self.expansion_starts, start_byte) - 1
            if number >= 0 and start_byte < self.expansions[number][1]:
                parts = self.expansions[number][2]
                start_byte = next((part[2] for part in parts if start_byte < part[1]), parts[-1][2])
            number = bisect_right(self.expansion_starts, end_byte - 1) - 1
            if number >= 0 and end_byte <= self.expansions[number][1]:
                parts = self.expansions[number][2]
                end_byte = next((part[3] for part in parts if end_byte <= part[1]), parts[-1][3])
        return start_byte, end_byte

    def is_suppressed(self, name, tag):
        """Whether a start tag is suppressed: its name is, with no attribute value or one the tag has"""
        if name not in self.suppress_tags:
            return False
        values = self.suppressed_values.get(name)
        return values is None or any(value.search(tag) for value in values)

    def is_tracked_tag(self, name, is_self_closing):
        """Suppressed and object open tags, which we match with their closing tags to find the extent of suppressed tags."""
        return not is_self_closing and (name in self.suppress_tags or name.lower() in OBJECT_TAGS)

    def find_closed_suppressed_tags(self):
        """Return the line numbers of suppressed tags which are closed before their parent object ends.
        Tags left unclosed have no content to suppress: this is typically dirty XML using them as empty tags."""
        closed_suppressed_tags = set()
        open_tags = []
        open_tag_counts = {}
        for line_num, line in enumerate(self.content):
            if not line.startswith("<"):
                continue
            try:
                name = tag_matcher.findall(line)[0]
            except IndexError:
                continue
            if name.startswith("/"):
                name = name[1:]
                if open_tag_counts.get(name):
                    # Close the most recent matching tag: any tags opened after it were left unclosed
                    while True:
                        open_name, open_line_num, suppressed = open_tags.pop()
                        open_tag_counts[open_name] -= 1
                        if open_name == name:
                            if suppressed:
                                closed_suppressed_tags.add(open_line_num)
                            break
            elif self.is_tracked_tag(name, line.rstrip().endswith("/>")):
                open_tags.append((name, line_num, self.is_suppressed(name, line)))
                open_tag_counts[name] = open_tag_counts.get(name, 0) + 1
        return closed_suppressed_tags

    def find_choices(self, content):
        """The bytes of the content (with its tags, all of them in their place) in the readings of <choice> elements
        (see philologic.utils.choice) which the text doesn't both show and index where they are, with their status:
        sorted start bytes, each with the (shown, indexed, span) of the bytes up to the next. The words of a reading
        indexed but not shown are indexed at the span, the start and end bytes of the text of the reading shown
        instead, so that its hits highlight that. The rule applies again to the choices inside the readings shown and
        indexed. Choices are read as the formatters read them: an end tag closes the last element still open if it has
        its name, and is nothing otherwise; a choice that is never closed is text like any other."""
        lines = content.replace("<", "\n<").replace(">", ">\n").split("\n")
        offsets = [0]  # the byte offset of each line, as parse counts them
        for line in lines:
            offsets.append(offsets[-1] + len(line.encode("utf8")))
        choices = []  # the outermost choices, as [name, start line, end line, elements inside it]
        stack = []
        for line_num, line in enumerate(lines):
            if not line.startswith("<") or not (stack or line.startswith("<choice")):
                continue
            match = choice_tag_name.match(line)
            if match is None:
                continue
            closing, name = match.groups()
            if closing:
                if stack and stack[-1][0] == name:
                    stack.pop()[2] = line_num
                continue
            local_name = name[name.index(":") + 1 :] if ":" in name else name
            if not stack and local_name != "choice":
                continue
            element = [name, line_num, None, []]
            (stack[-1][3] if stack else choices).append(element)
            if line.rstrip().endswith("/>") or local_name in CHOICE_EMPTY_TAGS:
                element[2] = line_num
            else:
                stack.append(element)

        status = {}

        def local(element):
            name = element[0]
            return name[name.index(":") + 1 :] if ":" in name else name

        def mark(element, value):
            if value != NO_CHOICE_STATUS:
                for line_num in range(element[1], element[2] + 1):
                    status[line_num] = value

        def text_span(reading):
            """The start and end bytes of the text the reading shows: its first and last characters other than spaces"""
            start = end = None
            for line_num in range(reading[1] + 1, reading[2]):
                line = lines[line_num]
                if line.startswith("<") or not status.get(line_num, NO_CHOICE_STATUS)[0] or not line.strip():
                    continue
                if start is None:
                    start = offsets[line_num] + len(line[: len(line) - len(line.lstrip())].encode("utf8"))
                end = offsets[line_num] + len(line.rstrip().encode("utf8"))
            if start is None:  # nothing shown but tags, or spaces: right after its start tag
                start = end = offsets[reading[1] + 1]
            return start, end

        def resolve(element, shown, indexed, span):
            """Mark the lines of the readings of the choices in element, whose text is shown or not, indexed or not,
            at span if not where it is"""
            readings = []
            if local(element) == "choice":
                readings = [child for child in element[3] if local(child) in READINGS]
            if not readings:
                for child in element[3]:
                    resolve(child, shown, indexed, span)
                return
            shown_reading, indexed_reading = choose_readings([local(reading) for reading in readings])
            reading_ids = {id(reading) for reading in readings}
            for child in element[3]:
                if id(child) not in reading_ids:
                    resolve(child, shown, indexed, span)
            for position, reading in enumerate(readings):
                if position == shown_reading:
                    value = (shown, indexed and position == indexed_reading, span)
                    mark(reading, value)
                    for child in reading[3]:
                        resolve(child, *value)
                elif position != indexed_reading:
                    mark(reading, (False, False, None))
            if indexed_reading != shown_reading:
                reading = readings[indexed_reading]
                value = (False, False, None)
                if indexed:
                    value = (False, True, span if span is not None else text_span(readings[shown_reading]))
                mark(reading, value)
                for child in reading[3]:
                    resolve(child, *value)

        for choice in choices:
            if choice[2] is not None:
                resolve(choice, *NO_CHOICE_STATUS)
        bounds, statuses = [], []
        for line_num in sorted(status):
            for start, value in ((offsets[line_num], status[line_num]), (offsets[line_num + 1], NO_CHOICE_STATUS)):
                if bounds and bounds[-1] == start:
                    bounds.pop()
                    statuses.pop()
                if not statuses or statuses[-1] != value:
                    bounds.append(start)
                    statuses.append(value)
        return bounds, statuses

    def choice_status(self, byte):
        """The (shown, indexed, span) of the byte of the content (see find_choices)"""
        position = bisect_right(self.choice_bounds, byte) - 1
        return NO_CHOICE_STATUS if position < 0 else self.choice_statuses[position]

    def is_shown(self, line_num):
        """Whether the line is shown, not in a reading of a <choice> other than the one shown"""
        return not self.choice_bounds or self.choice_status(self.line_offsets[line_num])[0]

    def skip_suppressed_tag(self, tag, tag_name):
        """Track suppressed tags. Returns True if the tag is a suppressed tag or is inside one, and should be skipped."""
        is_closing = tag_name.startswith("/")
        name = tag_name.lstrip("/")
        is_self_closing = tag.rstrip().endswith("/>")
        if self.in_suppressed_tag is False:
            if is_closing or not self.is_suppressed(name, tag):
                return False
            # Self-closing and unclosed tags have no content to suppress
            if self.line_count - 1 in self.closed_suppressed_tags:
                self.suppressed_tag_stack.append(name)
                self.in_suppressed_tag = True
            return True

        if is_closing and name in self.suppressed_tag_stack:
            # Close the most recent matching tag, along with any unclosed tags opened inside it
            while self.suppressed_tag_stack.pop() != name:
                pass
            self.in_suppressed_tag = bool(self.suppressed_tag_stack)
            return True
        if not is_closing and self.is_tracked_tag(name, is_self_closing):
            self.suppressed_tag_stack.append(name)

        # Keep page breaks so that page numbers stay correct after the suppressed tag
        return not page_tag.search(tag)

    def tag_handler(self, tag):
        """Tag handler for parser."""
        start_byte = self.bytes_read_in - len(tag.encode("utf8"))
        try:
            tag_name = tag_matcher.findall(tag)[0]
        except IndexError:
            tag_name = "unparsable_tag"
        if not self.skip_suppressed_tag(tag, tag_name):
            if not tag_name.startswith("/"):
                self.current_tag = tag_name

            # print tag_name, start_byte
            # Handle <q> tags
            if text_tag.search(tag) and self.in_text_quote:
                self.in_quote_text_tag = True
            if closed_text_tag.search(tag):
                self.in_quote_text_tag = False
            if quote_tag.search(tag):
                self.in_text_quote = True
            if closed_quote_tag.search(tag):
                self.in_text_quote = False

            # Word tags: store attributes to be attached to the actual word in word_handler
            if self.current_tag == "w":
                self.word_tag_attributes = self.get_attributes(tag)
                if self.flatten_ligatures:  # its lemma and other properties have their ligatures as letters, as words do
                    self.word_tag_attributes = [
                        (name, ligatures_as_letters(value)) for name, value in self.word_tag_attributes
                    ]

            # Paragraphs
            elif parag_tag.search(tag) or parag_with_attrib_tag.search(tag):
                do_this_para = True
                if self.in_a_note:
                    do_this_para = False
                if self.no_deeper_objects:
                    do_this_para = False
                if do_this_para:
                    if self.open_para:  # account for unclosed paragraph tags
                        para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                        self.close_para(para_end_byte)
                    self.v.push("para", tag_name, start_byte)
                    self.get_object_attributes(tag, tag_name, "para")
                    self.open_para = True

            # Notes: treat as para objects and set flag to not set paras in notes.
            elif note_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.in_a_note = True

            # Epigraph: treat as paragraph objects
            elif epigraph_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.no_deeper_objects = True
            elif closed_epigraph_tag.search(tag):
                self.close_para(self.bytes_read_in)
                self.no_deeper_objects = False
                self.open_para = False

            # LIST: treat as para objects
            elif list_tag.search(tag) and not self.no_deeper_objects:
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")

            # SPEECH BREAKS: treat them as para objects
            elif sp_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.no_deeper_objects = True
            elif closed_sp_tag.search(tag):
                self.close_para(self.bytes_read_in)
                self.no_deeper_objects = False
                self.open_para = False

            # Speaker tags: we attach them to the parent <sp>
            elif speaker_tag.search(tag):
                if self.open_para:
                    read_more = True
                    next_line_num = self.line_count
                    speaker_name = ""
                    while read_more:
                        next_line = self.content[next_line_num]
                        if next_line.startswith("<"):  # we've reached the next tag
                            break
                        speaker_name += next_line.strip()
                        next_line_num += 1
                    speaker_name = re.sub(r"\.$", "", speaker_name)  # trailing period often found in speaker names
                    self.v["para"]["speaker"] = speaker_name.title()

            # ARGUMENT BREAKS: treat them as para objects
            elif argument_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.no_deeper_objects = True
            elif closed_argument_tag.search(tag):
                self.close_para(self.bytes_read_in)
                self.no_deeper_objects = False
                self.open_para = False

            # OPENER BREAKS: treat them as para objects
            elif opener_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.no_deeper_objects = True
            elif closed_opener_tag.search(tag):
                self.close_para(self.bytes_read_in)
                self.no_deeper_objects = False
                self.open_para = False

            # CLOSER BREAKS: treat them as para objects
            elif closer_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.no_deeper_objects = True
            elif closed_closer_tag.search(tag):
                self.close_para(self.bytes_read_in)
                self.no_deeper_objects = False
                self.open_para = False

            # STAGE DIRECTIONS: treat them as para objects
            # TODO: what to do with stage direction??? deactivated to avoid clashing with <sp> tags
            elif stage_tag.search(tag) and not self.no_deeper_objects:
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
            elif closed_stage_tag.search(tag) and not self.no_deeper_objects:
                self.close_para(self.bytes_read_in)
                self.open_para = False

            # CAST LIST: treat them as para objects
            elif castlist_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")

            # Handle <add> tags as a para.
            elif add_tag.search(tag):
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
                self.no_deeper_objects = True
            elif tag == "</add>":
                self.close_para(self.bytes_read_in)
                self.no_deeper_objects = False

            # PAGE BREAKS: this updates the currentpagetag or sets it to "na" if not found.
            elif page_tag.search(tag):
                if self.open_page:
                    page_end_tag = self.bytes_read_in - len(tag.encode("utf8"))
                    self.v.pull("page", page_end_tag)
                    self.open_page = False
                self.v.push("page", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "page")
                try:
                    n = self.v["page"]["n"]
                    n = n.replace(" ", "_").replace("-", "_").lower()
                    if not n:
                        n = "na"
                except KeyError:
                    n = "na"
                self.v["page"]["n"] = n
                self.open_page = True

            # LINE GROUP TAGS: treat linegroups same a paragraphs, set or unset the global
            # variable self.in_line_group.
            elif line_group_tag.search(tag) and not self.no_deeper_objects:
                if self.break_sent_in_line_group:
                    self.in_line_group = True
                if self.open_para:  # account for unclosed paragraph tags
                    para_end_byte = self.bytes_read_in - len(tag.encode("utf8"))
                    self.close_para(para_end_byte)
                self.open_para = True
                self.v.push("para", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "para")
            elif closed_line_group.search(tag):
                self.in_line_group = False
                self.close_para(self.bytes_read_in)

            # END LINE TAG: use this to break "sentences" if self.in_line_group.  This is
            # if to set searching in line groups to lines rather than sentences.
            elif line_tag.search(tag):
                if self.in_line_group and self.break_sent_in_line_group:
                    self.v.push("sent", tag_name, start_byte)
                    self.v.pull("sent", self.bytes_read_in)
                # Create line parallel object
                self.v.push("line", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "line")
                self.v["line"].attrib["doc_id"] = self.docid
            elif closed_line_tag.search(tag):
                if self.in_line_group and self.break_sent_in_line_group:
                    self.v.pull("sent", self.bytes_read_in)
                self.v.pull("line", self.bytes_read_in)

            if ab_tag.search(tag):
                # Create line parallel object
                self.v.push("line", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "line")
                self.v["line"].attrib["doc_id"] = self.docid
            elif closed_ab_tag.search(tag):
                self.v.pull("line", self.bytes_read_in)

            # SENTENCE TAG: <s> </s>.  We have never seen a sample of these
            # but let's add the required code to note the beginning of a new
            # sentence and to turn off automatic sentence tagging
            elif sentence_tag.search(tag):
                if self.open_sent or self.in_tagged_sentence:
                    self.close_sent(self.bytes_read_in)
                self.v.push("sent", tag_name, start_byte)
                self.in_tagged_sentence = True
                self.open_sent = True
            elif closed_sentence_tag.search(tag):
                self.close_sent(self.bytes_read_in)
                self.in_tagged_sentence = False
                self.open_sent = False

            # TODO: handle docbody

            # FRONT: Treat <front as a <div
            # TODO : test for inner divs as in Philo3???
            elif front_tag.search(tag):
                if self.open_div1:
                    self.close_div1(start_byte)
                self.in_front_matter = True
                self.v.push("div1", "front", start_byte)
                self.current_div_id = self.v["div1"].id
                self.get_object_attributes(tag, tag_name, "div1")
                self.context_div_level = 1
                self.open_div1 = True
                self.open_div_tags.append(("front", 1, self.v["div1"]))
            elif closed_front_tag.search(tag):
                self.in_front_matter = False
                positions = range(len(self.open_div_tags) - 1, -1, -1)
                front = next((i for i in positions if self.open_div_tags[i][0] == "front"), -1)
                self.end_div_tags(front + 1)
                del self.open_div_tags[front:]
                self.context_div_level = self.open_div_tags[-1][1] if self.open_div_tags else 0
                self.close_div1(self.bytes_read_in)

            # BODY TAG: Let's set it as a <div object if we have no divs in the document.
            # These tend to carry on as FRONTMATTER. Don't have to check for lower divs, etc.
            elif body_tag.search(tag) and not self.got_a_div:
                self.v.push("div1", tag_name, start_byte)
                self.current_div_id = self.v["div1"].id
                self.context_div_level = 1
                self.v["div1"].attrib["philo_div1_id"] = " ".join(str(i) for i in self.v["div1"].id[:2])
                self.open_div1 = True
                div_head = self.get_div_head(tag)
                if "[NA]" in div_head or "[na]" in div_head:
                    div_head = "Document Body"
                self.v["div1"]["head"] = div_head

            # HyperDiv: This is a Brown WWP construct. It is defined as a place to put
            # a number of different kinds of information which are related to the body
            # of the text but do not appear directly within its flow, for instance footnotes,
            # acrostics, and castlist information which is not printed in the text but
            # is required to provide IDREFs for the who attribute on <speaker>.
            elif hyper_div_tag.search(tag):
                if self.open_div1:
                    self.close_div1(start_byte)
                self.context_div_level = 1
                self.open_div1 = True
                self.v.push("div1", tag_name, start_byte)
                self.current_div_id = self.v["div1"].id
                self.v["div1"]["head"] = "[HyperDiv]"
                self.open_div_tags.append(("hyperdiv", 1, self.v["div1"]))  # (it has no end tag)

            # h1, h2, h3 tags should be considered markers for divs in HTML files
            # what follows the h tags are the content for that div, so we use implied close
            if self.file_type == "html" and h_tag.search(tag):
                self.context_div_level = int(h_tag.search(tag).groups()[0])
                if self.context_div_level > 3:
                    self.content_div_level = 3
                if self.context_div_level == 1:
                    if self.open_div1:
                        self.close_div1(start_byte)
                    self.open_div1 = True
                elif self.context_div_level == 2:
                    if self.open_div2:
                        self.close_div2(start_byte)
                    self.open_div2 = True
                elif self.context_div_level == 3:
                    if self.open_div3:
                        self.close_div3(start_byte)
                    self.open_div3 = True
                current_div = f"div{self.context_div_level}"
                self.v.push(current_div, tag_name, start_byte)
                look_ahead = self.line_count
                read_more = True
                div_head = ""
                while read_more:
                    try:
                        next_line = self.content[look_ahead]
                    except IndexError:
                        break
                    if re.search(r"</h1|h2|h3>", next_line, re.I):
                        break
                    div_head += next_line
                    look_ahead += 1
                div_head = self.clear_char_ents(div_head)
                div_head = self.latin1_ents_to_utf8(div_head)
                div_head = self.convert_other_ents(div_head)
                div_head = self.remove_head_tags(div_head)
                div_head = div_head.replace("_", "")
                div_head = div_head.replace("\t", "")
                div_head = " ".join(div_head.split())  # remove double or more spaces
                div_head = div_head.replace("[", "").replace("]", "")
                div_head = div_head.replace('"', "")
                div_head = div_head.strip()
                div_head = self.remove_control_chars(div_head)
                div_head = convert_entities(div_head)
                div_head = div_head.replace('"', "")
                self.v[current_div]["head"] = div_head

            # DIV TAGS: set division levels and print out div info. A couple of assumptions:
            # - I assume divs are numbered 1,2,3.
            # - I output <head> info where I find it.  This could also be modified to output
            #   a structured table record with div type, and other attributes, along with
            #   the Philoid and head for searching under document levels.
            # The end of a div tag: of the object its start tag opened, if no other div ended it before. A numbered
            # end tag of another name than the div tags still open ends the innermost one of its level, unless a div
            # tag of its name was ended before; an unnumbered one ends nothing (as in <div1>...</div><div2>, numbered
            # divs whose numbers give their levels)
            elif closed_div_tag.search(tag):
                name = tag_name[1:].lower()
                positions = range(len(self.open_div_tags) - 1, -1, -1)
                position = next((i for i in positions if self.open_div_tags[i][0] == name), None)
                if position is None and self.div_tags_ended[name]:
                    self.div_tags_ended[name] -= 1
                elif position is None and name != "div":
                    level = int(name[3:]) + (1 if self.in_front_matter and int(name[3:]) < 3 else 0)  # (front: a div1)
                    divs = (
                        i for i in positions if self.open_div_tags[i][1] == level and self.open_div_tags[i][0][:3] == "div"
                    )
                    position = next(divs, None)
                if position is not None:
                    _, level, div_object = self.open_div_tags[position]
                    self.end_div_tags(position + 1)
                    del self.open_div_tags[position]
                    if getattr(self, f"open_div{level}") and self.v[f"div{level}"] is div_object:
                        getattr(self, f"close_div{level}")(self.bytes_read_in)
                self.context_div_level = self.open_div_tags[-1][1] if self.open_div_tags else 0
                self.no_deeper_objects = False
            # Divs: division levels, from their number (1, 2 or 3) or else the level of the div they are in (in the
            # front matter, a div1, always), with the <head> found in them. Self-closing divs are empty: no object.
            elif div_tag.search(tag) and tag.rstrip().endswith("/>"):
                pass
            elif div_tag.search(tag):
                number = tag_name[3:]
                if number.isdigit() and 1 <= int(number) <= 3 and not self.in_front_matter:
                    div_level = int(number)
                    position = len(self.open_div_tags)
                    while position and self.open_div_tags[position - 1][1] >= div_level:  # their end tags left out
                        position -= 1
                    self.end_div_tags(position)
                else:
                    div_level = min(self.context_div_level + 1, 3)  # deeper divs take the place of the div3
                self.context_div_level = div_level

                # TODO: ignore divs inside of internal text tags.  Setable
                # from configuration.  But we will bump the para and sent args
                div_type = "div%d" % div_level
                if div_type == "div1":
                    if self.open_div1:
                        self.close_div1(start_byte)
                    self.open_div1 = True
                    self.v.push("div1", tag_name, start_byte)
                    self.current_div_id = self.v["div1"].id
                    self.v["div1"]["head"] = self.get_div_head(tag)
                    self.get_object_attributes(tag, tag_name, object_type="div1")
                elif div_type == "div2":
                    if self.open_div2:
                        self.close_div2(start_byte)
                    self.open_div2 = True
                    self.v.push("div2", tag_name, start_byte)
                    self.current_div_id = self.v["div2"].id
                    self.v["div2"]["head"] = self.get_div_head(tag)
                    self.get_object_attributes(tag, tag_name, object_type="div2")
                else:
                    if self.open_div3:
                        self.close_div3(start_byte)
                    self.open_div3 = True
                    self.v.push("div3", tag_name, start_byte)
                    self.current_div_id = self.v["div3"].id
                    self.v["div3"]["head"] = self.get_div_head(tag)
                    self.get_object_attributes(tag, tag_name, object_type="div3")
                self.open_div_tags.append((tag_name.lower(), div_level, self.v[div_type]))

                if "type" in self.v[div_type]:
                    if self.v[div_type]["type"] == "notes":
                        self.no_deeper_objects = True

                # We are handling the case of index tags containing attributes which describe the parent div
                # the type attrib has its value in the value attrib
            elif tag_name == "index" and self.context_div_level != 0:
                attrib = dict(self.get_attributes(tag))
                div = f"div{self.context_div_level}"
                if "type" in attrib:
                    if attrib["type"] in self.metadata_to_parse["div"]:
                        try:
                            self.set_metadata_value(div, attrib["type"], attrib["value"])
                        except KeyError:
                            pass
                else:
                    for metadata_name, metadata_value in attrib.items():
                        self.set_metadata_value(div, metadata_name, metadata_value)

            elif tag_name == "date" and self.context_div_level > 0:
                div = f"div{self.context_div_level}"
                for attrib_name, attrib_value in self.get_attributes(tag):
                    if attrib_name == "value" or attrib_name == "when":
                        if "div_date" not in self.v[div].attrib:
                            self.set_metadata_value(div, "div_date", attrib_value)
                    else:
                        attrib_name = f"div_{attrib_name}"
                        if attrib_name not in self.v[div].attrib:
                            self.v[div].attrib[attrib_name] = attrib_value

            elif tag_name == "ref":
                self.v.push("ref", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "ref")
                self.v["ref"].attrib["parent"] = " ".join([str(i) for i in self.current_div_id])
                self.v.pull("ref", self.bytes_read_in)

            elif tag_name == "graphic":
                self.v.push("graphic", tag_name, start_byte)
                self.get_object_attributes(tag, tag_name, "graphic")
                self.v["graphic"].attrib["parent"] = " ".join([str(i) for i in self.current_div_id])
                self.v.pull("graphic", self.bytes_read_in)

    def set_metadata_value(self, object_level, metadata, value):
        try:
            if self.metadata_sql_types[metadata] == "date":
                self.v[object_level].attrib[metadata] = extract_full_date(value)
            elif self.metadata_sql_types[metadata] == "int":
                self.v[object_level].attrib[metadata] = extract_integer(value)
            else:
                self.v[object_level].attrib[metadata] = value
        except KeyError as e:
            try:
                self.v[object_level].attrib[metadata] = value
            except Exception:
                pass

    def word_handler(self, words):
        """
        Word handler. It takes an artbitrary string or words between two tags and
        splits them into words. It also identifies sentence breaks.  I am not checking for existing sentence
        tags, but could and conditionalize it. Also note that it does not check for
        sentences inside of linegroups ... which are typically broken on lines.
        I am not currently handling ";" at the end of words because of confusion with
        character ents. Easily fixed.
        """

        if self.in_suppressed_tag is False:
            # The words of a reading of a <choice> are indexed only if it is the one indexed, and if it isn't shown, at
            # the span of the one shown: all at the same bytes
            span = None
            if self.choice_bounds:
                _, indexed, span = self.choice_status(self.bytes_read_in)
                if not indexed:
                    return

            # We don't like many character entities, so let's change them
            # into spaces to get a clean break.
            if char_ents.search(words):
                words = self.clear_char_ents(words)

            # we're splitting the line of words into distinct words
            # separated by "\n"
            words = self.token_regex.sub(r"\n\1\n", words)

            if self.break_apost:
                words = words.replace("'", "\n'\n")
                words = words.replace("’", "\n’\n")

            words = newline_shortener.sub(r"\n", words)

            current_pos = self.bytes_read_in
            count = 0
            word_list = words.split("\n")
            last_word = ""
            next_word = ""
            if self.in_the_text:
                for word in word_list:
                    word_in_utf8 = word.encode("utf8")
                    word_length = len(word_in_utf8)
                    try:
                        next_word = word_list[count + 1]
                    except IndexError:
                        pass
                    count += 1

                    # Keep track of your bytes since this is where you are getting
                    # the byte offsets for words.
                    current_pos += word_length

                    # Do we have a word? At least one of these characters.
                    converted_word = word
                    if "&" in word:  # convert entities before checking if there are word chars
                        word = self.latin1_ents_to_utf8(word)
                        word = self.convert_other_ents(word)
                        word_match = check_if_char_word.search(word)
                        converted_word = word
                    else:
                        word_match = check_if_char_word.search(word)
                    if word_match:
                        last_word = word
                        word_end = self.word_ends.get(current_pos, current_pos)  # (joined across an abbreviation)
                        word_pos, word_end = self.file_bytes(current_pos - len(word_in_utf8), word_end)
                        if span is not None:
                            word_pos, word_end = span
                        if "&" in word:
                            word = converted_word  # use the converted word from above

                        # You may have some semi-colons...
                        if ";" in word:
                            if "&" in word:
                                pass  # TODO
                            else:
                                word = semi_colon_strip.sub(r"\1", word)  # strip on both ends

                        # Get rid of certain characters that don't break words, but don't index.
                        # These are defined in a compiled regex below: chars_not_to_index
                        word = self.chars_not_to_index.sub("", word)

                        # TODO: Call a function to distinguish between words beginning with an
                        # upper case and lower case character.  This USED to be a proper
                        # name split in ARTFL, but we don't see many databases with proper
                        # names tagged.

                        # Switch everything to lower case
                        if self.lowercase_index is True:
                            word = word.lower()

                        # The long s is an s, as its entity &s; already is
                        word = word.replace("ſ", "s")
                        if self.flatten_ligatures:
                            word = ligatures_as_letters(word)  # œ as oe, as its entity &oelig; already is

                        # Check to see if the word is longer than we want.  More than 235
                        # characters appear to cause problems in the indexer.
                        if len(word_in_utf8) > self.long_word_limit:
                            print("Long word in {}: {}".format(self.input.name, word), file=sys.stderr)
                            print(
                                f"Removing word from for index since over {self.long_word_limit} bytes long...",
                                file=sys.stderr,
                            )
                            continue

                        word = self.remove_control_chars(word)
                        word = word.replace("_", "").strip()
                        word = word.replace(" ", "")
                        if word:

                            if self.defined_words_to_index:
                                if word not in self.words_to_index:
                                    continue
                            self.v.push("word", word, word_pos)
                            if self.current_tag == "w":
                                for attrib, value in self.word_tag_attributes:
                                    self.v["word"][attrib] = value
                            elif self.lemmas is not None:
                                if word not in self.lemmas:
                                    lower_word = word.lower()
                                    try:
                                        self.v["word"]["lemma"] = self.lemmas[lower_word]
                                    except KeyError:
                                        self.v["word"]["lemma"] = word.lower()
                                else:
                                    self.v["word"]["lemma"] = self.lemmas[word]
                            self.v.pull("word", word_end)
                    # Sentence break handler
                    elif not self.in_line_group and not self.in_tagged_sentence:
                        if self.is_word_sentence_breaker(word, last_word, next_word):
                            # a little hack--we don't know the punctuation mark that will end a sentence
                            # until we encounter it--so instead, we let the push on "word" create a
                            # implicit philo_virtual sentence, then change its name once we actually encounter
                            # the punctuation token.
                            sent_start, sent_end = self.file_bytes(current_pos, current_pos + len(word.encode("utf8")))
                            if span is not None:
                                sent_start = sent_end = span[1]
                            if "sent" not in self.v:
                                self.v.push("sent", word.replace("\t", " ").strip(), sent_start)
                            self.v["sent"].name = word.replace("\t", " ").strip()
                            self.v.pull("sent", sent_end)
                    if self.is_word_sentence_breaker(word, last_word, next_word):
                        self.last_sentence_marker = word.replace("\t", " ").strip()
                    if self.punct_regex.search(word):
                        punc_pos = current_pos - len(word.encode("utf8"))
                        punct = word.strip()
                        punct = punct.replace("\t", " ")
                        punct = self.remove_control_chars(punct)
                        if punct and not punct.isspace():
                            punc_pos, punc_end = self.file_bytes(punc_pos, punc_pos + len(punct.encode("utf8")))
                            if span is not None:
                                punc_pos, punc_end = span
                            self.v.push("punct", punct, punc_pos)
                            self.v.pull("punct", punc_end)

    def is_word_sentence_breaker(self, word, last_word, next_word):
        is_sent = False
        # Always break on ! and ?
        # TODO: why test if word > 2 in p3?
        if "!" in word or "?" in word:
            is_sent = True

        # Periods are messy. Let's try by length of previous word and
        # capital letters to avoid hitting abbreviations.
        elif "." in word:
            is_sent = True
            if len(last_word) < 3:
                if cap_char_or_num.search(last_word):
                    is_sent = False

            # Periods in numbers don't break sentences.
            if next_word.islower() or next_word.isdigit():
                is_sent = False

        elif word in self.sentence_breakers:
            is_sent = True
        return is_sent

    def close_sent(self, end_byte):
        """Close sentence objects."""
        try:
            self.v["sent"].name = self.last_sentence_marker
        except IndexError:
            pass
        self.v.pull("sent", end_byte)
        self.open_sent = False

    def close_para(self, end_byte):
        """Close paragraph objects."""
        if self.open_sent:
            self.close_sent(end_byte)
        self.v.pull("para", end_byte)
        self.open_para = False

    def end_div_tags(self, position):
        """End the open div tags from this position on, before their end tag"""
        self.div_tags_ended.update(name for name, _, _ in self.open_div_tags[position:])
        del self.open_div_tags[position:]

    def close_div3(self, end_byte):
        """Close div3 objects."""
        if self.open_para:
            self.close_para(end_byte)
        if self.open_div3 is True:
            if "div3" in self.v:
                self.v["div3"].attrib["philo_div3_id"] = " ".join(str(i) for i in self.v["div3"].id[:4])
                self.v.pull("div3", end_byte)
            self.open_div3 = False

    def close_div2(self, end_byte):
        """Close div2 objects."""
        if self.open_div3:
            self.close_div3(end_byte)
        if self.open_div2 is True:
            if "div2" in self.v:
                self.v["div2"].attrib["philo_div2_id"] = " ".join(str(i) for i in self.v["div2"].id[:3])
                self.v.pull("div2", end_byte)
            self.open_div2 = False

    def close_div1(self, end_byte):
        """Close div1 objects."""
        if self.open_div2:
            self.close_div2(end_byte)
        if self.open_div1 is True:
            if "div1" in self.v:
                self.v["div1"].attrib["philo_div1_id"] = " ".join(str(i) for i in self.v["div1"].id[:2])
                self.v.pull("div1", end_byte)
            self.open_div1 = False

    def camel_case_to_snake_case(self, word):
        word = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", word)
        word = re.sub("([a-z0-9])([A-Z])", r"\1_\2", word).lower()
        return word

    def get_attributes(self, tag):
        """Find all attributes for any given tag."""
        attribs = []
        for attrib, value in attrib_matcher.findall(tag):
            # Replace ":" with "_" for attribute names since they are illegal in SQLite
            attrib = attrib.replace(":", "_")
            value = self.remove_control_chars(value)
            value = ending_punctuation.sub("", value.strip())
            value = convert_entities(value)
            value = value.replace('"', "")
            attribs.append((attrib, value))
        return attribs

    def get_object_attributes(self, tag, tag_name, object_type):
        """Get all attributes for any given tag and attach metadata to element."""
        try:
            text_object = self.tag_to_obj_map[tag_name.lower()]
            for attrib, value in self.get_attributes(tag):
                attrib = self.camel_case_to_snake_case(attrib)
                if attrib in self.metadata_to_parse[text_object]:
                    self.set_metadata_value(object_type, attrib, value)
        except KeyError:
            pass

    def get_div_head(self, tag):
        """The head of a div: the text of the <head> tags after it (all of them, 50 lines at most), up to the next div
        tag, else its n attribute if that is a label ("Préface"), else its type attribute with its n after it if it has
        one ("tome 2"), else [NA]"""
        read_more = False
        look_ahead = self.line_count
        overflow_trap = 0
        div_head = ""
        while not read_more:
            look_ahead += 1
            try:
                next_line = self.content[look_ahead]
            except IndexError:
                break
            next_line = head_self_close_tag.sub("", next_line)
            if div_tag.search(next_line) or closed_div_tag.search(next_line):
                break  # don't go past an open or close <div.
            if head_tag.search(next_line):
                read_more = True
                if div_head:
                    div_head += " "  # between heads, such as "Chapitre I" and its title
            if read_more:
                while read_more:
                    look_ahead += 1
                    overflow_trap += 1
                    try:
                        next_line = self.content[look_ahead]
                    except IndexError:
                        break
                    if closed_head_tag.search(next_line):
                        read_more = False
                    elif overflow_trap > 50:  # Overflow trap in case you miss </head
                        read_more = False
                    elif self.is_shown(look_ahead):  # not the readings of a <choice> the text doesn't show
                        div_head += next_line
        if div_head:
            div_head = self.clear_char_ents(div_head)
            div_head = self.latin1_ents_to_utf8(div_head)
            div_head = self.convert_other_ents(div_head)
            div_head = self.remove_head_tags(div_head)
            div_head = div_head.replace("_", "")
            div_head = div_head.replace("\t", "")
            div_head = " ".join(div_head.split())  # remove double or more spaces
            div_head = div_head.replace("[", "").replace("]", "")
            div_head = div_head.replace('"', "")
            div_head = div_head.strip()
        elif "type=" in tag or n_attrib.search(tag):
            div_type = type_attrib.findall(tag)
            div_n = n_attrib.search(tag)
            div_n = div_n.group(1).strip() if div_n else ""
            if div_n and not bare_number.fullmatch(div_n):
                div_head = div_n  # a label of its own, as TEI's n may be: shown as it is
            elif div_type:
                div_head = f"{div_type[0]} {div_n}".strip()  # a number after the type, as the table of contents names a div with no head

        if not div_head:
            div_head = "[NA]"

        # TODO: evaluate need for below...
        if div_head == "[>]" or div_head == "[<]":
            div_head = "[NA]"

        div_head = self.remove_control_chars(div_head)
        div_head = convert_entities(div_head)
        div_head = div_head.replace('"', "")
        return div_head

    def remove_head_tags(self, div_head):
        """Remove the tags of a div head, putting a space for those which break words, as in the word index:
        "HISTOIRE<lb/>DES" was "HISTOIREDES"."""
        return any_tag.sub(" ", self.in_word_tags.sub("", div_head))

    def clear_char_ents(self, text):
        """Replaces a selected set of SGML character ents with spaces in order to keep the byte count right."""
        # We would want to read a list of character ents that should NOT be considered
        # valid for including in words or, more likely, a list of VALID characters from a general table.
        if self.break_apost:
            try:
                text = apost_ent.sub(lambda match: "," + " " * len(match.group(1) - 1), text)
            except IndexError:
                pass
        for regex in entity_regex:
            try:
                text = regex.sub(lambda match: " " * len(match.group(1)), text)
            except IndexError:
                pass
        return text

    def latin1_ents_to_utf8(self, text):
        """Converts ISO-LATIN-1 character entities in index words to UTF-8
        for standard word index search consistency. This is for SGML data sets
        and XML that have character ents rather than UTF-8 characters."""
        text_in_bytes = text.encode("utf8")
        if self.flatten_ligatures:
            text_in_bytes = text_in_bytes.replace(b"&AElig;", b"\xc3\x86")
            text_in_bytes = text_in_bytes.replace(b"&szlig;", b"\xc3\x9F")
            text_in_bytes = text_in_bytes.replace(b"&aelig;", b"\xc3\xA6")
        text_in_bytes = text_in_bytes.replace(b"&Agrave;", b"\xc3\x80")
        text_in_bytes = text_in_bytes.replace(b"&Aacute;", b"\xc3\x81")
        text_in_bytes = text_in_bytes.replace(b"&Acirc;", b"\xc3\x82")
        text_in_bytes = text_in_bytes.replace(b"&Atilde;", b"\xc3\x83")
        text_in_bytes = text_in_bytes.replace(b"&Auml;", b"\xc3\x84")
        text_in_bytes = text_in_bytes.replace(b"&Aring;", b"\xc3\x85")
        text_in_bytes = text_in_bytes.replace(b"&Ccedil;", b"\xc3\x87")
        text_in_bytes = text_in_bytes.replace(b"&Egrave;", b"\xc3\x88")
        text_in_bytes = text_in_bytes.replace(b"&Eacute;", b"\xc3\x89")
        text_in_bytes = text_in_bytes.replace(b"&Ecirc;", b"\xc3\x8A")
        text_in_bytes = text_in_bytes.replace(b"&Euml;", b"\xc3\x8B")
        text_in_bytes = text_in_bytes.replace(b"&Igrave;", b"\xc3\x8C")
        text_in_bytes = text_in_bytes.replace(b"&Iacute;", b"\xc3\x8D")
        text_in_bytes = text_in_bytes.replace(b"&Icirc;", b"\xc3\x8E")
        text_in_bytes = text_in_bytes.replace(b"&Iuml;", b"\xc3\x8F")
        text_in_bytes = text_in_bytes.replace(b"&ETH;", b"\xc3\x90")
        text_in_bytes = text_in_bytes.replace(b"&Ntilde;", b"\xc3\x91")
        text_in_bytes = text_in_bytes.replace(b"&Ograve;", b"\xc3\x92")
        text_in_bytes = text_in_bytes.replace(b"&Oacute;", b"\xc3\x93")
        text_in_bytes = text_in_bytes.replace(b"&Ocirc;", b"\xc3\x94")
        text_in_bytes = text_in_bytes.replace(b"&Otilde;", b"\xc3\x95")
        text_in_bytes = text_in_bytes.replace(b"&Ouml;", b"\xc3\x96")
        text_in_bytes = text_in_bytes.replace(b"&#215;", b"\xc3\x97")  # MULTIPLICATION SIGN
        text_in_bytes = text_in_bytes.replace(b"&Oslash;", b"\xc3\x98")
        text_in_bytes = text_in_bytes.replace(b"&Ugrave;", b"\xc3\x99")
        text_in_bytes = text_in_bytes.replace(b"&Uacute;", b"\xc3\x9A")
        text_in_bytes = text_in_bytes.replace(b"&Ucirc;", b"\xc3\x9B")
        text_in_bytes = text_in_bytes.replace(b"&Uuml;", b"\xc3\x9C")
        text_in_bytes = text_in_bytes.replace(b"&Yacute;", b"\xc3\x9D")
        text_in_bytes = text_in_bytes.replace(b"&THORN;", b"\xc3\x9E")
        text_in_bytes = text_in_bytes.replace(b"&agrave;", b"\xc3\xA0")
        text_in_bytes = text_in_bytes.replace(b"&aacute;", b"\xc3\xA1")
        text_in_bytes = text_in_bytes.replace(b"&acirc;", b"\xc3\xA2")
        text_in_bytes = text_in_bytes.replace(b"&atilde;", b"\xc3\xA3")
        text_in_bytes = text_in_bytes.replace(b"&auml;", b"\xc3\xA4")
        text_in_bytes = text_in_bytes.replace(b"&aring;", b"\xc3\xA5")
        text_in_bytes = text_in_bytes.replace(b"&ccedil;", b"\xc3\xA7")
        text_in_bytes = text_in_bytes.replace(b"&egrave;", b"\xc3\xA8")
        text_in_bytes = text_in_bytes.replace(b"&eacute;", b"\xc3\xA9")
        text_in_bytes = text_in_bytes.replace(b"&ecirc;", b"\xc3\xAA")
        text_in_bytes = text_in_bytes.replace(b"&euml;", b"\xc3\xAB")
        text_in_bytes = text_in_bytes.replace(b"&igrave;", b"\xc3\xAC")
        text_in_bytes = text_in_bytes.replace(b"&iacute;", b"\xc3\xAD")
        text_in_bytes = text_in_bytes.replace(b"&icirc;", b"\xc3\xAE")
        text_in_bytes = text_in_bytes.replace(b"&iuml;", b"\xc3\xAF")
        text_in_bytes = text_in_bytes.replace(b"&eth;", b"\xc3\xB0")
        text_in_bytes = text_in_bytes.replace(b"&ntilde;", b"\xc3\xB1")
        text_in_bytes = text_in_bytes.replace(b"&ograve;", b"\xc3\xB2")
        text_in_bytes = text_in_bytes.replace(b"&oacute;", b"\xc3\xB3")
        text_in_bytes = text_in_bytes.replace(b"&ocirc;", b"\xc3\xB4")
        text_in_bytes = text_in_bytes.replace(b"&otilde;", b"\xc3\xB5")
        text_in_bytes = text_in_bytes.replace(b"&ouml;", b"\xc3\xB6")
        text_in_bytes = text_in_bytes.replace(b"&#247;", b"\xc3\xB7")  # DIVISION SIGN
        text_in_bytes = text_in_bytes.replace(b"&oslash;", b"\xc3\xB8")
        text_in_bytes = text_in_bytes.replace(b"&ugrave;", b"\xc3\xB9")
        text_in_bytes = text_in_bytes.replace(b"&uacute;", b"\xc3\xBA")
        text_in_bytes = text_in_bytes.replace(b"&ucirc;", b"\xc3\xBB")
        text_in_bytes = text_in_bytes.replace(b"&uuml;", b"\xc3\xBC")
        text_in_bytes = text_in_bytes.replace(b"&yacute;", b"\xc3\xBD")
        text_in_bytes = text_in_bytes.replace(b"&thorn;", b"\xc3\xBE")
        text_in_bytes = text_in_bytes.replace(b"&yuml;", b"\xc3\xBF")

        # Greek Entities for HTML4 and Chadwock Healey -- Charles Cooney
        text_in_bytes = text_in_bytes.replace(b"&agr;", b"\xce\xb1")
        text_in_bytes = text_in_bytes.replace(b"&alpha;", b"\xce\xb1")
        text_in_bytes = text_in_bytes.replace(b"&bgr;", b"\xce\xb2")
        text_in_bytes = text_in_bytes.replace(b"&beta;", b"\xce\xb2")
        text_in_bytes = text_in_bytes.replace(b"&ggr;", b"\xce\xb3")
        text_in_bytes = text_in_bytes.replace(b"&gamma;", b"\xce\xb3")
        text_in_bytes = text_in_bytes.replace(b"&dgr;", b"\xce\xb4")
        text_in_bytes = text_in_bytes.replace(b"&delta;", b"\xce\xb4")
        text_in_bytes = text_in_bytes.replace(b"&egr;", b"\xce\xb5")
        text_in_bytes = text_in_bytes.replace(b"&epsilon;", b"\xce\xb5")
        text_in_bytes = text_in_bytes.replace(b"&zgr;", b"\xce\xb6")
        text_in_bytes = text_in_bytes.replace(b"&zeta;", b"\xce\xb6")
        text_in_bytes = text_in_bytes.replace(b"&eegr;", b"\xce\xb7")
        text_in_bytes = text_in_bytes.replace(b"&eta;", b"\xce\xb7")
        text_in_bytes = text_in_bytes.replace(b"&thgr;", b"\xce\xb8")
        text_in_bytes = text_in_bytes.replace(b"&theta;", b"\xce\xb8")
        text_in_bytes = text_in_bytes.replace(b"&igr;", b"\xce\xb9")
        text_in_bytes = text_in_bytes.replace(b"&iota;", b"\xce\xb9")
        text_in_bytes = text_in_bytes.replace(b"&kgr;", b"\xce\xba")
        text_in_bytes = text_in_bytes.replace(b"&kappa;", b"\xce\xba")
        text_in_bytes = text_in_bytes.replace(b"&lgr;", b"\xce\xbb")
        text_in_bytes = text_in_bytes.replace(b"&lambda;", b"\xce\xbb")
        text_in_bytes = text_in_bytes.replace(b"&mgr;", b"\xce\xbc")
        text_in_bytes = text_in_bytes.replace(b"&mu;", b"\xce\xbc")
        text_in_bytes = text_in_bytes.replace(b"&ngr;", b"\xce\xbd")
        text_in_bytes = text_in_bytes.replace(b"&nu;", b"\xce\xbd")
        text_in_bytes = text_in_bytes.replace(b"&xgr;", b"\xce\xbe")
        text_in_bytes = text_in_bytes.replace(b"&xi;", b"\xce\xbe")
        text_in_bytes = text_in_bytes.replace(b"&ogr;", b"\xce\xbf")
        text_in_bytes = text_in_bytes.replace(b"&omicron;", b"\xce\xbf")
        text_in_bytes = text_in_bytes.replace(b"&pgr;", b"\xcf\x80")
        text_in_bytes = text_in_bytes.replace(b"&pi;", b"\xcf\x80")
        text_in_bytes = text_in_bytes.replace(b"&rgr;", b"\xcf\x81")
        text_in_bytes = text_in_bytes.replace(b"&rho;", b"\xcf\x81")
        text_in_bytes = text_in_bytes.replace(b"&sfgr;", b"\xcf\x82")
        text_in_bytes = text_in_bytes.replace(b"&sigmaf;", b"\xcf\x82")
        text_in_bytes = text_in_bytes.replace(b"&sgr;", b"\xcf\x83")
        text_in_bytes = text_in_bytes.replace(b"&sigma;", b"\xcf\x83")
        text_in_bytes = text_in_bytes.replace(b"&tgr;", b"\xcf\x84")
        text_in_bytes = text_in_bytes.replace(b"&tau;", b"\xcf\x84")
        text_in_bytes = text_in_bytes.replace(b"&ugr;", b"\xcf\x85")
        text_in_bytes = text_in_bytes.replace(b"&upsilon;", b"\xcf\x85")
        text_in_bytes = text_in_bytes.replace(b"&phgr;", b"\xcf\x86")
        text_in_bytes = text_in_bytes.replace(b"&phi;", b"\xcf\x86")
        text_in_bytes = text_in_bytes.replace(b"&khgr;", b"\xcf\x87")
        text_in_bytes = text_in_bytes.replace(b"&chi;", b"\xcf\x87")
        text_in_bytes = text_in_bytes.replace(b"&psgr;", b"\xcf\x88")
        text_in_bytes = text_in_bytes.replace(b"&psi;", b"\xcf\x88")
        text_in_bytes = text_in_bytes.replace(b"&ohgr;", b"\xcf\x89")
        text_in_bytes = text_in_bytes.replace(b"&omega;", b"\xcf\x89")
        text_in_bytes = text_in_bytes.replace(b"&Agr;", b"\xce\x91")
        text_in_bytes = text_in_bytes.replace(b"&Alpha;", b"\xce\x91")
        text_in_bytes = text_in_bytes.replace(b"&Bgr;", b"\xce\x92")
        text_in_bytes = text_in_bytes.replace(b"&Beta;", b"\xce\x92")
        text_in_bytes = text_in_bytes.replace(b"&Ggr;", b"\xce\x93")
        text_in_bytes = text_in_bytes.replace(b"&Gamma;", b"\xce\x93")
        text_in_bytes = text_in_bytes.replace(b"&Dgr;", b"\xce\x94")
        text_in_bytes = text_in_bytes.replace(b"&Delta;", b"\xce\x94")
        text_in_bytes = text_in_bytes.replace(b"&Egr;", b"\xce\x95")
        text_in_bytes = text_in_bytes.replace(b"&Epsilon;", b"\xce\x95")
        text_in_bytes = text_in_bytes.replace(b"&Zgr;", b"\xce\x96")
        text_in_bytes = text_in_bytes.replace(b"&Zeta;", b"\xce\x96")
        text_in_bytes = text_in_bytes.replace(b"&EEgr;", b"\xce\x97")
        text_in_bytes = text_in_bytes.replace(b"&Eta;", b"\xce\x97")
        text_in_bytes = text_in_bytes.replace(b"&THgr;", b"\xce\x98")
        text_in_bytes = text_in_bytes.replace(b"&Theta;", b"\xce\x98")
        text_in_bytes = text_in_bytes.replace(b"&Igr;", b"\xce\x99")
        text_in_bytes = text_in_bytes.replace(b"&Iota;", b"\xce\x99")
        text_in_bytes = text_in_bytes.replace(b"&Kgr;", b"\xce\x9a")
        text_in_bytes = text_in_bytes.replace(b"&Kappa;", b"\xce\x9a")
        text_in_bytes = text_in_bytes.replace(b"&Lgr;", b"\xce\x9b")
        text_in_bytes = text_in_bytes.replace(b"&Lambda;", b"\xce\x9b")
        text_in_bytes = text_in_bytes.replace(b"&Mgr;", b"\xce\x9c")
        text_in_bytes = text_in_bytes.replace(b"&Mu;", b"\xce\x9c")
        text_in_bytes = text_in_bytes.replace(b"&Ngr;", b"\xce\x9d")
        text_in_bytes = text_in_bytes.replace(b"&Nu;", b"\xce\x9d")
        text_in_bytes = text_in_bytes.replace(b"&Xgr;", b"\xce\x9e")
        text_in_bytes = text_in_bytes.replace(b"&Xi;", b"\xce\x9e")
        text_in_bytes = text_in_bytes.replace(b"&Ogr;", b"\xce\x9f")
        text_in_bytes = text_in_bytes.replace(b"&Omicron;", b"\xce\x9f")
        text_in_bytes = text_in_bytes.replace(b"&Pgr;", b"\xce\xa0")
        text_in_bytes = text_in_bytes.replace(b"&Pi;", b"\xce\xa0")
        text_in_bytes = text_in_bytes.replace(b"&Rgr;", b"\xce\xa1")
        text_in_bytes = text_in_bytes.replace(b"&Rho;", b"\xce\xa1")
        text_in_bytes = text_in_bytes.replace(b"&Sgr;", b"\xce\xa3")
        text_in_bytes = text_in_bytes.replace(b"&Sigma;", b"\xce\xa3")
        text_in_bytes = text_in_bytes.replace(b"&Tgr;", b"\xce\xa4")
        text_in_bytes = text_in_bytes.replace(b"&Tau;", b"\xce\xa4")
        text_in_bytes = text_in_bytes.replace(b"&Ugr;", b"\xce\xa5")
        text_in_bytes = text_in_bytes.replace(b"&Upsilon;", b"\xce\xa5")
        text_in_bytes = text_in_bytes.replace(b"&PHgr;", b"\xce\xa6")
        text_in_bytes = text_in_bytes.replace(b"&Phi;", b"\xce\xa6")
        text_in_bytes = text_in_bytes.replace(b"&KHgr;", b"\xce\xa7")
        text_in_bytes = text_in_bytes.replace(b"&Chi;", b"\xce\xa7")
        text_in_bytes = text_in_bytes.replace(b"&PSgr;", b"\xce\xa8")
        text_in_bytes = text_in_bytes.replace(b"&Psi;", b"\xce\xa8")
        text_in_bytes = text_in_bytes.replace(b"&OHgr;", b"\xce\xa9")
        text_in_bytes = text_in_bytes.replace(b"&Omega;", b"\xce\xa9")
        return text_in_bytes.decode("utf8")

    def convert_other_ents(self, text):
        """handles character entities in index words.
        There should not be many of these."""
        text = text.replace("&apos;", "'")
        text = text.replace("&s;", "s")
        text = macr_ent.sub(r"\1", text)
        text = inverted_ent.sub(r"\1", text)
        text = supp_ent.sub(r"\1", text)
        if self.flatten_ligatures:
            text = ligatures_ent.sub(r"\1", text)
        return text

    def remove_control_chars(self, text):
        return control_char_re.sub("", text)


if __name__ == "__main__":
    if os.path.isfile(sys.argv[1]):
        files = sys.argv[1:]
    else:
        import glob

        files = glob.glob(sys.argv[1] + "/*")
    for docid, fn in enumerate(files, 1):
        print(docid, fn, file=sys.stderr)
        size = os.path.getsize(fn)
        fh = open(fn, encoding="utf8")
        parser = XMLParser(
            sys.stdout,
            docid,
            size,
            known_metadata={"filename": fn},
            tag_to_obj_map=DEFAULT_TAG_TO_OBJ_MAP,
            metadata_to_parse=DEFAULT_METADATA_TO_PARSE,
            metadata_sql_types={},
            file_type="html",
            token_regex=r"[\p{L}\p{M}\p{N}]+|[&\p{L};]+",
        )
        parser.parse(fh)

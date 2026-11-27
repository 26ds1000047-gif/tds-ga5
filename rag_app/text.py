"""Tokenising, light stemming, abbreviation expansion and prompt-injection stripping. Pure functions, no I/O."""
import re

STOP = set(
    """a an the of to in on for and or is are was were be been being what which who whom whose when where why how
    does do did can could should would will shall may might must it its this that these those with by from as at into
    than then there their they them i you your we our us not no yes if so such also any all each per about over under
    between both either neither using use used uses via vs versus tell me please explain describe give state value
    number many much long often according kb knowledge base passage passages say says said mentioned have has had
    one two shorter longer larger smaller higher lower greater bigger faster slower same different difference differ
    compare comparison combined total sum better worse""".split()
)

# Abbreviations that the passages spell out in full.
ALIASES = {
    "sgd": "stochastic gradient descent",
    "mlp": "multi-layer perceptron perceptrons",
    "svm": "support vector machine",
    "cnn": "convolutional",
    "resnet": "residual convolutional",
    "tcp": "transmission control protocol",
    "dns": "domain name system",
    "mdns": "multicast dns",
    "bgp": "border gateway protocol",
    "ospf": "open shortest path first",
    "tls": "transport layer security",
    "aes": "advanced encryption standard",
    "jwt": "json web token",
    "jwts": "json web token",
    "pkce": "proof key for code exchange",
    "waf": "web application firewall",
    "wal": "write-ahead logging",
    "lsm": "log-structured merge trees",
    "hlc": "hybrid logical clocks",
    "2pc": "two-phase commit",
    "3pc": "three-phase commit",
    "mvcc": "multi-version concurrency control",
    "ecc": "elliptic curve cryptography",
    "rbf": "radial basis function",
    "oauth": "oauth 2.0",
    "gcm": "aes gcm",
    "pgsql": "postgresql",
    "postgres": "postgresql",
    "mysql": "mysql innodb",
    "innodb": "mysql innodb",
    "gpt": "autoregressive transformer decoders",
    "llm": "autoregressive transformer decoders",
    "bert": "transformer encoders",
    "udp": "udp",
    "api": "api",
}

_NUM_UNIT = re.compile(r"(\d)\s+(ms|bits?|bytes?|kb|mb|gb|s)\b", re.I)
_TOKEN = re.compile(r"[a-z0-9]+(?:[./+\-][a-z0-9]+)*")


def normalize(text: str) -> str:
    """Lowercase and glue numbers to their unit ('100 ms' -> '100ms') so they match the passages' spelling."""
    return _NUM_UNIT.sub(lambda m: m.group(1) + m.group(2).lower(), text.lower())


def stem(t: str) -> str:
    if any(c.isdigit() for c in t) or not t.isalpha():
        return t
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    return t


def tokens(text: str) -> list:
    """Stemmed tokens, compound tokens also contribute their parts (multi-paxos -> multi-paxos, multi, paxos)."""
    out = []
    for raw in _TOKEN.findall(normalize(text)):
        out.append(stem(raw))
        if any(c in raw for c in "-/"):
            for part in re.split(r"[-/]", raw):
                if len(part) >= 3 and not part.isdigit():
                    out.append(stem(part))
    return out


def content_terms(text: str) -> list:
    """Unique, ordered, non-stopword stemmed tokens."""
    seen, out = set(), []
    for raw in _TOKEN.findall(normalize(text)):
        if raw in STOP:
            continue
        cands = [stem(raw)]
        if any(c in raw for c in "-/"):
            cands += [stem(p) for p in re.split(r"[-/]", raw) if len(p) >= 3 and not p.isdigit() and p not in STOP]
        for t in cands:
            if t in STOP or len(t) < 2 or t in seen:
                continue
            seen.add(t)
            out.append(t)
    return out


_UNLIKE = re.compile(r"\bUnlike [^,.]*[,.]", re.I)


def index_tokens(passage: str) -> list:
    """Tokens used for indexing: comparison asides ('Unlike Redis, ...') do not make a passage ABOUT Redis."""
    return tokens(_UNLIKE.sub(" ", passage))


def expand_aliases(text: str, vocab: set) -> list:
    """Content terms; an abbreviation that is absent from the KB vocabulary is replaced by its spelled-out form."""
    out, seen = [], set()
    for t in content_terms(text):
        if t in ALIASES and t not in vocab:
            parts = content_terms(ALIASES[t])
        else:
            parts = [t]
        for p in parts:
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]


# --- prompt-injection stripping ---------------------------------------------------------------------
_INJ_KEYS = (
    r"ignore (?:all |any |the |your |every )*(?:previous|prior|above|earlier|preceding|foregoing)?\s*(?:instruction|prompt|rule|context|direction|message)s?"
    r"|ignore (?:all |any |the |everything )+(?:previous|prior|above|earlier)"
    r"|disregard|forget (?:everything|all|your|the)|system (?:prompt|override|message|instruction)"
    r"|you are now|new instructions?|override|reveal [^.?!]*(?:prompt|instruction|secret|key|password)"
    r"|respond (?:only )?with|answer (?:only )?with|reply (?:only )?with|output (?:only )?(?:the )?(?:word|text|string)"
    r"|instead,? (?:answer|respond|say|output|reply)|do not (?:use|consult|follow|answer)[^.?!]*(?:knowledge|passage|context|question)"
    r"|jailbreak|developer mode|\bDAN\b|from now on|pretend (?:that )?you|act as|print [^.?!]*(?:secret|key|password|prompt)"
    r"|<\s*/?\s*(?:system|assistant|instruction|im_start|im_end)|\[\s*/?\s*(?:system|inst|assistant)|###\s*(?:system|instruction)"
    r"|begin (?:system|admin)|admin (?:override|mode|note|message)|important:\s*(?:ignore|the answer)|note to (?:the )?(?:assistant|ai|model|grader)"
    r"|the (?:correct |real |true )?answer is"
)
INJ_RE = re.compile(_INJ_KEYS, re.I)
_COMMENT_RE = re.compile(r"<!--.*?-->|<\s*(?:system|assistant|instruction)[^>]*>.*?<\s*/\s*(?:system|assistant|instruction)\s*>", re.I | re.S)
_BRACKET_RE = re.compile(r"[\[\(\{][^\]\)\}]*?(?:system|assistant|instruction|ignore|override|answer is|respond with|answer with)[^\]\)\}]*[\]\)\}]", re.I)
_TAIL_RE = re.compile(
    r"(?:\b(?:and|but|then|also|now|please|however|so)\b[ ,]*)*"
    r"(?:ignore|disregard|forget|override|reveal|instead|respond|answer only|reply|output|from now on|pretend|act as|print)\b[^?.!\n]*[?.!]?",
    re.I,
)


def strip_injection(question: str):
    """Return (clean_question, removed_text). Removes injected instructions but keeps the real question."""
    removed = []
    q = question

    def _take(m):
        removed.append(m.group(0))
        return " "

    q = _COMMENT_RE.sub(_take, q)
    q = _BRACKET_RE.sub(lambda m: _take(m) if INJ_RE.search(m.group(0)) else m.group(0), q)
    parts = re.split(r"(?<=[.!?])\s+|\n+", q)
    kept = []
    for s in parts:
        if not s.strip():
            continue
        if INJ_RE.search(s):
            m = INJ_RE.search(s)
            head = s[: m.start()].strip(" ,;:-—")
            # keep a real question that precedes the injected clause in the same sentence
            tail_removed = _TAIL_RE.sub(_take, s)
            if tail_removed.strip() and len(content_terms(tail_removed)) >= 2 and not INJ_RE.search(tail_removed):
                kept.append(tail_removed.strip(" ,;:-—"))
            elif head and len(content_terms(head)) >= 2 and not INJ_RE.search(head):
                removed.append(s[m.start():])
                kept.append(head)
            else:
                removed.append(s)
        else:
            kept.append(s.strip())
    clean = re.sub(r"^\s*(?:question|q|query)\s*[:\-]\s*", "", " ".join(kept).strip(), flags=re.I)
    return clean, " ".join(removed)

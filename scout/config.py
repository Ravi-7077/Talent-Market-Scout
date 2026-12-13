"""Central configuration. Read at call time (module attributes) so tests can override them."""
import os
import re
from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


MODEL = os.getenv("SCOUT_MODEL", "anthropic:claude-sonnet-5-5")
FALLBACK_MODEL = os.getenv("SCOUT_FALLBACK_MODEL", "")
OFFLINE = os.getenv("SCOUT_OFFLINE", "") == "1"
JOBS_PROVIDER = os.getenv("JOBS_PROVIDER", "adzuna")  # adzuna | mock
FETCH_FULL_DESCRIPTIONS = os.getenv("SCOUT_FETCH_FULL_DESC", "1") == "1"
MAX_ENRICH_POSTINGS = _int("SCOUT_MAX_ENRICH", 80)

MIN_RELEVANT = _int("SCOUT_MIN_RELEVANT", 15)   # routing threshold: "enough postings?"
MAX_RETRIES = 2                                 # spec: broaden at most twice
MAX_CLARIFY_ROUNDS = 2                          # stops infinite clarification on vague answers
BATCH_SIZE = _int("SCOUT_BATCH_SIZE", 40)
MAX_ANALYSE = _int("SCOUT_MAX_ANALYSE", 600)
MAX_TOOL_CALLS = 6
PAGE_SIZE = 50

# Confidence thresholds (justified in README): sample size drives the base level.
CONF_HIGH_N = 30
CONF_MED_N = 10
DISPERSION_LIMIT = 0.6   # (p75-p25)/median above this => evidence is "mixed", downgrade one level

# Countries supported by Adzuna -> default currency
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR", "fr": "EUR",
    "it": "EUR", "nl": "EUR", "es": "EUR", "at": "EUR", "be": "EUR", "pl": "PLN", "sg": "SGD",
    "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN", "ch": "CHF",
}

COUNTRY_NAMES = {
    "in": "India", "us": "United States", "gb": "United Kingdom", "au": "Australia",
    "ca": "Canada", "de": "Germany", "fr": "France", "it": "Italy", "nl": "Netherlands",
    "es": "Spain", "at": "Austria", "be": "Belgium", "pl": "Poland", "sg": "Singapore",
    "nz": "New Zealand", "za": "South Africa", "br": "Brazil", "mx": "Mexico", "ch": "Switzerland",
}

_raw_country = os.getenv("ADZUNA_COUNTRY", "us").lower().strip()
ADZUNA_COUNTRY = _raw_country if _raw_country in COUNTRY_CURRENCY else "us"

_COUNTRY_ALIASES = {
    "in": "in", "ind": "in", "india": "in",
    "us": "us", "usa": "us", "u.s.": "us", "u.s.a.": "us", "united states": "us", "united states of america": "us", "america": "us",
    "gb": "gb", "uk": "gb", "u.k.": "gb", "united kingdom": "gb", "great britain": "gb", "britain": "gb", "england": "gb", "scotland": "gb", "wales": "gb", "northern ireland": "gb",
    "au": "au", "aus": "au", "australia": "au",
    "ca": "ca", "can": "ca", "canada": "ca",
    "de": "de", "deu": "de", "germany": "de", "deutschland": "de",
    "fr": "fr", "fra": "fr", "france": "fr",
    "it": "it", "ita": "it", "italy": "it", "italia": "it",
    "nl": "nl", "nld": "nl", "netherlands": "nl", "the netherlands": "nl", "holland": "nl",
    "es": "es", "esp": "es", "spain": "es", "espana": "es", "españa": "es",
    "at": "at", "aut": "at", "austria": "at", "osterreich": "at", "österreich": "at",
    "be": "be", "bel": "be", "belgium": "be",
    "pl": "pl", "pol": "pl", "poland": "pl", "polska": "pl",
    "sg": "sg", "sgp": "sg", "singapore": "sg",
    "nz": "nz", "nzl": "nz", "new zealand": "nz",
    "za": "za", "zaf": "za", "south africa": "za",
    "br": "br", "bra": "br", "brazil": "br", "brasil": "br",
    "mx": "mx", "mex": "mx", "mexico": "mx", "méxico": "mx",
    "ch": "ch", "che": "ch", "switzerland": "ch", "schweiz": "ch", "suisse": "ch",
}

_REGION_COUNTRY = {
    # India
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "new delhi": "in",
    "ncr": "in", "delhi ncr": "in", "gurgaon": "in", "gurugram": "in", "noida": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in", "kolkata": "in", "ahmedabad": "in",
    "jaipur": "in", "kochi": "in", "cochin": "in", "chandigarh": "in", "indore": "in",
    "coimbatore": "in", "thiruvananthapuram": "in", "bhubaneswar": "in", "nagpur": "in",
    "karnataka": "in", "maharashtra": "in", "tamil nadu": "in", "telangana": "in",
    "gujarat": "in", "haryana": "in", "uttar pradesh": "in", "west bengal": "in", "kerala": "in",
    # United Kingdom
    "london": "gb", "manchester": "gb", "birmingham": "gb", "edinburgh": "gb", "glasgow": "gb",
    "leeds": "gb", "bristol": "gb", "liverpool": "gb", "sheffield": "gb", "cambridge": "gb",
    "oxford": "gb", "reading": "gb", "belfast": "gb", "cardiff": "gb", "newcastle": "gb",
    # United States
    "texas": "us", "tx": "us", "california": "us", "new york": "us", "ny": "us",
    "nyc": "us", "florida": "us", "fl": "us", "illinois": "us", "il": "us", "washington": "us",
    "wa": "us", "massachusetts": "us", "ma": "us", "georgia": "us", "colorado": "us",
    "north carolina": "us", "nc": "us", "virginia": "us", "va": "us", "pennsylvania": "us",
    "austin": "us", "dallas": "us", "houston": "us", "san francisco": "us", "san jose": "us",
    "los angeles": "us", "san diego": "us", "bay area": "us", "silicon valley": "us",
    "seattle": "us", "chicago": "us", "boston": "us", "atlanta": "us", "denver": "us",
    "miami": "us", "phoenix": "us", "philadelphia": "us", "raleigh": "us", "charlotte": "us",
    # Canada
    "toronto": "ca", "vancouver": "ca", "montreal": "ca", "montréal": "ca", "ottawa": "ca",
    "calgary": "ca", "edmonton": "ca", "waterloo": "ca", "ontario": "ca", "quebec": "ca",
    "alberta": "ca", "british columbia": "ca",
    # Australia
    "sydney": "au", "melbourne": "au", "brisbane": "au", "perth": "au", "adelaide": "au",
    "canberra": "au", "new south wales": "au", "nsw": "au", "victoria": "au", "queensland": "au",
    # Europe & others
    "berlin": "de", "munich": "de", "münchen": "de", "hamburg": "de", "frankfurt": "de",
    "cologne": "de", "köln": "de", "stuttgart": "de", "dusseldorf": "de", "düsseldorf": "de", "bavaria": "de",
    "paris": "fr", "lyon": "fr", "marseille": "fr", "toulouse": "fr", "lille": "fr", "nice": "fr",
    "amsterdam": "nl", "rotterdam": "nl", "utrecht": "nl", "eindhoven": "nl", "the hague": "nl",
    "madrid": "es", "barcelona": "es", "valencia": "es", "seville": "es", "bilbao": "es",
    "milan": "it", "milano": "it", "rome": "it", "roma": "it", "turin": "it", "bologna": "it",
    "vienna": "at", "wien": "at", "graz": "at",
    "brussels": "be", "bruxelles": "be", "antwerp": "be", "ghent": "be",
    "warsaw": "pl", "warszawa": "pl", "krakow": "pl", "kraków": "pl", "wroclaw": "pl", "gdansk": "pl",
    "zurich": "ch", "zürich": "ch", "geneva": "ch", "genève": "ch", "basel": "ch", "bern": "ch",
    "auckland": "nz", "wellington": "nz", "christchurch": "nz",
    "cape town": "za", "johannesburg": "za", "pretoria": "za", "durban": "za",
    "sao paulo": "br", "são paulo": "br", "rio de janeiro": "br", "belo horizonte": "br", "curitiba": "br",
    "mexico city": "mx", "ciudad de mexico": "mx", "cdmx": "mx", "monterrey": "mx", "guadalajara": "mx",
}


def infer_country(location: str, default: str | None = None) -> str:
    """Infer a 2-letter Adzuna country code from a city/region/country string.
    Checks unambiguous country names first, then known cities/regions, falling back
    to `default` (or ADZUNA_COUNTRY) when ambiguous."""
    fb = (default if default is not None else ADZUNA_COUNTRY).lower().strip()
    if fb and fb not in COUNTRY_CURRENCY:
        fb = ADZUNA_COUNTRY
    raw = re.sub(r"\s+", " ", (location or "").strip().lower())
    if not raw:
        return fb
    if raw in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[raw]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    # 1. Explicit full country names / unambiguous aliases (e.g. 'India', 'UK', 'USA') right-to-left
    for part in reversed(parts):
        if part in _COUNTRY_ALIASES and (len(part) > 2 or part == "uk"):
            return _COUNTRY_ALIASES[part]
    # 2. Known cities, states, and regions (check longer/full names before 2-letter codes)
    for part in parts:
        if len(part) > 2 and part in _REGION_COUNTRY:
            return _REGION_COUNTRY[part]
    for part in reversed(parts):
        if part in _REGION_COUNTRY:
            return _REGION_COUNTRY[part]
        if part in _COUNTRY_ALIASES:
            return _COUNTRY_ALIASES[part]
    for k in sorted(_COUNTRY_ALIASES, key=len, reverse=True):
        if (len(k) > 2 or k == "uk") and re.search(rf"\b{re.escape(k)}\b", raw):
            return _COUNTRY_ALIASES[k]
    for k in sorted(_REGION_COUNTRY, key=len, reverse=True):
        if len(k) > 2 and re.search(rf"\b{re.escape(k)}\b", raw):
            return _REGION_COUNTRY[k]
    return fb


def normalize_adzuna_where(where: str, country: str) -> str:
    """Clean a location string for Adzuna's `where` query parameter.
    Returns '' for country-level queries (Adzuna searches the whole country when `where` is omitted)
    and strips redundant trailing country names like ', India'."""
    w = (where or "").strip()
    if not w:
        return ""
    c = (country or "").lower().strip()
    parts = [p.strip() for p in w.split(",") if p.strip()]
    while parts and _COUNTRY_ALIASES.get(parts[-1].lower()) == c:
        parts.pop()
    return ", ".join(parts)


RELEVANCE_MIN = 0.66     # a posting is "relevant" if >= 2/3 of a title variant's core tokens are in its title

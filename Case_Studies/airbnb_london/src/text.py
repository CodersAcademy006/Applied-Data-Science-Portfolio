"""Word lists used to read review text. Shared by get_data.py (which counts them over every review) and the notebooks.
Everything here is plain English matching, so reviews written in other languages are counted separately (see ENGLISH_RE)."""

TOPICS = {
    "noise": r"\b(?:noisy|noise|loud|thin walls?|street noise|traffic noise|sirens?|couldn'?t sleep|could not sleep)\b",
    "clean_praise": r"\b(?:spotless|very clean|immaculate|so clean|super clean|really clean|extremely clean)\b",
    "dirty": r"\b(?:dirty|filthy|stained|stains|smelly|smell of|cockroach(?:es)?|mould|mold|bed ?bugs?|mice|mouse)\b",
    "location": r"\b(?:location|located|close to|walking distance|minutes? walk|tube|underground|station)\b",
    "host_help": r"\b(?:helpful|responsive|welcoming|friendly host|great host|lovely host|kind host|very kind)\b",
    "checkin": r"\b(?:check-?in|key ?box|lock ?box|self check|keys?)\b",
    "wifi_heat": r"\b(?:wifi|wi-fi|internet|heating|hot water|boiler|freezing|cold)\b",
    "stairs": r"\b(?:stairs|steep|no lift|no elevator|walk-?up|fifth floor|fourth floor|third floor)\b",
    "small": r"\b(?:small|tiny|cramped|compact|cosy|cozy)\b",
    "value": r"\b(?:value for money|great value|good value|worth it|overpriced|expensive)\b",
    "safety": r"\b(?:unsafe|safe area|felt safe|sketchy|dodgy)\b",
    "construction": r"\b(?:construction|building works|drilling|renovation)\b",
    "auto_cancel": r"(?:automated posting|reservation was canceled|host canceled this reservation|canceled this reservation)",
}
POSITIVE = r"\b(?:great|perfect|lovely|excellent|amazing|wonderful|fantastic|comfortable|clean|beautiful|highly recommend|recommend|spacious|cosy|friendly|helpful|love[d]?)\b"
NEGATIVE = r"\b(?:dirty|noisy|terrible|awful|disappointing|disappointed|poor|rude|broken|uncomfortable|smelly|worst|horrible|unsafe|misleading|cold|filthy|never again)\b"
# a review counts as English if it holds at least one very common English word
ENGLISH_RE = r"\b(?:the|and|was|very|with|were)\b"

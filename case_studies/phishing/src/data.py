"""Load the phishing table, add the registered domain, and define the feature families."""
import os, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("PHISH_SAMPLE") == "1"       # tiny run to test the code: whole domains, about 3,000 rows, outputs go to /tmp
CSV = ROOT / "data" / "dataset_phishing.csv"
SEED = 42

# Feature families. They split the 87 numeric columns by where the information comes from.
FAMILIES = {
    "URL text": ["length_url", "nb_dots", "nb_hyphens", "nb_at", "nb_qm", "nb_and", "nb_or", "nb_eq", "nb_underscore", "nb_tilde",
                 "nb_percent", "nb_slash", "nb_star", "nb_colon", "nb_comma", "nb_semicolumn", "nb_dollar", "nb_space", "nb_www",
                 "nb_com", "nb_dslash", "http_in_path", "https_token", "ratio_digits_url", "tld_in_path", "path_extension",
                 "nb_redirection", "char_repeat", "length_words_raw", "shortest_words_raw", "shortest_word_path", "longest_words_raw",
                 "longest_word_path", "avg_words_raw", "avg_word_path", "phish_hints"],
    "Host name": ["length_hostname", "ip", "ratio_digits_host", "punycode", "port", "tld_in_subdomain", "abnormal_subdomain",
                  "nb_subdomains", "prefix_suffix", "random_domain", "shortening_service", "suspecious_tld", "domain_in_brand",
                  "brand_in_subdomain", "brand_in_path", "shortest_word_host", "longest_word_host", "avg_word_host"],
    "Page content": ["nb_external_redirection", "nb_hyperlinks", "ratio_intHyperlinks", "ratio_extHyperlinks", "ratio_nullHyperlinks",
                     "nb_extCSS", "ratio_intRedirection", "ratio_extRedirection", "ratio_intErrors", "ratio_extErrors", "login_form",
                     "external_favicon", "links_in_tags", "submit_email", "ratio_intMedia", "ratio_extMedia", "sfh", "iframe",
                     "popup_window", "safe_anchor", "onmouseover", "right_clic", "empty_title", "domain_in_title", "domain_with_copyright"],
    "Outside lookups": ["whois_registered_domain", "domain_registration_length", "domain_age", "web_traffic", "dns_record",
                        "google_index", "page_rank", "statistical_report"],
}
FEATS = [c for v in FAMILIES.values() for c in v]
FAMILY_OF = {c: k for k, v in FAMILIES.items() for c in v}
# Columns an attacker who controls the page and the URL can change at almost no cost.
CHEAP = ["nb_www", "https_token", "length_url", "nb_hyphens", "nb_dots", "nb_subdomains", "nb_com", "nb_slash", "nb_qm", "nb_eq",
         "ratio_digits_url", "phish_hints", "login_form", "safe_anchor", "right_clic", "popup_window", "iframe", "empty_title",
         "domain_in_title", "domain_with_copyright", "onmouseover", "submit_email", "external_favicon"]

SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "or", "ne"}


def host_of(url):
    return re.sub(r"^[a-z]+://", "", url.lower()).split("/")[0].split("?")[0].split(":")[0]


def reg_domain(host):
    """Registered domain: last two labels, or last three when the second-to-last is a short label like co or com (co.uk).
    ponytail: a rule of thumb, the full public suffix list would be exact."""
    if re.fullmatch(r"[\d.]+", host):
        return host
    p = host.split(".")
    if len(p) >= 3 and len(p[-1]) == 2 and p[-2] in SECOND_LEVEL:
        return ".".join(p[-3:])
    return ".".join(p[-2:])


def norm_url(url):
    """Lower case, no scheme, no leading www, no trailing slash: two URLs that differ only in these are the same page."""
    u = re.sub(r"^[a-z]+://", "", url.lower().strip())
    return re.sub(r"^www\.", "", u).rstrip("/")


def load_raw(path=CSV):
    return pd.read_csv(path)


def prepare(raw):
    """Adds y (1 = phishing), host, domain, tld, scheme, norm. Row order is kept."""
    d = raw.copy()
    d["y"] = (d.status == "phishing").astype(int)
    d["host"] = d.url.map(host_of)
    d["domain"] = d.host.map(reg_domain)
    d["tld"] = d.domain.str.rsplit(".", n=1).str[-1]
    d["scheme"] = d.url.str.extract(r"^(https?)", expand=False)
    d["norm"] = d.url.map(norm_url)
    return d


def load(path=CSV):
    """Prepared table. In a smoke run keeps whole domains until about 3,000 rows."""
    d = prepare(load_raw(path))
    if SMOKE:
        rng = np.random.RandomState(0)
        doms = np.array(d.domain.drop_duplicates().tolist()); rng.shuffle(doms)
        sizes = d.domain.value_counts().reindex(doms).values
        keep = doms[np.cumsum(sizes) <= 3000]
        d = d[d.domain.isin(keep)].reset_index(drop=True)
    return d

"""Tiny text helpers so captions are built from computed numbers."""
import numpy as np

def pct(x, d=1): return f"{100 * x:.{d}f}%"
def n_(x): return f"{int(round(x)):,}"
def money(x): return f"{x:,.0f}"
def pick(cond, yes, no): return yes if cond else no          # verdict words follow the numbers
def ratio(a, b): return float(a) / float(b) if b else float("nan")


def wilson(k, n, z=1.96):
    """95% range for a rate k/n when k is small (plain 'k/n plus or minus' breaks near zero)."""
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def wrap(s, n=60):
    import textwrap
    return "\n".join(textwrap.wrap(s, n, break_long_words=False))

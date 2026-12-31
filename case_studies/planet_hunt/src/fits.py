"""Smallest FITS reader that opens a Kepler light-curve file: the first binary table, scalar columns only.
FITS is 2880-byte blocks: a text header of 80-character cards, then big-endian binary data."""
import numpy as np

KIND = {"D": ">f8", "E": ">f4", "J": ">i4", "I": ">i2", "K": ">i8", "B": "u1"}


def _header(buf, pos):
    cards = {}
    while True:
        block = buf[pos:pos + 2880].decode("ascii", "replace"); pos += 2880
        if not block:
            raise ValueError("file ended inside a header")
        for i in range(0, len(block), 80):
            key = block[i:i + 8].strip()
            if key == "END":
                return cards, pos
            if block[i + 8:i + 10] == "= ":
                v = block[i + 10:i + 80].strip()
                cards[key] = v[1:v.index("'", 1)].strip() if v.startswith("'") else v.split("/")[0].strip()


def read_table(buf, columns):
    """Return {column: array} from the first extension of a FITS file held in bytes."""
    primary, pos = _header(buf, 0)
    if int(primary.get("NAXIS", 0)):
        raise ValueError("expected an empty primary block")
    h, pos = _header(buf, pos)
    fields = []
    for i in range(1, int(h["TFIELDS"]) + 1):
        form = h[f"TFORM{i}"]
        repeat = int(form[:-1] or 1)
        if repeat != 1:
            raise ValueError("array columns are not supported")
        fields.append((h[f"TTYPE{i}"], KIND[form[-1]]))
    rows = np.frombuffer(buf, dtype=np.dtype(fields), count=int(h["NAXIS2"]), offset=pos)
    if rows.dtype.itemsize != int(h["NAXIS1"]):
        raise ValueError("row size does not match the header")
    return {c: rows[c].astype(rows[c].dtype.newbyteorder("=")) for c in columns}

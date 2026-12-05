"""Minimal, dependency-free reader for the first worksheet of an .xlsx file.

openpyxl is not installed in this project's environment, and adding packages is
out of scope for Track A, so this reads the Office Open XML parts directly with
the standard library (zipfile + xml.etree). It handles shared strings, inline
strings and numeric cells, which is all the BLS OEWS national file uses.
"""

from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def read_first_sheet(xlsx_bytes: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(xlsx_bytes))
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    sheets = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
    root = ET.fromstring(z.read(sheets[0]))
    rows: list[list] = []
    for row in root.iter(f"{{{NS['m']}}}row"):
        vals: dict[int, object] = {}
        for c in row.findall("m:c", NS):
            t = c.get("t")
            v = c.find("m:v", NS)
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
            elif v is not None:
                val = v.text
            else:
                val = None
            vals[_col_index(c.get("r"))] = val
        if vals:
            width = max(vals) + 1
            rows.append([vals.get(i) for i in range(width)])
    header = [str(h) for h in rows[0]]
    body = [r + [None] * (len(header) - len(r)) for r in rows[1:]]
    return pd.DataFrame([r[:len(header)] for r in body], columns=header)


def read_xlsx_from_zip(zip_path, member_suffix: str = ".xlsx") -> tuple[str, pd.DataFrame]:
    z = zipfile.ZipFile(zip_path)
    member = next(n for n in z.namelist() if n.endswith(member_suffix))
    return member, read_first_sheet(z.read(member))

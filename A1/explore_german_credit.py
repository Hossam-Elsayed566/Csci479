# explore_german_credit.py
#
# Explores the German Credit dataset (GermanCredit_Dataset.xlsx) and
# discretizes the "age" attribute.
#
# For every attribute it prints the item count, missing values, and
# either the value frequencies (categorical) or min/max/mean/top
# values (continuous). Then it buckets "age" into 5 age groups and
# reports the same info for the new attribute.

# Usage: python3 explore_german_credit.py GermanCredit_Dataset.xlsx

import sys
import re
import zipfile
import collections
import statistics
import xml.etree.ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def col_to_index(letters):
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def cell_ref(ref):
    # "C7" is (row=6, col=2), zero-based
    m = re.match(r"([A-Z]+)(\d+)", ref)
    return int(m.group(2)) - 1, col_to_index(m.group(1))


def shared_strings(zf):
    try:
        root = ET.fromstring(  zf.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    out = []
    for si in root.findall(f"{NS}si"):
        t = si.find(f"{NS}t")
        if t is not None:
            out.append(t.text or "")
        else:
            runs = si.findall(f"{NS}r")
            out.append("".join(r.find(f"{NS}t").text or "" for r in runs))
    return out


def sheet_path(zf, name):
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rid_target = {r.get("Id"): r.get("Target") for r in rels}
    for sh in wb.find(f"{NS}sheets").findall(f"{NS}sheet"):
        if sh.get("name") == name:
            target = rid_target[sh.get(f"{REL}id")]
            return target if target.startswith("xl/") else "xl/" + target
    raise KeyError(name)


def read_sheet(path  , name):
    with zipfile.ZipFile(path) as zf:
        strings = shared_strings( zf)
        root = ET.fromstring(zf.read(sheet_path(zf, name)))
        cells, max_r, max_c = {}, -1, -1
        for row in root.find(f"{NS}sheetData").findall(f"{NS}row"):
            for c in row.findall(f"{NS}c"):
                r, col = cell_ref(c.get("r"))
                t = c.get("t")
                v = c.find(f"{NS}v")
                if t == "s" and v is not None:
                    val = strings[  int(v.text)]
                elif t == "inlineStr":
                    el = c.find(f"{NS}is/{NS}t")
                    val = el.text if el is not None else ""
                elif v is not None and v.text is not None:
                    val = int(v.text) if re.match(r"^-?\d+$", v.text) else float(v.text)
                else:
                    val = None
                cells[(r, col)] = val
                max_r, max_c = max(max_r, r), max(max_c, col)
        grid = [[None] * (max_c + 1) for _ in range(max_r + 1)]
        for (r, c), val in cells.items():
            grid[r][c] = val
        return grid


def clean(v):
    # strip the leftover ARFF quotes, e.g. "'<0'" into "<0"
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("'") and v.endswith("'"):
            v = v[1:-1]
    return v


def is_missing(v):
    return v is None or (isinstance  ( v, str) and v.strip() in ("", "?"))


def load_meta(path):
    desc = {}
    for row in read_sheet(path, "Meta Data"):
        if row and isinstance(row[0], int) and isinstance(row[1], str):
            desc[row[0]] = row[1].strip()
    return desc


def load_data(path):
    rows =read_sheet( path, "Data")
    header = rows[1][1:22]  # 20 attributes + Credit_Risk
    records = [[clean(v) for v in r[1:22]] for r in rows[2:]]
    return header, records


def is_continuous(values):
    present= [v for v in values if not is_missing(v)]
    numeric = all(isinstance(v, (int, float)) for v in present)
    return numeric and len(set(present)) > 10


def bin_age(age):
    if age <=  24:
        return "19-24 (Young)"
    if age <=34:
        return "25-34 (Young Adult)"
    if age <= 49:
        return "35-49 (Established Adult)"
    if age <= 64:
        return "50-64 (Mature Adult)"
    return "65+ (Senior)"


def report_attribute(name, values, desc, out):
    n = len(values)
    present = [v for v in values if not is_missing(v)]
    missing = n - len(present)

    lines = []
    lines.append(f"\nAttribute: {name}")
    lines.append(f"Description : {desc}")
    lines.append(f"Count       : {n}")
    lines.append(f"Missing     : {missing} ({100 * missing / n:.1f}%)")

    if is_continuous(values):
        lo, hi = min(present),max( present)
        avg = statistics.mean(present)
        top = collections.Counter(present).most_common(3)
        lines.append("Type        : continuous")
        lines.append(f"Min/Max/Range: {lo} / {hi} / {hi - lo}")
        lines.append(f"Average     : {avg:.2f}")
        lines.append("Top 3 values:")
        for val, cnt in top:
            lines.append(f"    {val:<10} count={cnt} ({100*cnt/n:.1f}%)")
    else:
        counts = collections.Counter(present)
        lines.append("Type        : categorical")
        lines.append(f"Cardinality : {len(counts)}")
        lines.append("Values:")
        for val, cnt in counts.most_common():
            lines.append(f"    {val:<35} count={cnt} ({100*cnt/n:.1f}%)")

    text = "\n".join(lines)
    print(text)
    out.write(text + "\n")


def main():
    path = sys.argv[1] if len( sys.argv) > 1 else "GermanCredit_Dataset.xlsx"
    descriptions = load_meta(path)
    header, records = load_data(path)
    n = len(records)
    print(f"Loaded {n} records, {len(header)} columns from {path}")

    with open("exploration_output.txt", "w", encoding="utf-8") as out:
        out.write(f"GERMAN CREDIT DATASET, EXPLORATION REPORT ({n} records)\n")

        for i, name in enumerate(header):
            values = [r[i] for r in records]
            desc = descriptions.get(i + 1, "(target / class label)" if name == "Credit_Risk" else "")
            report_attribute(name, values, desc, out)

        # discretize age
        age_col = header.index("age")
        ages = [r[age_col] for r in records]
        groups = [bin_age(a) for a in ages]
        report_attribute("age_group (discretized age)", groups,
                          "age bucketed into 5 life-stage groups", out)

    print("\nSaved: exploration_output.txt")


if __name__ == "__main__":
    main()

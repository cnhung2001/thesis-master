# -*- coding: utf-8 -*-
"""
lex_diff_coverage.py
====================

CONG 1 (Gate 1) - Phan B: Do DIFF COVERAGE tren nguon tri thuc LEXICALIZATION.

Phan A (`ontology_graph_stats.py`) da cho thay canh quan he E-E gan nhu khong
phan biet duoc cac cap loai de nham. Script nay tra loi cau hoi tiep theo:

    "Nguon LEXICALIZATION (tap tu kich hoat cua tung loai) co phu duoc khoang
     trong do khong?"

Neu co  -> mo hinh tri thuc da nguon la duong di dung, va ban co so lieu de
           chung minh trong luan van.
Neu khong -> phai tinh toi nguon (e): sinh gloss phan biet bang LLM + tham dinh.

CAN DU LIEU
-----------
Tai OntoEvent tu:  https://github.com/231sm/Reasoning_In_EE
Dat thu muc dataset o dau do, roi chay:

    python lex_diff_coverage.py --data <duong_dan_thu_muc_OntoEvent>

CHE DO KHAO SAT SCHEMA
----------------------
Dinh dang file cua OntoEvent co the thay doi giua cac ban phat hanh. Chay truoc:

    python lex_diff_coverage.py --data <duong_dan> --inspect

Lenh nay KHONG tinh toan gi, chi in ra cau truc JSON tim thay (ten file, kieu
container, cac khoa cua mot ban ghi mau) de ban doi chieu va - neu can - chinh
lai phan FIELD MAP ben duoi.

Tac gia: phan tich ho tro luan van ThS - Cao Nguyen Hung
"""

from __future__ import print_function

import argparse
import csv
import io
import itertools
import json
import os
import re
import sys
from collections import defaultdict, Counter

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from ontology_graph_stats import HIERARCHY, build_index, OUT_DIR


# =============================================================================
# FIELD MAP - chinh o day neu `--inspect` cho thay ten khoa khac
# =============================================================================

TRIGGER_KEYS = ["trigger", "trigger_word", "trigger_tokens", "event_trigger"]
TYPE_KEYS = ["event_type", "type", "label", "event_subtype", "subtype"]
SUPER_KEYS = ["event_supertype", "supertype", "super_type", "coarse_type"]

# Tu dung - loai khoi tap lexicalization vi khong mang tin hieu phan biet
STOPWORDS = set("""
a an the be is are was were been being of to in on at by for with from as and or
it its this that these those he she they them his her their we you i not no
""".split())


# =============================================================================
# Doc du lieu
# =============================================================================

def iter_json_files(root):
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.lower().endswith((".json", ".jsonl")):
                yield os.path.join(dirpath, fn)


def load_any(path):
    """Doc file .json hoac .jsonl, tra ve list cac doi tuong."""
    try:
        f = io.open(path, "r", encoding="utf-8")
        text = f.read()
        f.close()
    except Exception as exc:
        return None, "khong doc duoc: %s" % exc

    if path.lower().endswith(".jsonl"):
        out = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
        return out, "jsonl"

    try:
        data = json.loads(text)
    except Exception as exc:
        return None, "khong parse duoc JSON: %s" % exc

    if isinstance(data, list):
        return data, "list"
    if isinstance(data, dict):
        # OntoEvent thuong o dang {event_type: [instances...]}
        flat = []
        nested = 0
        for k, v in data.items():
            if isinstance(v, list):
                nested += 1
                for item in v:
                    if isinstance(item, dict):
                        item = dict(item)
                        item.setdefault("__dict_key__", k)
                        flat.append(item)
        if flat:
            return flat, "dict-of-lists (%d khoa)" % nested
        return [data], "dict"
    return None, "kieu khong ho tro"


def pick(rec, keys):
    for k in keys:
        if k in rec and rec[k] not in (None, "", []):
            return rec[k]
    return None


def norm_trigger(val):
    """Chuan hoa gia tri trigger ve mot chuoi thuong."""
    if isinstance(val, list):
        val = " ".join(str(x) for x in val)
    val = str(val).strip().lower()
    val = re.sub(r"[^a-z0-9\-' ]+", "", val)
    return val.strip()


def norm_type(rec):
    """
    Tra ve ten loai day du 'Super.Sub'.
    Chap nhan nhieu bien the: 'Sub', 'Super.Sub', hoac hai truong rieng.
    """
    t = pick(rec, TYPE_KEYS) or rec.get("__dict_key__")
    if t is None:
        return None
    t = str(t).strip()
    if "." in t:
        return t
    s = pick(rec, SUPER_KEYS)
    if s:
        return "%s.%s" % (str(s).strip(), t)
    return t  # se duoc anh xa o buoc sau


def build_sub_index():
    """map ten subtype (khong dau '.') -> ten day du, de khop khi thieu supertype."""
    idx = {}
    for sup, subs in HIERARCHY.items():
        for sub in subs:
            idx.setdefault(sub.lower(), "%s.%s" % (sup, sub))
            idx.setdefault(sub.lower().replace("-", "_"), "%s.%s" % (sup, sub))
    return idx


# =============================================================================
# Che do khao sat
# =============================================================================

def inspect(root):
    print("=" * 74)
    print("SCHEMA INSPECTION -- %s" % root)
    print("=" * 74)
    found = 0
    for path in iter_json_files(root):
        recs, kind = load_any(path)
        rel = os.path.relpath(path, root)
        if recs is None:
            print("\n[skip] %s  (%s)" % (rel, kind))
            continue
        found += 1
        print("\n[file] %s" % rel)
        print("       container : %s" % kind)
        print("       records   : %d" % len(recs))
        if recs and isinstance(recs[0], dict):
            keys = sorted(recs[0].keys())
            print("       keys      : %s" % ", ".join(keys))
            sample = recs[0]
            for k in keys[:12]:
                v = sample[k]
                sv = json.dumps(v, ensure_ascii=False)
                if len(sv) > 90:
                    sv = sv[:90] + "..."
                print("         %-22s = %s" % (k, sv))
    if not found:
        print("\nKhong tim thay file JSON nao. Kiem tra lai duong dan --data.")
    print("\n" + "=" * 74)
    print("Doi chieu ten khoa o tren voi TRIGGER_KEYS / TYPE_KEYS / SUPER_KEYS")
    print("trong script, chinh lai neu can, roi chay lai KHONG co --inspect.")
    print("=" * 74)


# =============================================================================
# Tinh lexicalization + diff coverage
# =============================================================================

def collect_lexicalizations(root, min_count=1):
    sub_index = build_sub_index()
    lex = defaultdict(Counter)
    n_total = 0
    n_kept = 0
    n_unmapped = Counter()

    for path in iter_json_files(root):
        recs, _ = load_any(path)
        if not recs:
            continue
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            n_total += 1
            trg = pick(rec, TRIGGER_KEYS)
            typ = norm_type(rec)
            if trg is None or typ is None:
                continue
            if "." not in typ:
                mapped = sub_index.get(typ.lower()) or sub_index.get(
                    typ.lower().replace("_", "-"))
                if mapped is None:
                    n_unmapped[typ] += 1
                    continue
                typ = mapped
            t = norm_trigger(trg)
            if not t or t in STOPWORDS:
                continue
            lex[typ][t] += 1
            n_kept += 1

    if min_count > 1:
        for k in list(lex):
            lex[k] = Counter(dict((w, c) for w, c in lex[k].items() if c >= min_count))

    return lex, n_total, n_kept, n_unmapped


def lex_diff(subs_of, lex, top_k=None):
    rows = []
    for sup, subs in subs_of.items():
        for a, b in itertools.combinations(subs, 2):
            sa = set(lex.get(a, {}))
            sb = set(lex.get(b, {}))
            if top_k:
                sa = set(w for w, _ in lex.get(a, Counter()).most_common(top_k))
                sb = set(w for w, _ in lex.get(b, Counter()).most_common(top_k))
            only_a, only_b, shared = sa - sb, sb - sa, sa & sb
            union = sa | sb
            jacc = (len(shared) / float(len(union))) if union else 0.0
            rows.append({
                "supertype": sup,
                "type_a": a,
                "type_b": b,
                "n_lex_a": len(sa),
                "n_lex_b": len(sb),
                "n_shared": len(shared),
                "n_only_a": len(only_a),
                "n_only_b": len(only_b),
                "diff_size": len(only_a) + len(only_b),
                "jaccard": round(jacc, 4),
                "example_only_a": ", ".join(sorted(only_a)[:5]),
                "example_only_b": ", ".join(sorted(only_b)[:5]),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Gate 1 Part B - lexicalization diff coverage")
    ap.add_argument("--data", required=True, help="thu muc chua dataset OntoEvent")
    ap.add_argument("--inspect", action="store_true", help="chi in cau truc JSON roi thoat")
    ap.add_argument("--min-count", type=int, default=1,
                    help="chi giu trigger xuat hien >= N lan (mac dinh 1)")
    ap.add_argument("--top-k", type=int, default=0,
                    help="chi lay K trigger pho bien nhat moi loai (0 = lay het)")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        print("Khong tim thay thu muc: %s" % args.data)
        sys.exit(1)

    if args.inspect:
        inspect(args.data)
        return

    types, super_of, subs_of = build_index()
    lex, n_total, n_kept, n_unmapped = collect_lexicalizations(args.data, args.min_count)

    if not lex:
        print("Khong trich xuat duoc lexicalization nao.")
        print("Chay lai voi --inspect de xem cau truc file, roi chinh FIELD MAP.")
        sys.exit(2)

    rows = lex_diff(subs_of, lex, top_k=(args.top_k or None))
    empty = [r for r in rows if r["diff_size"] == 0]
    covered = [r for r in rows if r["diff_size"] >= 2]
    n_no_lex = sum(1 for t in types if not lex.get(t))

    print("=" * 74)
    print("LEXICALIZATION DIFF COVERAGE  --  Gate 1, Part B")
    print("=" * 74)
    print("Records scanned            : %d" % n_total)
    print("Trigger/type pairs kept    : %d" % n_kept)
    print("Types with lexicalization  : %d / %d" % (len(types) - n_no_lex, len(types)))
    if n_unmapped:
        print("Unmapped type labels       : %d distinct" % len(n_unmapped))
        for t, c in n_unmapped.most_common(8):
            print("    %-40s %d" % (t, c))
    print("")
    print("Within-supertype pairs     : %d" % len(rows))
    print(">>> Pairs with EMPTY lex diff  : %d (%.1f%%)"
          % (len(empty), 100.0 * len(empty) / len(rows)))
    print(">>> Pairs with lex diff >= 2   : %d (%.1f%%)"
          % (len(covered), 100.0 * len(covered) / len(rows)))
    print("")
    print("So sanh voi Phan A (canh E-E): chay ontology_graph_stats.py")
    print("")

    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    out = os.path.join(OUT_DIR, "lex_diff_coverage.csv")
    f = io.open(out, "w", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
    f.close()
    print("Wrote: %s" % out)

    lexout = os.path.join(OUT_DIR, "lexicalizations.csv")
    f = io.open(lexout, "w", encoding="utf-8-sig", newline="")
    w = csv.writer(f)
    w.writerow(["event_type", "trigger", "count"])
    for t in sorted(lex):
        for trg, c in lex[t].most_common():
            w.writerow([t, trg, c])
    f.close()
    print("Wrote: %s" % lexout)
    print("=" * 74)


if __name__ == "__main__":
    main()

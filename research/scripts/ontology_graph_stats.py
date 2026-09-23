# -*- coding: utf-8 -*-
"""
ontology_graph_stats.py
=======================

CONG 1 (Gate 1) - Phan A: Thong ke do thi ontology + do DIFF COVERAGE tren canh E-E.

Muc dich
--------
Tra loi cau hoi chan duong cua luan van:

    "Do thi quan he su kien-su kien cua OntoEvent co du thong tin de PHAN BIET
     cac cap loai su kien de nham hay khong?"

Neu cau tra loi la KHONG (du doan: dung), thi khoi 'contrastive prompt' (G2)
KHONG THE xay chi tren canh E-E, va phai chuyen sang mo hinh tri thuc da nguon
(ten loai + gloss, lexicalization, exemplar).

Dac diem
--------
* KHONG can tai dataset OntoEvent. Toan bo schema phan cap (Bang 7-8) va quan he
  E-E (Bang 9) duoc nhung truc tiep tu phu luc bai bao arXiv:2105.10922v4.
* Chi dung thu vien chuan cua Python (>= 3.6). Chay duoc ngay.

Cach chay
---------
    python ontology_graph_stats.py

Dau ra
------
    console                     : bao cao tom tat (ASCII)
    out/report_graph_stats.md   : bao cao day du (UTF-8, tieng Viet)
    out/empty_diff_pairs.csv    : danh sach cac cap co DIFF RONG  <-- ket qua quan trong nhat
    out/type_degrees.csv        : bac dinh tren canh thoi gian/nhan qua

Tac gia: phan tich ho tro luan van ThS - Cao Nguyen Hung
"""

from __future__ import print_function

import csv
import io
import itertools
import os
import sys
from collections import defaultdict, OrderedDict

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# =============================================================================
# DU LIEU 1: Phan cap loai su kien  (Bang 7 + Bang 8, phu luc OntoED)
#            supertype -> {subtype: so instance}
# =============================================================================

HIERARCHY = OrderedDict([
    ("Business", {
        "Collaboration": 272, "Declare-Bankruptcy": 95, "End-Org": 115,
        "Merge-Org": 41, "Start-Org": 162,
    }),
    ("Cause-Effect", {
        "Causation": 3387, "Cause-Change-Of-Position-On-A-Scale": 1138,
        "Cause-Change-Of-Strength": 1180, "Cause-To-Amalgamate": 374,
        "Cause-To-Be-Included": 850, "Cause-To-Make-Progress": 448,
        "Influence": 812,
    }),
    ("Commerce", {
        "Carry-Goods": 62, "Commerce-Buy": 64, "Commerce-Pay": 114,
        "Commerce-Sell": 153, "Manufacturing": 411,
    }),
    ("Conflict", {
        "Attack": 3550, "Bearing-Arms": 115, "Besieging": 312, "Conquering": 1754,
        "Defending": 923, "Escaping": 956, "Hostile-Encounter": 3620, "Killing": 2030,
        "Military-Operation": 1257, "Protest": 185, "Quarreling": 215, "Releasing": 143,
        "Rescuing": 162, "Revenge": 64, "Sending": 512, "Terrorism": 309,
        "Use-Firearm": 538, "Violence": 419,
    }),
    ("Contact", {
        "Broadcast": 638, "Come-Together": 400, "Communication": 582,
        "Contact": 237, "Correspondence": 197, "Telling": 195,
    }),
    ("Crime", {
        "Kidnapping": 109, "Robbery": 70, "Theft": 24,
    }),
    ("Justice", {
        "Acquit": 27, "Appeal": 125, "Arrest": 379, "Committing-Crime": 265,
        "Convict": 260, "Criminal-Investigation": 277, "Execute": 70, "Extradition": 14,
        "Fine": 84, "Justifying": 34, "Legal-Rulings": 241, "Pardon": 10,
        "Prison": 69, "Release-Parole": 95, "Sentence": 321, "Sue": 196,
    }),
    ("Life", {
        "Award": 71, "Be-Born": 128, "Bodily-Harm": 1255, "Breathing": 7,
        "Cure": 88, "Death": 1226, "Divorce": 65, "Education-Teaching": 132,
        "Marry": 205, "Name-Conferral": 760, "Recovering": 337,
    }),
    ("Movement", {
        "Arriving": 1542, "Body-Movement": 140, "Departing": 488,
        "Motion-Directional": 869, "Placing": 815, "Transport-Artifact": 241,
        "Transport-Person": 446, "Traveling": 937,
    }),
    ("Natural-Disaster", {
        "Catastrophe": 3974, "Damaging": 1227, "Destroying": 1445,
    }),
    ("Personnel", {
        "Change-Of-Leadership": 933, "Elect": 577, "Employment": 156,
        "End-Position": 887, "Nominate": 45, "Start-Position": 506,
    }),
    # Giu nguyen loi chinh ta "Proecess" cua bai bao goc de doi chieu duoc
    ("Proecess", {
        "Confronting-Problem": 225, "Process-End": 1730,
        "Process-Start": 3275, "Resolve-Problem": 157,
    }),
    ("Transaction", {
        "Earnings-And-Losses": 1104, "Exchange": 79, "Getting": 1067, "Giving": 695,
        "Receiving": 362, "Renting": 21, "Supply": 618, "Transaction": 50,
    }),
])


# =============================================================================
# DU LIEU 2: Quan he su kien-su kien  (Bang 9, phu luc OntoED)
#            (head, relation, tail)
# =============================================================================

EE_RELATIONS = [
    # ---------------- BEFORE ----------------
    ("Personnel.Start-Position",        "BEFORE", "Personnel.End-Position"),
    ("Personnel.Nominate",              "BEFORE", "Personnel.Elect"),
    ("Commerce.Commerce-Sell",          "BEFORE", "Commerce.Commerce-Buy"),
    ("Commerce.Manufacturing",          "BEFORE", "Commerce.Carry-Goods"),
    ("Life.Marry",                      "BEFORE", "Life.Divorce"),
    ("Life.Be-Born",                    "BEFORE", "Life.Name-Conferral"),
    ("Justice.Arrest",                  "BEFORE", "Justice.Prison"),
    ("Justice.Sue",                     "BEFORE", "Justice.Criminal-Investigation"),
    ("Justice.Criminal-Investigation",  "BEFORE", "Justice.Legal-Rulings"),
    ("Transaction.Transaction",         "BEFORE", "Transaction.Earnings-And-Losses"),
    ("Proecess.Confronting-Problem",    "BEFORE", "Proecess.Resolve-Problem"),
    ("Justice.Justifying",              "BEFORE", "Justice.Committing-Crime"),
    ("Justice.Convict",                 "BEFORE", "Justice.Execute"),
    ("Justice.Convict",                 "BEFORE", "Justice.Fine"),
    ("Justice.Convict",                 "BEFORE", "Justice.Extradition"),
    ("Justice.Convict",                 "BEFORE", "Justice.Sentence"),
    ("Justice.Sentence",                "BEFORE", "Justice.Release-Parole"),
    ("Justice.Acquit",                  "BEFORE", "Justice.Pardon"),

    # ---------------- AFTER ----------------
    ("Movement.Arriving",       "AFTER", "Movement.Transport-Artifact"),
    ("Movement.Arriving",       "AFTER", "Movement.Departing"),
    ("Movement.Arriving",       "AFTER", "Movement.Transport-Person"),
    ("Business.End-Org",        "AFTER", "Business.Start-Org"),
    ("Life.Death",              "AFTER", "Life.Be-Born"),
    ("Life.Cure",               "AFTER", "Life.Bodily-Harm"),
    ("Proecess.Process-End",    "AFTER", "Proecess.Process-Start"),
    ("Justice.Appeal",          "AFTER", "Justice.Sue"),
    ("Conflict.Escaping",       "AFTER", "Conflict.Besieging"),
    ("Conflict.Bearing-Arms",   "AFTER", "Conflict.Use-Firearm"),

    # ---------------- EQUAL ----------------
    ("Commerce.Commerce-Pay",           "EQUAL", "Commerce.Commerce-Buy"),
    ("Business.Declare-Bankruptcy",     "EQUAL", "Business.End-Org"),
    ("Business.Merge-Org",              "EQUAL", "Business.Collaboration"),
    ("Transaction.Getting",             "EQUAL", "Transaction.Receiving"),
    ("Transaction.Giving",              "EQUAL", "Transaction.Supply"),
    ("Transaction.Renting",             "EQUAL", "Transaction.Exchange"),
    ("Movement.Traveling",              "EQUAL", "Movement.Transport-Person"),
    ("Natural-Disaster.Damaging",       "EQUAL", "Natural-Disaster.Destroying"),
    ("Movement.Body-Movement",          "EQUAL", "Movement.Traveling"),
    ("Life.Cure",                       "EQUAL", "Life.Recovering"),
    ("Justice.Extradition",             "EQUAL", "Justice.Legal-Rulings"),
    ("Conflict.Revenge",                "EQUAL", "Conflict.Hostile-Encounter"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Quarreling"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Use-Firearm"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Violence"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Attack"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Killing"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Besieging"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Conquering"),
    ("Conflict.Protest",                "EQUAL", "Conflict.Defending"),

    # ---------------- CAUSE ----------------
    ("Cause-Effect.Causation",          "CAUSE", "Cause-Effect.Influence"),
    ("Natural-Disaster.Catastrophe",    "CAUSE", "Natural-Disaster.Damaging"),
    ("Conflict.Attack",                 "CAUSE", "Life.Bodily-Harm"),
    ("Conflict.Killing",                "CAUSE", "Life.Death"),

    # ---------------- CAUSEDBY ----------------
    ("Justice.Arrest",  "CAUSEDBY", "Crime.Kidnapping"),
    ("Justice.Arrest",  "CAUSEDBY", "Crime.Robbery"),
    ("Justice.Arrest",  "CAUSEDBY", "Crime.Theft"),
    ("Justice.Arrest",  "CAUSEDBY", "Conflict.Attack"),
    ("Justice.Arrest",  "CAUSEDBY", "Conflict.Killing"),
]

TC_RELATIONS = ("BEFORE", "AFTER", "EQUAL", "CAUSE", "CAUSEDBY")
SYMMETRIC = ("EQUAL",)
INVERSE = {"BEFORE": "AFTER", "AFTER": "BEFORE", "CAUSE": "CAUSEDBY", "CAUSEDBY": "CAUSE"}

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


# =============================================================================
# Xay do thi
# =============================================================================

def build_index():
    """Tra ve (types, super_of, subs_of). Ten loai day du dang 'Super.Sub'."""
    types = []
    super_of = {}
    subs_of = OrderedDict()
    for sup, subs in HIERARCHY.items():
        subs_of[sup] = []
        for sub in subs:
            full = "%s.%s" % (sup, sub)
            types.append(full)
            super_of[full] = sup
            subs_of[sup].append(full)
    return types, super_of, subs_of


def validate(types):
    """Kiem tra moi dau mut cua canh E-E deu ton tai trong schema phan cap."""
    known = set(types)
    missing = []
    for h, r, t in EE_RELATIONS:
        if h not in known:
            missing.append((h, r, t, "head"))
        if t not in known:
            missing.append((h, r, t, "tail"))
    return missing


def build_neighbourhoods(types):
    """
    N_tc[e] = tap cac canh thoi gian/nhan qua co huong, chuan hoa.

    Moi canh duoc bieu dien tu goc nhin cua e:
        (huong, quan_he, loai_kia)
    voi huong in {'out', 'in'}. Quan he doi xung (EQUAL) luon dung huong 'out'
    de hai dau mut nhin thay cung mot bo.
    """
    n_tc = defaultdict(set)
    for h, r, t in EE_RELATIONS:
        if r in SYMMETRIC:
            n_tc[h].add(("out", r, t))
            n_tc[t].add(("out", r, h))
        else:
            n_tc[h].add(("out", r, t))
            n_tc[t].add(("in", r, h))
    for e in types:
        n_tc.setdefault(e, set())
    return n_tc


# =============================================================================
# Phan tich 1: thong ke canh
# =============================================================================

def edge_statistics(types, subs_of):
    rel_counts = defaultdict(int)
    for _, r, _ in EE_RELATIONS:
        rel_counts[r] += 1

    n_tc_pairs = len(EE_RELATIONS)

    # CoSuper: moi cap subtype cung supertype (vo huong)
    cosuper = 0
    cosuper_by_super = OrderedDict()
    for sup, subs in subs_of.items():
        c = len(subs) * (len(subs) - 1) // 2
        cosuper_by_super[sup] = (len(subs), c)
        cosuper += c

    n_subsuper = len(types)          # moi subtype -> 1 supertype
    hierarchy_directed = n_subsuper * 2   # SubSuper + SuperSub
    cosuper_directed = cosuper * 2

    total_directed = hierarchy_directed + cosuper_directed + n_tc_pairs
    informative_ratio = 100.0 * n_tc_pairs / total_directed

    return {
        "rel_counts": dict(rel_counts),
        "n_tc_pairs": n_tc_pairs,
        "cosuper_undirected": cosuper,
        "cosuper_directed": cosuper_directed,
        "cosuper_by_super": cosuper_by_super,
        "hierarchy_directed": hierarchy_directed,
        "total_directed": total_directed,
        "informative_ratio": informative_ratio,
    }


def degree_statistics(types, n_tc):
    degs = [(e, len(n_tc[e])) for e in types]
    degs.sort(key=lambda kv: (-kv[1], kv[0]))
    nonzero = [d for _, d in degs if d > 0]
    return {
        "degrees": degs,
        "n_isolated": sum(1 for _, d in degs if d == 0),
        "mean_degree": (sum(d for _, d in degs) / float(len(degs))) if degs else 0.0,
        "mean_degree_nonzero": (sum(nonzero) / float(len(nonzero))) if nonzero else 0.0,
        "max_degree": degs[0] if degs else None,
    }


# =============================================================================
# Phan tich 2: DIFF COVERAGE  <-- ket qua quan trong nhat
# =============================================================================

def diff_coverage(subs_of, n_tc):
    """
    Voi moi cap subtype CUNG SUPERTYPE (tap cac cap 'de nham' theo cau truc),
    tinh hieu doi xung cua vung lang gieng thoi gian/nhan qua.

    Chu y quan trong:
      Ta CO TINH quan he anh-em (CoSuper) vao diff, vi trong cung mot supertype
      thi tap anh-em cua A va B chi khac nhau o chinh A va B - mot khac biet
      hoan toan VO NGHIA ve mat phan biet ngu nghia ("A khong phai anh em cua
      chinh no"). Dua no vao se lam so lieu dep mot cach gia tao.
    """
    rows = []
    for sup, subs in subs_of.items():
        for a, b in itertools.combinations(subs, 2):
            na, nb = n_tc[a], n_tc[b]
            only_a = na - nb
            only_b = nb - na
            shared = na & nb
            rows.append({
                "supertype": sup,
                "type_a": a,
                "type_b": b,
                "deg_a": len(na),
                "deg_b": len(nb),
                "n_shared": len(shared),
                "n_only_a": len(only_a),
                "n_only_b": len(only_b),
                "diff_size": len(only_a) + len(only_b),
                "both_isolated": (len(na) == 0 and len(nb) == 0),
            })
    return rows


# =============================================================================
# Phan tich 3: kiem tra nhat quan tien de (L2)
# =============================================================================

class UnionFind(object):
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def equal_closure():
    """transitiveOP(EQUAL) => cac thanh phan lien thong tro thanh MOT lop tuong duong."""
    uf = UnionFind()
    members = set()
    for h, r, t in EE_RELATIONS:
        if r == "EQUAL":
            uf.union(h, t)
            members.add(h)
            members.add(t)
    comps = defaultdict(list)
    for m in members:
        comps[uf.find(m)].append(m)
    out = [sorted(v) for v in comps.values()]
    out.sort(key=len, reverse=True)
    return out


def before_graph():
    """
    Dung do thi BEFORE day du theo tien de cua bai bao:
      - canh BEFORE truc tiep
      - inverseOP(BEFORE, AFTER):  a AFTER b  =>  b BEFORE a
      - subOP(CAUSE, BEFORE):      a CAUSE b  =>  a BEFORE b
      - inverseOP(CAUSE, CAUSEDBY): a CAUSEDBY b => b CAUSE a => b BEFORE a
    """
    g = defaultdict(set)
    for h, r, t in EE_RELATIONS:
        if r == "BEFORE":
            g[h].add(t)
        elif r == "AFTER":
            g[t].add(h)
        elif r == "CAUSE":
            g[h].add(t)
        elif r == "CAUSEDBY":
            g[t].add(h)
    return g


def find_cycles(graph):
    """Tim chu trinh bang DFS mau (du de phat hien ton tai chu trinh)."""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = defaultdict(int)
    stack = []
    cycles = []

    def dfs(u):
        colour[u] = GREY
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if colour[v] == GREY:
                idx = stack.index(v)
                cycles.append(list(stack[idx:]) + [v])
            elif colour[v] == WHITE:
                dfs(v)
        stack.pop()
        colour[u] = BLACK

    nodes = set(graph.keys())
    for vs in graph.values():
        nodes |= vs
    for n in sorted(nodes):
        if colour[n] == WHITE:
            dfs(n)
    return cycles


def equal_before_conflict(eq_components, bgraph):
    """
    Phat hien mau thuan: hai loai bi EQUAL-closure gop lam mot, nhung lai co
    quan he BEFORE giua chung => 'xay ra dong thoi' VA 'xay ra truoc'.
    """
    conflicts = []
    for comp in eq_components:
        s = set(comp)
        for u in comp:
            for v in bgraph.get(u, ()):
                if v in s:
                    conflicts.append((u, v))
    return conflicts


# =============================================================================
# Phan tich 4: thong ke duong di (cho G3)
# =============================================================================

def path_counts(types, n_tc, max_len=3):
    """Dem so duong di don do dai 1..max_len chi qua canh thoi gian/nhan qua."""
    adj = defaultdict(set)
    for e in types:
        for _, _, other in n_tc[e]:
            adj[e].add(other)

    counts = dict((k, 0) for k in range(1, max_len + 1))

    def walk(start, cur, depth, visited):
        for nxt in adj.get(cur, ()):
            if nxt in visited:
                continue
            counts[depth] += 1
            if depth < max_len:
                visited.add(nxt)
                walk(start, nxt, depth + 1, visited)
                visited.discard(nxt)

    for e in types:
        walk(e, e, 1, set([e]))
    return counts


# =============================================================================
# Xuat bao cao
# =============================================================================

def ensure_out():
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)


def write_csv(path, fieldnames, rows):
    f = io.open(path, "w", encoding="utf-8-sig", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow(r)
    f.close()


def main():
    ensure_out()
    types, super_of, subs_of = build_index()

    missing = validate(types)
    n_tc = build_neighbourhoods(types)

    es = edge_statistics(types, subs_of)
    ds = degree_statistics(types, n_tc)
    dc = diff_coverage(subs_of, n_tc)
    eqc = equal_closure()
    bg = before_graph()
    cycles = find_cycles(bg)
    eb_conf = equal_before_conflict(eqc, bg)
    pc = path_counts(types, n_tc, max_len=3)

    empty = [r for r in dc if r["diff_size"] == 0]
    both_iso = [r for r in empty if r["both_isolated"]]
    pct_empty = 100.0 * len(empty) / len(dc) if dc else 0.0

    # Phan bo kich thuoc diff. Chi so "diff rong" mot minh chua du trung thuc:
    # mot cap co diff = 1 canh cung gan nhu khong the phan biet trong thuc te.
    hist = defaultdict(int)
    for r in dc:
        hist[r["diff_size"]] += 1
    cum = 0
    hist_rows = []
    for k in sorted(hist):
        cum += hist[k]
        hist_rows.append((k, hist[k], 100.0 * hist[k] / len(dc), 100.0 * cum / len(dc)))
    pct_le2 = 100.0 * sum(v for k, v in hist.items() if k <= 2) / len(dc)

    # ---------------- console (ASCII) ----------------
    line = "=" * 74
    print(line)
    print("ONTOEVENT ONTOLOGY GRAPH STATISTICS  --  Gate 1, Part A")
    print(line)
    if missing:
        print("[WARN] %d endpoint(s) not found in hierarchy:" % len(missing))
        for m in missing[:10]:
            print("       ", m)
    else:
        print("[OK]   All E-E edge endpoints resolve against the hierarchy.")
    print("")
    print("Types                          : %d subtypes / %d supertypes"
          % (len(types), len(subs_of)))
    print("Temporal+causal edges (T/C)    : %d" % es["n_tc_pairs"])
    for r in TC_RELATIONS:
        print("    %-10s               : %d" % (r, es["rel_counts"].get(r, 0)))
    print("CoSuper pairs (undirected)     : %d" % es["cosuper_undirected"])
    print("Hierarchy edges (directed)     : %d" % es["hierarchy_directed"])
    print("Total type-level edges (dir.)  : %d" % es["total_directed"])
    print("")
    print(">>> INFORMATIVE (T/C) SHARE    : %.1f%%" % es["informative_ratio"])
    print("")
    print("Types with NO T/C edge         : %d / %d  (%.1f%%)"
          % (ds["n_isolated"], len(types), 100.0 * ds["n_isolated"] / len(types)))
    print("Mean T/C degree (all types)    : %.2f" % ds["mean_degree"])
    print("Mean T/C degree (connected)    : %.2f" % ds["mean_degree_nonzero"])
    print("Highest degree                 : %s (%d)"
          % (ds["max_degree"][0], ds["max_degree"][1]))
    print("")
    print("-" * 74)
    print("DIFF COVERAGE  (within-supertype pairs = structurally confusable)")
    print("-" * 74)
    print("Pairs examined                 : %d" % len(dc))
    print(">>> Pairs with EMPTY diff      : %d  (%.1f%%)" % (len(empty), pct_empty))
    print("    ... of which both isolated : %d" % len(both_iso))
    print(">>> Pairs with diff <= 2 edges : %d  (%.1f%%)"
          % (sum(v for k, v in hist.items() if k <= 2), pct_le2))
    print("")
    print("    diff_size   #pairs       %     cumul%")
    for k, v, p, cp in hist_rows:
        print("    %9d %8d  %6.1f   %7.1f" % (k, v, p, cp))
    print("")
    print("Examples of empty-diff pairs (OntoED cannot separate these):")
    for r in empty[:12]:
        print("    %-26s  vs  %-26s"
              % (r["type_a"].split(".", 1)[1], r["type_b"].split(".", 1)[1]))
    print("")
    print("-" * 74)
    print("AXIOM CONSISTENCY  (limitation L2)")
    print("-" * 74)
    big = [c for c in eqc if len(c) > 2]
    print("EQUAL components after transitive closure : %d" % len(eqc))
    print("Components collapsing >2 types            : %d" % len(big))
    for c in big:
        print("    size %d : %s" % (len(c), ", ".join(x.split(".", 1)[1] for x in c)))
    print("BEFORE-graph cycles found                 : %d" % len(cycles))
    for c in cycles[:5]:
        print("    ", " -> ".join(x.split(".", 1)[1] for x in c))
    print("EQUAL/BEFORE contradictions               : %d" % len(eb_conf))
    for u, v in eb_conf[:8]:
        print("    %s EQUAL-collapsed with %s, yet %s BEFORE %s"
              % (u.split(".", 1)[1], v.split(".", 1)[1],
                 u.split(".", 1)[1], v.split(".", 1)[1]))
    print("")
    print("-" * 74)
    print("PATH STATISTICS over T/C edges only  (relevant to G3)")
    print("-" * 74)
    for k in sorted(pc):
        print("    simple paths of length %d : %d" % (k, pc[k]))
    print("")
    print(line)
    print("Wrote: %s" % os.path.join(OUT_DIR, "report_graph_stats.md"))
    print("Wrote: %s" % os.path.join(OUT_DIR, "empty_diff_pairs.csv"))
    print("Wrote: %s" % os.path.join(OUT_DIR, "type_degrees.csv"))
    print(line)

    # ---------------- CSV ----------------
    write_csv(
        os.path.join(OUT_DIR, "empty_diff_pairs.csv"),
        ["supertype", "type_a", "type_b", "deg_a", "deg_b",
         "n_shared", "n_only_a", "n_only_b", "diff_size", "both_isolated"],
        empty,
    )
    write_csv(
        os.path.join(OUT_DIR, "type_degrees.csv"),
        ["event_type", "supertype", "tc_degree"],
        [{"event_type": e, "supertype": super_of[e], "tc_degree": d}
         for e, d in ds["degrees"]],
    )

    # ---------------- bao cao markdown (tieng Viet) ----------------
    R = []
    R.append(u"# Cong 1 - Phan A: Thong ke do thi ontology OntoEvent\n")
    R.append(u"*Sinh tu dinh nghia schema trong phu luc bai bao OntoED "
             u"(Bang 7, 8, 9 - arXiv:2105.10922v4). Khong can tai dataset.*\n")

    R.append(u"\n## 1. Ket luan mot dong\n")
    R.append(u"> **Chi %.1f%% canh muc loai mang thong tin thoi gian/nhan qua. "
             u"%.1f%% cac cap loai cung supertype co DIFF RONG tren canh E-E.**\n"
             % (es["informative_ratio"], pct_empty))

    R.append(u"\n## 2. Thong ke canh\n")
    R.append(u"| Hang muc | So luong |")
    R.append(u"|---|---|")
    R.append(u"| Subtype | %d |" % len(types))
    R.append(u"| Supertype | %d |" % len(subs_of))
    for r in TC_RELATIONS:
        R.append(u"| %s | %d |" % (r, es["rel_counts"].get(r, 0)))
    R.append(u"| **Tong canh thoi gian/nhan qua** | **%d** |" % es["n_tc_pairs"])
    R.append(u"| CoSuper (vo huong) | %d |" % es["cosuper_undirected"])
    R.append(u"| CoSuper (co huong) | %d |" % es["cosuper_directed"])
    R.append(u"| SubSuper + SuperSub | %d |" % es["hierarchy_directed"])
    R.append(u"| **Tong canh muc loai (co huong)** | **%d** |" % es["total_directed"])
    R.append(u"| **Ti le canh MANG THONG TIN** | **%.1f%%** |" % es["informative_ratio"])

    R.append(u"\n### 2.1. CoSuper theo tung supertype\n")
    R.append(u"| Supertype | #Subtype | #Cap CoSuper |")
    R.append(u"|---|---|---|")
    for sup, (n, c) in es["cosuper_by_super"].items():
        R.append(u"| %s | %d | %d |" % (sup, n, c))

    R.append(u"\n## 3. Bac dinh tren canh thoi gian/nhan qua\n")
    R.append(u"| Chi so | Gia tri |")
    R.append(u"|---|---|")
    R.append(u"| Loai KHONG co canh T/C nao | %d / %d (%.1f%%) |"
             % (ds["n_isolated"], len(types), 100.0 * ds["n_isolated"] / len(types)))
    R.append(u"| Bac trung binh (toan bo) | %.2f |" % ds["mean_degree"])
    R.append(u"| Bac trung binh (chi loai co canh) | %.2f |" % ds["mean_degree_nonzero"])
    R.append(u"| Bac cao nhat | %s (%d) |" % (ds["max_degree"][0], ds["max_degree"][1]))

    R.append(u"\n### 3.1. Top 15 loai co bac cao nhat\n")
    R.append(u"| Loai su kien | Bac T/C |")
    R.append(u"|---|---|")
    for e, d in ds["degrees"][:15]:
        R.append(u"| %s | %d |" % (e, d))

    R.append(u"\n## 4. DIFF COVERAGE (ket qua quan trong nhat)\n")
    R.append(u"Xet moi cap subtype **cung supertype** - day la tap cac cap de nham "
             u"ve mat cau truc, va la noi loi #1 cua OntoED sinh ra.\n")
    R.append(u"| Chi so | Gia tri |")
    R.append(u"|---|---|")
    R.append(u"| So cap xem xet | %d |" % len(dc))
    R.append(u"| **Cap co DIFF RONG** | **%d (%.1f%%)** |" % (len(empty), pct_empty))
    R.append(u"| Trong do ca hai deu khong co canh T/C nao | %d |" % len(both_iso))
    R.append(u"| **Cap co DIFF <= 2 canh** | **%d (%.1f%%)** |"
             % (sum(v for k, v in hist.items() if k <= 2), pct_le2))
    R.append(u"\nDanh sach day du: `out/empty_diff_pairs.csv`\n")

    R.append(u"\n### 4.0. Phan bo kich thuoc DIFF\n")
    R.append(u"Chi so 'diff rong' mot minh chua du trung thuc: mot cap co diff = 1 canh "
             u"cung gan nhu khong the phan biet duoc trong thuc te. Bang duoi cho thay "
             u"buc tranh day du.\n")
    R.append(u"| Kich thuoc DIFF | So cap | % | Luy ke % |")
    R.append(u"|---|---|---|---|")
    for k, v, p, cp in hist_rows:
        R.append(u"| %d | %d | %.1f | %.1f |" % (k, v, p, cp))

    R.append(u"\n### 4.1. Cac cap de nham dien hinh co DIFF = 0\n")
    R.append(u"| Supertype | Loai A | Loai B |")
    R.append(u"|---|---|---|")
    for r in empty[:30]:
        R.append(u"| %s | %s | %s |"
                 % (r["supertype"], r["type_a"].split(".", 1)[1],
                    r["type_b"].split(".", 1)[1]))

    R.append(u"\n### 4.2. Y nghia\n")
    R.append(u"Voi nhung cap nay, do thi quan he E-E **khong cung cap bat ky dau hieu "
             u"phan biet nao**. Suy ra:\n")
    R.append(u"1. Khoi prompt tuong phan (G2) **khong the** xay chi tren canh E-E.\n")
    R.append(u"2. Bat buoc phai dung **tri thuc da nguon**: ten loai + gloss, "
             u"lexicalization (trigger), exemplar tuong phan.\n")
    R.append(u"3. Loi #1 ma OntoED tu bao cao (Robbery vs Kidnapping) khong phai "
             u"tai nan - no la **he qua cau truc tat yeu**.\n")

    R.append(u"\n## 5. Kiem tra nhat quan tien de (han che L2)\n")
    R.append(u"| Kiem tra | Ket qua |")
    R.append(u"|---|---|")
    R.append(u"| So thanh phan EQUAL sau bao dong bac cau | %d |" % len(eqc))
    R.append(u"| Thanh phan gop > 2 loai | %d |" % len(big))
    R.append(u"| Chu trinh trong do thi BEFORE | %d |" % len(cycles))
    R.append(u"| Mau thuan EQUAL/BEFORE | %d |" % len(eb_conf))
    if big:
        R.append(u"\n**Cac lop tuong duong bi gop sai:**\n")
        for c in big:
            R.append(u"- `%d loai`: %s" % (len(c), u", ".join(x for x in c)))
        R.append(u"\n> `transitiveOP(EQUAL)` ep cac loai tren thanh MOT lop tuong duong. "
                 u"Vi du hau qua: cac loai co so instance chenh nhau hang chuc lan va "
                 u"ngu nghia hoan toan khac nhau bi coi la 'xay ra dong thoi'.\n")
    if cycles:
        R.append(u"\n**Chu trinh BEFORE (vi pham tinh phi chu trinh cua thu tu thoi gian):**\n")
        for c in cycles[:10]:
            R.append(u"- %s" % u" -> ".join(c))
    if eb_conf:
        R.append(u"\n**Mau thuan EQUAL vs BEFORE:**\n")
        for u_, v_ in eb_conf[:15]:
            R.append(u"- `%s` bi gop EQUAL voi `%s`, nhung dong thoi `%s BEFORE %s`"
                     % (u_, v_, u_, v_))

    R.append(u"\n## 6. Thong ke duong di (lien quan G3)\n")
    R.append(u"Chi dem duong di **don** di qua canh thoi gian/nhan qua "
             u"(bo qua CoSuper va phan cap).\n")
    R.append(u"| Do dai duong di | So luong |")
    R.append(u"|---|---|")
    for k in sorted(pc):
        R.append(u"| %d | %d |" % (k, pc[k]))
    R.append(u"\n> Neu so duong di do dai >= 2 qua nho so voi 100 loai, "
             u"thi traversal da buoc (G3) khong co du vat lieu de hoat dong, "
             u"va nen ha xuong thanh mot chieu ablation thay vi mot dong gop.\n")

    R.append(u"\n## 7. Viec tiep theo\n")
    R.append(u"- [ ] Chay `lex_diff_coverage.py` de do DIFF COVERAGE tren nguon "
             u"**lexicalization** (can tai dataset OntoEvent)\n")
    R.append(u"- [ ] Doi chieu: nguon nao (edges / name / lex / exemplar) "
             u"phu duoc bao nhieu % cac cap de nham\n")
    R.append(u"- [ ] Quyet dinh: co giu traversal da buoc (G3) lam dong gop khong\n")

    f = io.open(os.path.join(OUT_DIR, "report_graph_stats.md"), "w", encoding="utf-8")
    f.write(u"\n".join(R))
    f.write(u"\n")
    f.close()


if __name__ == "__main__":
    main()

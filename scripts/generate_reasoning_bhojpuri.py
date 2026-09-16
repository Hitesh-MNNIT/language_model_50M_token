import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")
import json, random
from pathlib import Path

random.seed(42)

# Three entity pools — POOL_TRAIN and POOL_TEST_ENT are completely disjoint
# Bhojpuri morphological forms (suffix -u, -va, -iya, etc.) — no overlap with Hindi pools
POOL_TRAIN = [
    "रामु", "श्यामु", "मोहनु", "सोहनु", "रविउ", "अरुणु", "विकासु", "सुरेशु",
    "कमलु", "गोपालु", "रमेशु", "महेशु", "दिनेशु", "नरेशु", "उमेशु", "जगदीशु",
    "प्रकाशु", "सुभाषु", "मुकेशु", "राकेशु", "अजयु", "विजयु", "संजयु", "अभयु",
    "प्रियवा", "रियवा", "नीतवा", "सीतवा", "गीतवा", "ललितवा", "ममतवा", "सवितवा",
    "आमु", "सेबु", "केलवा", "अंगूरु", "संतरवा", "अमरूदु", "पपीतवा", "नाशपातिउ",
    "कुर्सिया", "मेजवा", "किताबु", "थैलवा", "बोतलु", "डिब्बवा", "घड़िया", "कलमु",
    "बिलइया", "कुकुरु", "हाथिउ", "घोड़वा", "गइया", "भइंसवा", "बकरिया", "खरगोशु",
    "नदिया", "पहाड़ु", "मैदानु", "शहरु", "गांवु", "बजारु", "इस्कूलु", "अस्पतालु",
    "लालु", "नीलवा", "हरियरु", "पियरवा", "सफेदु", "कालवा", "गुलाबिउ", "नरंगिउ",
    "सोमारु", "मंगलु", "बुधवारु", "बिरहस्पतिउ", "शुक्करु", "शनीचरु", "एतवारु", "जनवरिउ",
]
POOL_TEST_ENT = [
    "अनिलवा", "सुनिलु", "पवनु", "भवनु",
    "लीचिउ", "इमलिउ", "जामुनु", "अमचूरु",
    "तितलिया", "मखिया", "मछलिया", "कबूतरु",
    "इस्टेशनु", "बंदरगाहु", "हवाई अड्डवा", "मंदिरु",
    "फरवरिउ", "मार्चु", "अप्रैलु", "मइया",
]

# Dimension vocab: (dim_name, unit, comparative_more, comparative_less)
DIMENSIONS = [
    ("उमिर",   "साल",       "जादा", "कम"),
    ("ऊंचाई",  "सेमी",      "जादा", "कम"),
    ("दाम",    "रुपइया",    "जादा", "कम"),
    ("वजन",    "किलो",      "जादा", "कम"),
    ("रफ्तार", "किमी/घंटा", "जादा", "कम"),
]

# ---------- Template functions — 3 classes × 4 surface forms each ----------

def t1_sf0(a, b, dim, unit, va, vb):
    """Pairwise — direct statement, ask who has more."""
    winner = a if va > vb else b
    return (f"{a} के {dim} {va} {unit} बा। {b} के {dim} {vb} {unit} बा। "
            f"केकर {dim} जादा बा?", winner)

def t1_sf1(a, b, dim, unit, va, vb):
    """Pairwise — combined statement."""
    winner = a if va > vb else b
    return (f"{a} के {dim} {va} {unit} आ {b} के {dim} {vb} {unit} बा। "
            f"दुनो में से {dim} में बड़ का बा?", winner)

def t1_sf2(a, b, dim, unit, va, vb):
    """Pairwise — conditional phrasing."""
    winner = a if va > vb else b
    return (f"अगर {a} के {dim} {va} {unit} बा आ {b} के {dim} {vb} {unit} बा, "
            f"त {dim} में आगे कौन बा?", winner)

def t1_sf3(a, b, dim, unit, va, vb):
    """Pairwise — held-out wording: ask who has LESS."""
    loser = b if va > vb else a
    return (f"{a} के {dim} {b} से {abs(va-vb)} {unit} जादा बा, {a} के {dim} {va} {unit} बा। "
            f"{dim} में छोट कौन बा?", loser)

def t2_sf0(a, b, c, dim, unit):
    """Chain — ask smallest."""
    return (f"{a} के {dim} {b} से जादा बा। {b} के {dim} {c} से जादा बा। "
            f"सबसे कम {dim} केकर बा?", c)

def t2_sf1(a, b, c, dim, unit):
    """Chain — ask largest."""
    return (f"{a} के {dim} {b} से जादा बा। {b} के {dim} {c} से जादा बा। "
            f"सबसे जादा {dim} केकर बा?", a)

def t2_sf2(a, b, c, dim, unit):
    """Chain — different ordering words."""
    return (f"{a} के {dim}, {b} के {dim} से जादे बा। "
            f"{b} के {dim}, {c} के {dim} से जादे बा। "
            f"सबसे न्यून {dim} केकर बा?", c)

def t2_sf3(a, b, c, dim, unit):
    """Chain — held-out: ask who is biggest and smallest."""
    return (f"{a} के {dim} {b} से बड़ बा आ {b} के {dim} {c} से बड़ बा। "
            f"सबसे बड़ आ सबसे छोट बताईं।", f"{a} आ {c}")

def t3_sf0(a, b, c, dim, unit):
    """Multi-hop — ask which of A and C is less."""
    return (f"{a} के {dim} {b} से जादा बा। {b} के {dim} {c} से जादा बा। "
            f"{a} आ {c} में {dim} में कम कौन बा?", c)

def t3_sf1(a, b, c, dim, unit):
    """Multi-hop — ask which of A and C is more."""
    return (f"{a} के {dim} {b} से जादा बा। {b} के {dim} {c} से जादा बा। "
            f"{a} आ {c} में {dim} में जादा कौन बा?", a)

def t3_sf2(a, b, c, dim, unit):
    """Multi-hop — discriminative yes/no; ~50% हाँ, ~50% ना."""
    if random.random() < 0.5:
        # A > B > C, so A > C → "हाँ"
        return (f"{a} के {dim}, {b} से जादे बा। {b} के {dim}, {c} से जादे बा। "
                f"का {a} के {dim} {c} से जादा बा?", "हाँ")
    else:
        # A > B > C, so C > A is false → "ना"
        return (f"{a} के {dim}, {b} से जादे बा। {b} के {dim}, {c} से जादे बा। "
                f"का {c} के {dim} {a} से जादा बा?", "ना")

def t3_sf3(a, b, c, dim, unit):
    """Multi-hop — held-out: explicit chain reasoning question."""
    return (f"{a}, {b} से {dim} में बड़ बा। {b}, {c} से {dim} में बड़ बा। "
            f"त {c} आ {a} में से {dim} में सबसे छोट कौन बा?", c)

# Surface form sets: SF 0,1,2 are train-visible; SF 3 is held out
SF_TRAIN = {0: (t1_sf0, t2_sf0, t3_sf0),
            1: (t1_sf1, t2_sf1, t3_sf1),
            2: (t1_sf2, t2_sf2, t3_sf2)}
SF_HELD  = {3: (t1_sf3, t2_sf3, t3_sf3)}

def generate(entity_pool, n, sf_ids=(0, 1, 2)):
    examples = []
    for _ in range(n):
        dim, unit, _, _ = random.choice(DIMENSIONS)
        tid = random.randint(0, 2)  # template class 0, 1, or 2
        sf  = random.choice(sf_ids)
        sf_fns = {**SF_TRAIN, **SF_HELD}
        fn = sf_fns[sf][tid]
        if tid == 0:
            a, b = random.sample(entity_pool, 2)
            va, vb = random.randint(10, 100), random.randint(10, 100)
            while va == vb:
                vb = random.randint(10, 100)
            q, ans = fn(a, b, dim, unit, va, vb)
        else:
            a, b, c = random.sample(entity_pool, 3)
            q, ans = fn(a, b, c, dim, unit)
        examples.append({"input": q, "output": ans, "template_id": tid, "surface_form": sf})
    return examples

out_dir = Path("bhojpuri/data/reasoning")
out_dir.mkdir(parents=True, exist_ok=True)

splits = {
    "train":               (POOL_TRAIN,    15000, [0, 1, 2]),
    "val":                 (POOL_TRAIN,    200,  [0, 1, 2]),
    "test_seen":           (POOL_TRAIN,    200,  [0, 1, 2]),
    "test_unseen_ent":     (POOL_TEST_ENT, 200,  [0, 1, 2]),
    "test_unseen_wording": (POOL_TRAIN,    200,  [3]),
}

for split, (pool, n, sf_ids) in splits.items():
    exs = generate(pool, n, sf_ids)
    with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for ex in exs:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{split}: {len(exs)} examples  → {out_dir}/{split}.jsonl")

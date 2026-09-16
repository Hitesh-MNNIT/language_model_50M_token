import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")
import json, random
from pathlib import Path

random.seed(42)

# Three entity pools — POOL_TRAIN and POOL_TEST_ENT are completely disjoint
POOL_TRAIN = [
    "राम", "श्याम", "मोहन", "सोहन", "रवि", "अरुण", "विकास", "सुरेश",
    "कमल", "गोपाल", "रमेश", "महेश", "दिनेश", "नरेश", "उमेश", "जगदीश",
    "प्रकाश", "सुभाष", "मुकेश", "राकेश", "अजय", "विजय", "संजय", "अभय",
    "प्रिया", "रिया", "नीता", "सीता", "गीता", "ललिता", "ममता", "सविता",
    "आम", "सेब", "केला", "अंगूर", "संतरा", "अमरूद", "पपीता", "नाशपाती",
    "कुर्सी", "मेज", "किताब", "थैला", "बोतल", "डिब्बा", "घड़ी", "कलम",
    "बिल्ली", "कुत्ता", "हाथी", "घोड़ा", "गाय", "भैंस", "बकरी", "खरगोश",
    "नदी", "पहाड़", "मैदान", "शहर", "गांव", "बाजार", "स्कूल", "अस्पताल",
    "लाल", "नीला", "हरा", "पीला", "सफेद", "काला", "गुलाबी", "नारंगी",
    "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार", "जनवरी",
]
POOL_TEST_ENT = [
    "अनिल", "सुनील", "पवन", "भवन",
    "लीची", "इमली", "जामुन", "अमचूर",
    "तितली", "मक्खी", "मछली", "कबूतर",
    "स्टेशन", "बंदरगाह", "हवाई अड्डा", "मंदिर",
    "फरवरी", "मार्च", "अप्रैल", "मई",
]

# Dimension vocab: (dim_name, unit, comparative_more, comparative_less)
DIMENSIONS = [
    ("उम्र",    "साल",         "अधिक", "कम"),
    ("ऊंचाई",  "सेंटीमीटर",   "अधिक", "कम"),
    ("कीमत",   "रुपये",        "अधिक", "कम"),
    ("वजन",    "किलो",         "अधिक", "कम"),
    ("गति",    "किमी/घंटा",    "अधिक", "कम"),
]

# ---------- Template functions — 3 classes × 4 surface forms each ----------

def t1_sf0(a, b, dim, unit, va, vb):
    """Pairwise — direct statement, ask who is more."""
    winner = a if va > vb else b
    return (f"{a} की {dim} {va} {unit} है। {b} की {dim} {vb} {unit} है। "
            f"किसकी {dim} अधिक है?", winner)

def t1_sf1(a, b, dim, unit, va, vb):
    """Pairwise — combined statement."""
    winner = a if va > vb else b
    return (f"{a} की {dim} {va} {unit} और {b} की {dim} {vb} {unit} है। "
            f"इनमें से {dim} में कौन बड़ा है?", winner)

def t1_sf2(a, b, dim, unit, va, vb):
    """Pairwise — conditional phrasing."""
    winner = a if va > vb else b
    return (f"यदि {a} की {dim} {va} {unit} है और {b} की {dim} {vb} {unit} है, "
            f"तो {dim} में कौन आगे है?", winner)

def t1_sf3(a, b, dim, unit, va, vb):
    """Pairwise — held-out wording: ask who is LESS."""
    loser = b if va > vb else a
    return (f"{a} की {dim} {b} से {abs(va-vb)} {unit} अधिक है, {a} की {dim} {va} {unit} है। "
            f"{dim} में छोटा कौन है?", loser)

def t2_sf0(a, b, c, dim, unit):
    """Chain — ask smallest."""
    return (f"{a} का {dim} {b} से अधिक है। {b} का {dim} {c} से अधिक है। "
            f"सबसे कम {dim} किसका है?", c)

def t2_sf1(a, b, c, dim, unit):
    """Chain — ask largest."""
    return (f"{a} का {dim} {b} से अधिक है। {b} का {dim} {c} से अधिक है। "
            f"सबसे अधिक {dim} किसका है?", a)

def t2_sf2(a, b, c, dim, unit):
    """Chain — different ordering words."""
    return (f"{a} का {dim}, {b} के {dim} से ज़्यादा है। "
            f"{b} का {dim}, {c} के {dim} से ज़्यादा है। "
            f"न्यूनतम {dim} किसका है?", c)

def t2_sf3(a, b, c, dim, unit):
    """Chain — held-out: B is middle, ask who is between the extremes."""
    return (f"{a} का {dim} {b} से बड़ा है और {b} का {dim} {c} से बड़ा है। "
            f"सबसे बड़ा और सबसे छोटा बताइए।", f"{a} और {c}")

def t3_sf0(a, b, c, dim, unit):
    """Multi-hop — ask which of A and C is less."""
    return (f"{a} का {dim} {b} से अधिक है। {b} का {dim} {c} से अधिक है। "
            f"{a} और {c} में {dim} में कौन कम है?", c)

def t3_sf1(a, b, c, dim, unit):
    """Multi-hop — ask which of A and C is more."""
    return (f"{a} का {dim} {b} से अधिक है। {b} का {dim} {c} से अधिक है। "
            f"{a} और {c} में {dim} में कौन अधिक है?", a)

def t3_sf2(a, b, c, dim, unit):
    """Multi-hop — chaining phrased differently; ~50% yes, ~50% no."""
    if random.random() < 0.5:
        # A > B > C, so A > C → "हाँ"
        return (f"{a} का {dim}, {b} से ज़्यादा है। {b} का {dim}, {c} से ज़्यादा है। "
                f"क्या {a} का {dim} {c} से अधिक है?", "हाँ")
    else:
        # A > B > C, so C > A is false → "नहीं"
        return (f"{a} का {dim}, {b} से ज़्यादा है। {b} का {dim}, {c} से ज़्यादा है। "
                f"क्या {c} का {dim} {a} से अधिक है?", "नहीं")

def t3_sf3(a, b, c, dim, unit):
    """Multi-hop — held-out: explicit chain reasoning question."""
    return (f"{a}, {b} से {dim} में बड़ा है। {b}, {c} से {dim} में बड़ा है। "
            f"तो {c} और {a} में से {dim} में सबसे छोटा कौन है?", c)

# Surface form sets: SF 0,1,2 are train-visible; SF 3 is held out
SF_TRAIN = {0: (t1_sf0, t2_sf0, t3_sf0),
            1: (t1_sf1, t2_sf1, t3_sf1),
            2: (t1_sf2, t2_sf2, t3_sf2)}
SF_HELD  = {3: (t1_sf3, t2_sf3, t3_sf3)}

def generate(entity_pool, n, sf_ids=(0, 1, 2)):
    examples = []
    for _ in range(n):
        dim, unit, _, _ = random.choice(DIMENSIONS)
        tid = random.randint(0, 2)  # template class 0,1,2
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

out_dir = Path("hindi/data/reasoning")
out_dir.mkdir(parents=True, exist_ok=True)

splits = {
    "train":              (POOL_TRAIN,    15000, [0, 1, 2]),
    "val":                (POOL_TRAIN,    300,  [0, 1, 2]),
    "test_seen":          (POOL_TRAIN,    300,  [0, 1, 2]),
    "test_unseen_ent":    (POOL_TEST_ENT, 300,  [0, 1, 2]),
    "test_unseen_wording":(POOL_TRAIN,    300,  [3]),
}

for split, (pool, n, sf_ids) in splits.items():
    exs = generate(pool, n, sf_ids)
    with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for ex in exs:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{split}: {len(exs)} examples  → {out_dir}/{split}.jsonl")

"""Named config sets. Each returns {config_id: cfg dict}; "base" = {} (no intervention)."""


def map1(L):
    c = {"base": {}, "noop": {"loops": [(10, 10, 1)]}}
    for l in range(L):
        c[f"loop{l}"] = {"loops": [(l, l, 2)]}
        c[f"skip{l}"] = {"skip": [l]}
    for s in range(0, L - 3, 2):
        c[f"span{s}-{s+3}"] = {"loops": [(s, s + 3, 2)]}
    for s in range(4, L - 6, 4):
        for k in (3, 6):
            c[f"rev{s}k{k}"] = {"revisit": (s, k)}
    return c


def smoke(L):
    return {"base": {}, "loop10": {"loops": [(10, 10, 2)]}, "skip10": {"skip": [10]},
            "span8-11": {"loops": [(8, 11, 2)]}, "rev8k6": {"revisit": (8, 6)},
            "loop10_last": {"loops": [(10, 10, 2)], "pos": "last"}, "heads": {"heads": {10: [0, 1]}}}


def map2(L):
    """Sub-layer loops, damping, position-restricted loops, iso-depth skip+loop."""
    c = {"base": {}}
    for l in range(L):
        c[f"aloop{l}"] = {"loops": [(l, l, 2)], "part": "attn"}
        c[f"mloop{l}"] = {"loops": [(l, l, 2)], "part": "mlp"}
    for s in range(4, L - 3, 4):
        c[f"aspan{s}-{s+3}"] = {"loops": [(s, s + 3, 2)], "part": "attn"}
        c[f"span{s}-{s+3}_a05"] = {"loops": [(s, s + 3, 2)], "alpha": 0.5}
        c[f"span{s}-{s+3}_r3a05"] = {"loops": [(s, s + 3, 3)], "alpha": 0.5}
        for pos in ("last", "image", "text"):
            c[f"span{s}-{s+3}_{pos}"] = {"loops": [(s, s + 3, 2)], "pos": pos}
    # iso-depth: skip k late layers, loop k mid layers
    for k in (1, 2, 4):
        late = list(range(L - 1 - k, L - 1))
        for s in (8, 12, 16):
            c[f"iso_k{k}_s{s}"] = {"skip": late, "loops": [(s, s + k - 1, 2)]}
    return c


def focus1(L):
    c = {"base": {}, "skip27": {"skip": [L - 1]}}
    for r in (2, 3, 4):
        c[f"loop1_r{r}"] = {"loops": [(1, 1, r)]}
    c["loop0_r2"] = {"loops": [(0, 0, 2)]}
    c["loop2_r2"] = {"loops": [(2, 2, 2)]}
    c["span0-1"] = {"loops": [(0, 1, 2)]}
    c["span1-2"] = {"loops": [(1, 2, 2)]}
    for pos in ("image", "text", "last"):
        c[f"loop1_{pos}"] = {"loops": [(1, 1, 2)], "pos": pos}
    c["loop1_a05"] = {"loops": [(1, 1, 2)], "alpha": 0.5}
    c["loop1_attn"] = {"loops": [(1, 1, 2)], "part": "attn"}
    c["loop1_mlp"] = {"loops": [(1, 1, 2)], "part": "mlp"}
    c["loop17"] = {"loops": [(17, 17, 2)]}
    c["loop1+17"] = {"loops": [(1, 1, 2), (17, 17, 2)]}
    c["loop1+skip27"] = {"loops": [(1, 1, 2)], "skip": [L - 1]}
    c["skip24"] = {"skip": [24]}
    return c


def focus2(L):
    """Hide override heads (from probe), early exit, loop late layers with override heads hidden in the loop."""
    import json, os
    H = json.load(open(os.environ.get("HEADS", "/home/h2r/dai/playground/loop/res/probe_q7_vqarad_heads.json")))
    ov = [(l, h) for l, h, v in H["override_heads"]]

    def hd(n):
        d = {}
        for l, h in ov[:n]:
            d.setdefault(l, []).append(h)
        return d
    c = {"base": {}}
    for n in (1, 2, 4, 8, 16):
        c[f"hide{n}"] = {"heads": hd(n)}
    for k in (22, 23, 24, 25, 26, 27):
        c[f"exit{k}"] = {"skip": list(range(k, L))}
    for n in (2, 4, 8):
        c[f"loop26-27_hide{n}"] = {"loops": [(L - 2, L - 1, 2)], "loop_heads": hd(n)}
        c[f"loop22-27_hide{n}"] = {"loops": [(22, L - 1, 2)], "loop_heads": hd(n)}
        c[f"loop1+hide{n}"] = {"loops": [(1, 1, 2)], "heads": hd(n)}
    c["loop26-27"] = {"loops": [(L - 2, L - 1, 2)]}
    c["loop22-27"] = {"loops": [(22, L - 1, 2)]}
    c["loop19"] = {"loops": [(19, 19, 2)]}
    c["loop19_image"] = {"loops": [(19, 19, 2)], "pos": "image"}
    c["loop1"] = {"loops": [(1, 1, 2)]}
    return c


def focus3(L):
    """Controls and variants for the text-token early loop."""
    c = {"base": {}}
    for l in range(0, 8):
        c[f"loop{l}_text"] = {"loops": [(l, l, 2)], "pos": "text"}
    c["span1-2_text"] = {"loops": [(1, 2, 2)], "pos": "text"}
    c["loop1_text_rand"] = {"loops": [(1, 1, 2)], "pos": "text", "randdir": True}
    c["loop1_text_rand1"] = {"loops": [(1, 1, 2)], "pos": "text", "randdir": True, "seed": 1}
    c["loop1_rand"] = {"loops": [(1, 1, 2)], "randdir": True}
    for sd in (0.5, 1.5, 2.0):
        c[f"loop1_text_x{sd}"] = {"loops": [(1, 1, 2)], "pos": "text", "scale_delta": sd}
    c["mloop18_text"] = {"loops": [(18, 18, 2)], "part": "mlp", "pos": "text"}
    c["mloop18"] = {"loops": [(18, 18, 2)], "part": "mlp"}
    c["loop1_text+mloop18"] = {"loops": [(1, 1, 2), (18, 18, 2)], "pos": "text"}
    c["loop1_text+skip27"] = {"loops": [(1, 1, 2)], "pos": "text", "skip": [L - 1]}
    return c


def focus4(L):
    """Combine the three working levers: early text loop (L1), hide override heads, early exit."""
    import json, os
    H = json.load(open(os.environ.get("HEADS", "/home/h2r/dai/playground/loop/res/probe_q7_vqarad_heads.json")))
    hd = {}
    for l, h, v in H["override_heads"][:8]:
        hd.setdefault(l, []).append(h)
    c = {"base": {}}
    t = {"loops": [(1, 1, 2)], "pos": "text"}
    c["loop1_text"] = dict(t)
    c["exit26"] = {"skip": [L - 2, L - 1]}
    c["hide8"] = {"heads": hd}
    c["lt+exit26"] = dict(t, skip=[L - 2, L - 1])
    c["lt+hide8"] = dict(t, heads=hd)
    c["lt+hide8+exit26"] = dict(t, heads=hd, skip=[L - 2, L - 1])
    c["loop1+hide8"] = {"loops": [(1, 1, 2)], "heads": hd}
    c["loop1+exit26"] = {"loops": [(1, 1, 2)], "skip": [L - 2, L - 1]}
    return c


def focus5(L):
    """Random-direction control with many seeds vs real loop (text positions, layer 1)."""
    c = {"base": {}, "loop1_text": {"loops": [(1, 1, 2)], "pos": "text"}}
    for s in range(2, 8):
        c[f"loop1_text_rand{s}"] = {"loops": [(1, 1, 2)], "pos": "text", "randdir": True, "seed": s}
    c["span1-2_text"] = {"loops": [(1, 2, 2)], "pos": "text"}
    c["span1-2_text+exit26"] = {"loops": [(1, 2, 2)], "pos": "text", "skip": [L - 2, L - 1]}
    return c


def focus6(L):
    """Ingredients for the offline lens-disagreement gate (base vs early-exit readout -> loop)."""
    import json, os
    H = json.load(open(os.environ.get("HEADS", "/home/h2r/dai/playground/loop/res/probe_q7_vqarad_heads.json")))
    hd = {}
    for l, h, v in H["override_heads"][:8]:
        hd.setdefault(l, []).append(h)
    c = {"base": {}}
    for k in (20, 22, 23, 24, 25, 26):
        c[f"exit{k}"] = {"skip": list(range(k, L))}
    c["loop1"] = {"loops": [(1, 1, 2)]}
    c["loop1_text"] = {"loops": [(1, 1, 2)], "pos": "text"}
    c["lt+hide8"] = {"loops": [(1, 1, 2)], "pos": "text", "heads": hd}
    c["loop1+hide8"] = {"loops": [(1, 1, 2)], "heads": hd}
    c["span1-2_text"] = {"loops": [(1, 2, 2)], "pos": "text"}
    return c


def focus7(L):
    """Model-agnostic transfer set (LLaVA): text-only early loops, dev-picked loops, exits for the gate."""
    c = {"base": {}}
    for l in range(0, 5):
        c[f"loop{l}_text"] = {"loops": [(l, l, 2)], "pos": "text"}
    c["span0-1_text"] = {"loops": [(0, 1, 2)], "pos": "text"}
    c["span1-2_text"] = {"loops": [(1, 2, 2)], "pos": "text"}
    c["loop3"] = {"loops": [(3, 3, 2)]}
    c["loop0"] = {"loops": [(0, 0, 2)]}
    c["skip26"] = {"skip": [26]}
    for k in (L - 12, L - 8, L - 6, L - 4, L - 2):
        c[f"exit{k}"] = {"skip": list(range(k, L))}
    return c

DROPPED = ("!!pagebreak", "*I", "*F:", "!LO")       # lines the tokenizer removes from the ground truth
def canon(t):
    out = []
    for l in t.split("\n"):
        l = l.replace("X", "")                       # 'X' note markers exist only in the raw ground-truth files
        if any(s in l for s in DROPPED): continue
        out.append(l)
    while out and out[-1].strip() == "": out.pop()   # trailing newline differs between pipelines
    if out and out[-1].startswith("*-"): out[-1] = "*-\t*-"   # tokenizer writes the last line as '*-<tab>*b:none'
    return "\n".join(out)

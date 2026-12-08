import pandas as pd, sys
d = pd.read_csv(sys.argv[1])
d = d.sort_values("script_ser", ascending=False)
print(d[["page_name", "script_ser", "script_cer", "script_chord_ser"]].head(8).to_string(index=False))
print("pages with SER over 100:", int((d.script_ser > 100).sum()), "of", len(d), "| mean SER all pages %.2f | without pages over 100: %.2f" % (d.script_ser.mean(), d.script_ser[d.script_ser <= 100].mean()))

# -*- coding: utf-8 -*-
import json, io
nb=json.load(io.open("E4_Base_exp3.ipynb",encoding="utf-8"))
new_line="    xl = ['0\n(frozen)' if str(n) == '0' else str(n) for n in E4_UNFROZEN_LIST]\n"
hit=False
for c in nb["cells"]:
    if c["cell_type"]!="code": continue
    src=c["source"]
    for i,ln in enumerate(src):
        if "xl =" in ln and "ANIL" in ln and "E4_UNFROZEN_LIST" in ln:
            src[i]=new_line; hit=True
print("replaced:",hit)
if hit:
    json.dump(nb, io.open("E4_Base_exp3.ipynb","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    for ci,c in enumerate(nb["cells"]):
        if c["cell_type"]=="code": compile("".join(c["source"]),f"c{ci}","exec")
    # verify
    nb2=json.load(io.open("E4_Base_exp3.ipynb",encoding="utf-8"))
    for c in nb2["cells"]:
        for ln in (c["source"] if c["cell_type"]=="code" else []):
            if "xl =" in ln and "frozen" in ln: print("now:",repr(ln))

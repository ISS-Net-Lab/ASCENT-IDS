# -*- coding: utf-8 -*-
import json, io
nb=json.load(io.open("E4_Base_exp3.ipynb",encoding="utf-8"))
old="['ANIL\n(0)' if str(n) == '0' else ('all\n(MAML)' if str(n) == 'all' else str(n)) for n in E4_UNFROZEN_LIST]"
new="['0\n(frozen)' if str(n) == '0' else str(n) for n in E4_UNFROZEN_LIST]"
hit=False
for ci,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    s="".join(c["source"])
    if old in s:
        nb["cells"][ci]["source"]=s.replace(old,new,1).splitlines(keepends=True); hit=True; break
print("xl fixed in notebook:",hit)
if hit:
    json.dump(nb, io.open("E4_Base_exp3.ipynb","w",encoding="utf-8"), ensure_ascii=False, indent=1)
    for ci,c in enumerate(nb["cells"]):
        if c["cell_type"]=="code": compile("".join(c["source"]),f"c{ci}","exec")
    print("compiles OK")

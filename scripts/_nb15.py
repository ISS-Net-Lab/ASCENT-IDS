# -*- coding: utf-8 -*-
import json,io,re
nb=json.load(io.open('Base_exp1.ipynb',encoding='utf-8'))
allsrc='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
m=re.search(r'(def load_nb15\(.*?)(?=\ndef )', allsrc, re.S)
print("===== load_nb15 =====")
print(m.group(1)[:1200] if m else "NOT FOUND")
print("\n===== where NB15 is used in exp1 (load_nb15 calls, 3-domain wiring) =====")
for mm in re.finditer(r'[^\n]*(load_nb15|X_nb|y_nb|nb15|third|NB_|_to_NB|NB_to)[^\n]*', allsrc):
    s=mm.group(0).strip()
    if 'load_nb15(' in s or 'X_nb' in s or '_to_NB' in s or 'NB_to' in s: print("  ",s[:100])

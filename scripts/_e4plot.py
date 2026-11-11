# -*- coding: utf-8 -*-
import json,io,re
nb=json.load(io.open('E4_Base_exp3.ipynb',encoding='utf-8'))
allsrc='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
# find plotting region
i=allsrc.find('errorbar')
print('=== plotting context (around first errorbar) ===')
print(allsrc[max(0,i-500):i+900])
print('\n=== to_csv / savefig lines ===')
for m in re.finditer(r'[^\n]*(to_csv|savefig)[^\n]*', allsrc):
    print('  ',m.group(0).strip()[:110])

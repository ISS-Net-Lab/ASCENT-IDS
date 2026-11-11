# -*- coding: utf-8 -*-
import json, ast

nb = json.load(open('E11b_base_retention_exp3.ipynb', encoding='utf-8'))

OLD = ("    res['base_f1_before'] = _base_f1_before\n"
       "    res['meta_classes'] = list(meta_classes)\n"
       "    res['novel_classes'] = list(novel_eval_classes)\n"
       "    return res")
NEW = ("    res['base_f1_before'] = _base_f1_before\n"
       "    res['meta_classes'] = list(meta_classes)\n"
       "    res['novel_classes'] = list(novel_eval_classes)\n"
       "    res['before_ytrue'] = np.asarray(_before_res['y_true'])\n"
       "    res['before_preds'] = np.asarray(_before_res['preds'])\n"
       "    res['before_classes'] = list(_before_res['class_order'])\n"
       "    return res")

ret = open('E11B_CELL.py', encoding='utf-8').read()
a = b = 0
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    if OLD in s:
        s = s.replace(OLD, NEW); a += 1
    if 'def main_retention' in s:
        s = ret; b += 1
    c['source'] = [s]
json.dump(nb, open('E11b_base_retention_exp3.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

lines = []
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    for l in ''.join(c['source']).split('\n'):
        lines.append('' if l.strip().startswith(('!', '%')) else l)
    lines.append('')
open('E11b_base_retention_exp3.py', 'w', encoding='utf-8').write('\n'.join(lines))
ast.parse(open('E11b_base_retention_exp3.py', encoding='utf-8').read())

allsrc = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
print('injection patched:', a, '| main replaced:', b, '| AST OK')
print('before arrays stashed:', "res['before_ytrue']" in allsrc)
print('per-class save present:', 'metrics_BaseRetention_perclass' in allsrc)

# -*- coding: utf-8 -*-
import copy, re
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.oxml.ns import qn

PATH = "C:/Users/yoizz/Downloads/Progress_clean_paper.pptx"
p = Presentation(PATH)

def set_cell(cell, text):
    para = cell.text_frame.paragraphs[0]
    if para.runs:
        para.runs[0].text = text
        for r in para.runs[1:]:
            r.text = ""
    else:
        para.add_run().text = text

# ---- 1. E2 caption: add CEC note (both slides) ----
for idx in (18, 19):
    for sh in p.slides[idx].shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("Same setup"):
            tf = sh.text_frame
            para = tf.add_paragraph()
            run = para.add_run()
            run.text = ("CEC (FSCIL SOTA, Zhang '21): graph-attention prototype evolution on the same frozen "
                        "encoder — a real competitor (macro 0.70), yet still ~0.18 below ANIL.")
            run.font.size = Pt(13)
            break
print("1: CEC note added to E2 captions")

# ---- 2. Completed table: add CEC, update multi-session, add E10 row ----
s35 = p.slides[35]
tbl_sh = next(sh for sh in s35.shapes if sh.has_table)
t = tbl_sh.table
set_cell(t.cell(2, 1), "MAML, RFS, EWC, LwF, Fine-tune, ProtoNet/iCaRL, CEC")
set_cell(t.cell(8, 1), "incremental (7 & 9 sessions); forgetting curve + Avg-Forgetting (C1/C2)")
# clone last row, append E10
tblx = t._tbl
trs = tblx.findall(qn("a:tr"))
new_tr = copy.deepcopy(trs[-1])
trs[-1].addnext(new_tr)
t2 = tbl_sh.table
last = len(t2.rows) - 1
set_cell(t2.cell(last, 0), "E10  Replay-budget")
set_cell(t2.cell(last, 1), "μ/σ replay budget sweep; retention vs budget (C2)")
set_cell(t2.cell(last, 2), "done")
# shrink rows to fit
for r in t2.rows:
    r.height = Emu(300000)
print("2: completed table updated (+CEC, +E10, multi-session note)")

# ---- 3. Next slide: 1,2,3 done -> rewrite ----
for sh in p.slides[36].shapes:
    if sh.has_text_frame and sh.text_frame.text.strip().startswith("1."):
        lines = [
            "1.  Formal paper write-up: method + all results (E1–E10, 3 domains, both directions).",
            "2.  Optional: more cross-domain triples / additional datasets to widen the evaluation.",
            "",
            "Done since last report:  CEC FSCIL SOTA baseline (macro 0.70 vs ANIL 0.88 — a real competitor, "
            "not a collapsing one);  multi-session extended to 7 & 9 sessions + Average-Forgetting metric "
            "(base 0.088 / 0.191);  replay-budget ablation E10 (retention saturates by ~96, C2).",
        ]
        tf = sh.text_frame; tf.clear()
        for k, ln in enumerate(lines):
            para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            run = para.add_run(); run.text = ln; run.font.size = Pt(20)
        break
print("3: Next slide updated (1,2,3 done)")

# ---- renumber footers ----
total = len(p.slides)
for i, s in enumerate(p.slides):
    for sh in s.shapes:
        if sh.has_text_frame and re.match(r"^\s*\d+\s*/\s*\d+\s*$", sh.text_frame.text.strip()):
            para = sh.text_frame.paragraphs[0]
            if para.runs:
                para.runs[0].text = "%d / %d" % (i + 1, total)
                for extra in para.runs[1:]:
                    extra.text = ""

p.save(PATH)
print("SAVED — %d slides" % total)

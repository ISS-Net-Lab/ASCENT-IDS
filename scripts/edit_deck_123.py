# -*- coding: utf-8 -*-
import copy, re, struct
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.oxml.ns import qn

PATH = "C:/Users/yoizz/Downloads/Progress_clean_paper.pptx"
p = Presentation(PATH)

def png_size(fp):
    with open(fp, "rb") as f:
        f.read(16); return struct.unpack(">II", f.read(8))

def set_cell(cell, text):
    para = cell.text_frame.paragraphs[0]
    if para.runs:
        para.runs[0].text = text
        for r in para.runs[1:]:
            r.text = ""
    else:
        para.add_run().text = text

def get_table(slide):
    for sh in slide.shapes:
        if sh.has_table:
            return sh.table

# ============ A. slide 17: multi-session forgetting curve + text ============
s17 = p.slides[17]
for sh in s17.shapes:
    if sh.shape_type == 13:
        part = sh.part.related_part(sh._element.blipFill.blip.rEmbed)
        part._blob = open("chart_forgetting_curve.png", "rb").read()
    if sh.has_text_frame and sh.text_frame.text.startswith("Novel classes added"):
        r = sh.text_frame.paragraphs[0].runs[0]
        r.text = ("Novel classes added 1 per session (K=10; 7 & 9 incremental sessions); all seen classes "
                  "evaluated after each. base-F1 (retention) barely declines — Average Forgetting of base "
                  "attacks is only 0.088 (CIC→ToN) / 0.191 (ToN→CIC). Macro drops more as the novel set "
                  "grows and hardens — strong C1 / C2 anti-forgetting evidence.")
        for extra in sh.text_frame.paragraphs[0].runs[1:]:
            extra.text = ""
print("A: slide 17 forgetting curve + text updated")

# ============ B. E2 slides 18,19: insert CEC row after ProtoNet (row 2) ============
CEC = {18: ["CEC  (FSCIL SOTA)", "0.796", "0.580", "0.702"],
       19: ["CEC  (FSCIL SOTA)", "0.583", "0.739", "0.671"]}
for idx, vals in CEC.items():
    t = get_table(p.slides[idx])
    tbl = t._tbl
    trs = tbl.findall(qn("a:tr"))
    new_tr = copy.deepcopy(trs[2])   # clone ProtoNet row (neutral baseline formatting)
    trs[2].addnext(new_tr)
    t2 = get_table(p.slides[idx])    # re-read; new row is index 3
    for c, v in enumerate(vals):
        set_cell(t2.cell(3, c), v)
print("B: CEC row added to E2 (both directions)")

# ============ C. new slide: E10 replay-budget (clone slide 17 template) ============
def clone_after(template_idx, after_idx):
    src = p.slides[template_idx]
    new = p.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)
    for shp in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(shp._element))
    lst = p.slides._sldIdLst
    nid = list(lst)[-1]
    lst.remove(nid); lst.insert(after_idx + 1, nid)
    return new

new = clone_after(17, 21)   # place after E3 ToN->CIC (slide 21)
# retitle
for sh in new.shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("E6 — Multi-session"):
        sh.text_frame.paragraphs[0].runs[0].text = "E10 — Replay-budget ablation (C2)"
        for extra in sh.text_frame.paragraphs[0].runs[1:]:
            extra.text = ""
    if sh.has_text_frame and sh.text_frame.text.startswith("Novel classes added"):
        r = sh.text_frame.paragraphs[0].runs[0]
        r.text = ("Sweeping the μ/σ replay budget (synthetic features per old class), K=10 fixed. "
                  "base-F1 (retention) rises with budget and saturates by ~64–96; novel-F1 is unaffected. "
                  "budget = 0 is exactly Fine-tune (base-F1 → 0, collapse). Our default (96) is near-optimal — "
                  "a small, source-data-free replay bank recovers almost all retention (C2).")
        for extra in sh.text_frame.paragraphs[0].runs[1:]:
            extra.text = ""
# swap picture: remove cloned pic (shares part with slide 17), add fresh
for sh in list(new.shapes):
    if sh.shape_type == 13:
        L, T, W = sh.left, sh.top, sh.width
        sh._element.getparent().remove(sh._element)
        w_px, h_px = png_size("chart_replay_budget.png")
        H = int(W * h_px / w_px)
        new.shapes.add_picture("chart_replay_budget.png", L, T, width=W, height=H)
        break
print("C: E10 replay-budget slide added after E3")

# ============ renumber footers ============
total = len(p.slides)
for i, s in enumerate(p.slides):
    for sh in s.shapes:
        if sh.has_text_frame and re.match(r"^\s*\d+\s*/\s*\d+\s*$", sh.text_frame.text.strip()):
            para = sh.text_frame.paragraphs[0]
            if para.runs:
                para.runs[0].text = "%d / %d" % (i + 1, total)
                for extra in para.runs[1:]:
                    extra.text = ""
print("renumbered footers -> / %d (%d slides)" % (total, total))

p.save(PATH)
print("SAVED")

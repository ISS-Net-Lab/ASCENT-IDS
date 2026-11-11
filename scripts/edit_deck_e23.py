# -*- coding: utf-8 -*-
import copy, re
import pandas as pd
from pptx import Presentation

PATH = "C:/Users/yoizz/Downloads/Progress_clean_paper.pptx"
prs = Presentation(PATH)
MINUS = "\u2212"

def per_dir(csv):
    d = pd.read_csv(csv)
    g = d.groupby("experiment")[["base_f1", "novel_f1", "macro_f1"]].mean()
    return {dr: (g.loc[dr, "base_f1"], g.loc[dr, "novel_f1"], g.loc[dr, "macro_f1"])
            for dr in ["CIC_to_TON", "TON_to_CIC"]}

E2_SRC = [("per_seed_BASE_Exp3.csv"), "per_seed_ProtoNet-iCaRL_Exp3.csv",
          "per_seed_EWC_Exp3.csv", "per_seed_LwF_Exp3.csv", "per_seed_FineTune_Exp3.csv"]
E3_SRC = ["per_seed_BASE_Exp3.csv", "per_seed_FineTune_Exp3.csv",
          "per_seed_Abl-noCosine_Exp3.csv", "per_seed_Abl-noMerge_Exp3.csv"]
full = per_dir("per_seed_BASE_Exp3.csv")

def e2_rows(direction):
    return [[f"{b:.3f}", f"{n:.3f}", f"{m:.3f}"]
            for f in E2_SRC for (b, n, m) in [per_dir(f)[direction]]]

def e3_rows(direction):
    out = []
    for i, f in enumerate(E3_SRC):
        b, n, m = per_dir(f)[direction]
        if i == 0:
            dt = "\u2014"
        else:
            dt = f"{MINUS}{abs(m - full[direction][2]):.3f}"
        out.append([f"{b:.3f}", f"{n:.3f}", f"{m:.3f}", dt])
    return out

# ---- helpers ----
def clone(template_idx, insert_after_idx):
    src = prs.slides[template_idx]
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)
    for shp in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(shp._element))
    lst = prs.slides._sldIdLst
    nid = list(lst)[-1]
    lst.remove(nid); lst.insert(insert_after_idx + 1, nid)
    return new

def get_table(slide):
    for sh in slide.shapes:
        if sh.has_table:
            return sh.table

def set_cell(cell, text):
    para = cell.text_frame.paragraphs[0]
    if para.runs:
        para.runs[0].text = text
        for r in para.runs[1:]:
            r.text = ""
    else:
        para.add_run().text = text

def refill(table, rows, cols):
    for ri, vals in enumerate(rows, start=1):
        for k, ci in enumerate(cols):
            set_cell(table.cell(ri, ci), vals[k])

def set_title(slide, marker, new_text):
    for sh in slide.shapes:
        if sh.has_text_frame and marker in sh.text_frame.text:
            sh.text_frame.paragraphs[0].runs[0].text = new_text
            return

def find_idx(marker):
    for i, s in enumerate(prs.slides):
        for sh in s.shapes:
            if sh.has_text_frame and marker in sh.text_frame.text:
                return i

# ================= E2 =================
i_e2 = find_idx("Anti-forgetting baselines")
e2_ton = clone(i_e2, i_e2)               # new slide right after -> ToN->CIC
# original -> CIC->ToN
refill(get_table(prs.slides[i_e2]), e2_rows("CIC_to_TON"), [1, 2, 3])
set_title(prs.slides[i_e2], "Anti-forgetting baselines",
          "E2 \u2014 Anti-forgetting baselines (C2)  \u2014  CIC \u2192 ToN")
refill(get_table(e2_ton), e2_rows("TON_to_CIC"), [1, 2, 3])
set_title(e2_ton, "Anti-forgetting baselines",
          "E2 \u2014 Anti-forgetting baselines (C2)  \u2014  ToN \u2192 CIC")
print("E2 split done")

# ================= E3 =================
i_e3 = find_idx("Component ablation")
e3_ton = clone(i_e3, i_e3)
refill(get_table(prs.slides[i_e3]), e3_rows("CIC_to_TON"), [1, 2, 3, 4])
set_title(prs.slides[i_e3], "Component ablation",
          "E3 / E5 \u2014 Component ablation (C2 / C3 / C4)  \u2014  CIC \u2192 ToN")
refill(get_table(e3_ton), e3_rows("TON_to_CIC"), [1, 2, 3, 4])
set_title(e3_ton, "Component ablation",
          "E3 / E5 \u2014 Component ablation (C2 / C3 / C4)  \u2014  ToN \u2192 CIC")
print("E3 split done")

# ================= renumber footers =================
total = len(prs.slides)
n = 0
for i, s in enumerate(prs.slides):
    for sh in s.shapes:
        if sh.has_text_frame and re.match(r"^\s*\d+\s*/\s*\d+\s*$", sh.text_frame.text.strip()):
            para = sh.text_frame.paragraphs[0]
            if para.runs:
                para.runs[0].text = "%d / %d" % (i + 1, total)
                for extra in para.runs[1:]:
                    extra.text = ""
            n += 1
print("renumbered", n, "footers -> / %d (total %d slides)" % (total, total))

prs.save(PATH)
print("SAVED")

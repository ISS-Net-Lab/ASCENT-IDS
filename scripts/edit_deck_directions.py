# -*- coding: utf-8 -*-
import copy, re
import pandas as pd
from pptx import Presentation
from pptx.util import Pt
from pptx.oxml.ns import qn

PATH = "C:/Users/yoizz/Downloads/Progress_clean_paper.pptx"
prs = Presentation(PATH)

def fmt(v):
    v = float(v)
    if v >= 1e6: return f"{v/1e6:.2f}M"
    if v >= 1e3: return f"{v/1e3:.0f}K"
    return f"{v:.0f}"

# ---- data: per-direction main comparison ----
dd = pd.read_csv("full_metrics_by_direction.csv")
def rows_for(direction):
    out = []
    for _, r in dd[dd["direction"] == direction].iterrows():
        out.append([r["method"], f"{r['P']:.3f}", f"{r['R']:.3f}", f"{r['F1']:.3f}",
                    fmt(r["TP"]), fmt(r["FP"]), fmt(r["TN"])])
    return out
CIC = rows_for("CIC_to_TON")
TON = rows_for("TON_to_CIC")

# ---- data: NB15 3-domain both directions ----
nb = pd.read_csv("metrics_NB15-3dom_Exp.csv")
def nb_agg(exp):
    s = nb[nb["experiment"] == exp]
    ps = s.groupby("seed")[["precision", "recall", "f1"]].mean()
    return (ps["precision"].mean(), ps["recall"].mean(), ps["f1"].mean(),
            s["TP"].sum(), s["FP"].sum(), s["TN"].sum())
nb_rows = []
for exp, lab in [("CIC_ToN_to_NB15_proto_replay", "CIC \u2192 ToN \u2192 NB15  (ToN base, NB15 novel)"),
                 ("CIC_NB15_to_ToN_proto_replay", "CIC \u2192 NB15 \u2192 ToN  (NB15 base, ToN novel)")]:
    P, R, F, TP, FP, TN = nb_agg(exp)
    nb_rows.append([lab, f"{P:.3f}", f"{R:.3f}", f"{F:.3f}", fmt(TP), fmt(FP), fmt(TN)])

# ---- helpers ----
def clone(template_idx, insert_after_idx):
    src = prs.slides[template_idx]
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)
    for shp in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(shp._element))
    sldIdLst = prs.slides._sldIdLst
    nid = list(sldIdLst)[-1]     # newly added is last
    sldIdLst.remove(nid)
    sldIdLst.insert(insert_after_idx + 1, nid)
    return new                    # operate on the object directly

def get_table(slide):
    for sh in slide.shapes:
        if sh.has_table:
            return sh.table
    return None

def set_cell(cell, text):
    para = cell.text_frame.paragraphs[0]
    if para.runs:
        para.runs[0].text = text
        for r in para.runs[1:]:
            r.text = ""
    else:
        para.add_run().text = text

def set_title(slide, text):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("Full metrics"):
            sh.text_frame.paragraphs[0].runs[0].text = text
            return

def set_footnote(slide, text):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("Fine-tune ="):
            sh.text_frame.paragraphs[0].runs[0].text = text
            return
        if sh.has_text_frame and sh.text_frame.text.startswith("proto_replay"):
            sh.text_frame.paragraphs[0].runs[0].text = text
            return

def fill_data_rows(table, data):
    # data rows start at table row index 1
    for ri, rowvals in enumerate(data, start=1):
        for ci, val in enumerate(rowvals):
            set_cell(table.cell(ri, ci), val)

# ---- re-swap CM images (bigger-font versions) on slide 15 ----
newimg = {"/ppt/media/image1.png": "cm_anil_cic_to_ton_300dpi.png",
          "/ppt/media/image2.png": "cm_anil_ton_to_cic_300dpi.png"}
for sh in prs.slides[15].shapes:
    if sh.shape_type == 13:
        part = sh.part.related_part(sh._element.blipFill.blip.rEmbed)
        pn = str(part.partname)
        if pn in newimg:
            with open(newimg[pn], "rb") as f:
                part._blob = f.read()
            print("re-swapped", pn)

# find pooled Full-metrics slide index
POOL = None
for i, s in enumerate(prs.slides):
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("Full metrics"):
            POOL = i
    if POOL == i:
        break
print("pooled full-metrics slide index:", POOL)

# ================= 1. NB15 full-metrics slide (clone pooled TABLE, insert after slide 26) =================
NB_AFTER = 26  # after NB15 per-class F1
nb_slide = clone(POOL, NB_AFTER)  # copy the 7-col table slide, place after 26
# recompute POOL (it shifted +1 since NB_AFTER < POOL)
POOL += 1
t = get_table(nb_slide)
# header first cell -> Direction
set_cell(t.cell(0, 0), "Direction")
# delete extra rows: keep header + 2 data rows
tbl = t._tbl
trs = tbl.findall(qn("a:tr"))
for tr in trs[3:]:
    tbl.remove(tr)
fill_data_rows(t, nb_rows)
set_title(nb_slide, "Full metrics \u2014 NB15 third domain (3-domain FSCIL, 8 seeds)  \u00b7  P / R / TP / FP / FN / TN")
set_footnote(nb_slide,
             "proto_replay adaptation, K = 10, source-data-free.  base / novel = retained vs few-shot domain "
             "(per-class F1 on the previous slide).")
print("added NB15 full-metrics slide at index", NB_AFTER + 1)

# ================= 2. edit pooled -> CIC->ToN =================
cic_slide = prs.slides[POOL]
fill_data_rows(get_table(cic_slide), CIC)
set_title(cic_slide, "Full metrics \u2014 CIC \u2192 ToN  (Exp3, 8 seeds)  \u00b7  P / R / TP / FP / FN / TN")
set_footnote(cic_slide,
             "Fine-tune = naive incremental baseline (no anti-forgetting).  "
             "Same 8-seed run as the main comparison, reported per transfer direction.")

# ================= 3. clone -> ToN->CIC =================
ton_slide = clone(POOL, POOL)
fill_data_rows(get_table(ton_slide), TON)
set_title(ton_slide, "Full metrics \u2014 ToN \u2192 CIC  (Exp3, 8 seeds)  \u00b7  P / R / TP / FP / FN / TN")
set_footnote(ton_slide,
             "Fine-tune = naive incremental baseline (no anti-forgetting).  "
             "Same 8-seed run as the main comparison, reported per transfer direction.")
print("split full-metrics into CIC->ToN (idx %d) and ToN->CIC (idx %d)" % (POOL, POOL + 1))

# ================= 4. renumber page footers =================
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
print("renumbered", n, "footers -> / %d, total slides %d" % (total, total))

prs.save(PATH)
print("SAVED")

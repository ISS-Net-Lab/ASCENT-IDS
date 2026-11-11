# -*- coding: utf-8 -*-
import struct
from pptx import Presentation

PATH = "C:/Users/yoizz/Downloads/Progress_clean_paper.pptx"
p = Presentation(PATH)

def png_size(fp):
    with open(fp, "rb") as f:
        f.read(16); w, h = struct.unpack(">II", f.read(8))
    return w, h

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

def set_title(slide, new):
    for sh in slide.shapes:
        if sh.has_text_frame and (sh.text_frame.text.startswith("E1") or sh.text_frame.text.startswith("Full metrics")):
            para = sh.text_frame.paragraphs[0]
            para.runs[0].text = new
            for r in para.runs[1:]:   # clear remaining runs in the FIRST line only
                r.text = ""
            return

# ============ SLIDE 27: summary table + setup text ============
s27 = p.slides[27]
set_title(s27, "E1 \u2014 Third domain (CCU testbed): 3-domain FSCIL")
t = get_table(s27)
set_cell(t.cell(1, 0), "CIC \u2192 ToN \u2192 CCU   (ToN base, CCU novel)")
set_cell(t.cell(1, 1), "0.896 \u00b1 .016"); set_cell(t.cell(1, 2), "0.805 \u00b1 .026"); set_cell(t.cell(1, 3), "0.850 \u00b1 .017")
set_cell(t.cell(2, 0), "CIC \u2192 CCU \u2192 ToN   (CCU base, ToN novel)")
set_cell(t.cell(2, 1), "0.791 \u00b1 .032"); set_cell(t.cell(2, 2), "0.826 \u00b1 .035"); set_cell(t.cell(2, 3), "0.809 \u00b1 .026")
# setup text (preserve bold labels)
for sh in s27.shapes:
    if sh.has_text_frame and "Setup" in sh.text_frame.text and "domains" in sh.text_frame.text:
        pr = sh.text_frame.paragraphs
        # p0: replace NB15 mention
        pr[0].runs[3].text = " and CCU are the base / novel attack domains. 8 seeds, K = 10, source-data-free."
        # p1: class selection -> CCU keeps all
        pr[1].runs[1].text = "CCU is a clean, self-generated testbed (CCU / NCKU); all 7 attack classes are kept \u2014 no exclusions needed."
        for r in pr[1].runs[2:]:
            r.text = ""
        # p2: finding
        pr[2].runs[1].text = "The method extends to a third, independent dataset: it few-shot-learns CCU attacks (novel-F1 0.805) while retaining "
        pr[2].runs[3].text = " (base-F1 0.896)."
        break

# ============ SLIDE 28: per-class chart + caption ============
s28 = p.slides[28]
set_title(s28, "E1 \u2014 CCU per-class F1 (retain ToN, few-shot CCU)")
# swap image, keep height, fix width by aspect, recenter
w_px, h_px = png_size("chart_ccu_perclass_f1.png")
for sh in s28.shapes:
    if sh.shape_type == 13:
        part = sh.part.related_part(sh._element.blipFill.blip.rEmbed)
        part._blob = open("chart_ccu_perclass_f1.png", "rb").read()
        newW = int(sh.height * w_px / h_px)
        sh.width = newW
        sh.left = int((12192000 - newW) / 2)
    if sh.has_text_frame and sh.text_frame.text.startswith("ToN base classes"):
        sh.text_frame.paragraphs[0].runs[0].text = (
            "ToN base classes are retained (0.79\u20130.98). CCU novel classes are learned from K=10 "
            "(sshpatator 0.99, ftppatator 0.97, dnsFlood 0.96, slowloris 0.81, hulk 0.77; "
            "goldeneye 0.62 and Injection 0.52 overlap ToN base classes).")

# ============ SLIDE 29: full metrics table ============
s29 = p.slides[29]
set_title(s29, "Full metrics \u2014 CCU third domain")
t = get_table(s29)
set_cell(t.cell(1, 0), "CIC \u2192 ToN \u2192 CCU  (ToN base, CCU novel)")
set_cell(t.cell(1, 1), "0.837"); set_cell(t.cell(1, 2), "0.881"); set_cell(t.cell(1, 3), "0.850")
set_cell(t.cell(1, 4), "724K"); set_cell(t.cell(1, 5), "63K"); set_cell(t.cell(1, 6), "10.16M")
set_cell(t.cell(2, 0), "CIC \u2192 CCU \u2192 ToN  (CCU base, ToN novel)")
set_cell(t.cell(2, 1), "0.778"); set_cell(t.cell(2, 2), "0.890"); set_cell(t.cell(2, 3), "0.809")
set_cell(t.cell(2, 4), "698K"); set_cell(t.cell(2, 5), "88K"); set_cell(t.cell(2, 6), "10.14M")

p.save(PATH)
print("SAVED — NB15 slides -> CCU (27 summary, 28 per-class, 29 full metrics)")

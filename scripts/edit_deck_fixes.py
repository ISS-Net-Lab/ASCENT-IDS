# -*- coding: utf-8 -*-
import re
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor

PATH = "C:/Users/yoizz/Downloads/Progress_clean_paper.pptx"
p = Presentation(PATH)

# ---- 1. Swap CM images on slide 15 (left=CIC->ToN, right=ToN->CIC) ----
new = {"/ppt/media/image1.png": "cm_anil_cic_to_ton_300dpi.png",
       "/ppt/media/image2.png": "cm_anil_ton_to_cic_300dpi.png"}
for sh in p.slides[15].shapes:
    if sh.shape_type == 13:
        part = sh.part.related_part(sh._element.blipFill.blip.rEmbed)
        pn = str(part.partname)
        if pn in new:
            with open(new[pn], "rb") as f:
                part._blob = f.read()
            print("replaced", pn, "<-", new[pn])

# ---- 2. Slide 27: clarify Full-metrics scope + add footnote ----
s27 = p.slides[27]
title = s27.shapes[10].text_frame
title.paragraphs[0].runs[0].text = (
    "Full metrics \u2014 main comparison (CIC\u2194ToN, Exp3, 8 seeds)  \u00b7  P / R / TP / FP / FN / TN")
# footnote textbox
tb = s27.shapes.add_textbox(Emu(502920), Emu(6110000), Emu(10600000), Emu(300000))
tf = tb.text_frame; tf.word_wrap = True
r = tf.paragraphs[0].add_run()
r.text = ("Fine-tune = naive incremental baseline (no anti-forgetting).  "
          "NB15 third-domain results have their own full metrics on the NB15 slides.")
r.font.size = Pt(12); r.font.italic = True; r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
print("updated slide 27 title + footnote")

# ---- 3. Slide 31: remove E8 (done) from Next list ----
s31 = p.slides[31]
body = s31.shapes[11].text_frame
lines = [
    "1.  NB15 3-domain further optimization (pending advisor input on class selection)",
    "2.  Extended evaluation:  additional cross-domain triples / datasets; formal write-up toward the paper",
    "",
    "Done since last report:  E8 adaptation cost \u2014 wall-clock time + peak GPU memory (efficiency claim now complete);  "
    "multi-session FSCIL (E6);  NB15 3-domain (E1);  t-SNE + per-class F1 + confusion matrices with sample counts (E9);  full-metrics table.",
]
# rewrite paragraphs, keep 20pt
body.clear()
for k, ln in enumerate(lines):
    para = body.paragraphs[0] if k == 0 else body.add_paragraph()
    run = para.add_run(); run.text = ln
    run.font.size = Pt(20)
print("updated slide 31 Next list")

# ---- 4. Renumber page footers to i+1 / total ----
total = len(p.slides)
fixed = 0
for i, s in enumerate(p.slides):
    for sh in s.shapes:
        if sh.has_text_frame and re.match(r"^\s*\d+\s*/\s*\d+\s*$", sh.text_frame.text.strip()):
            tf = sh.text_frame
            # preserve run formatting, just change text of first run
            para = tf.paragraphs[0]
            if para.runs:
                para.runs[0].text = "%d / %d" % (i + 1, total)
                for extra in para.runs[1:]:
                    extra.text = ""
            fixed += 1
print("renumbered", fixed, "page footers -> / %d" % total)

p.save(PATH)
print("SAVED")

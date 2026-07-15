uCT LUNG QUANT TOOL v7.0
=========================
    python lung_tool_v7.py "D:\CT images\CT_2025\vl 2_5_2025"

1. HEART AUTO-DETECTION REMOVED — you were right, it was useless. Heart and tumor
   have identical HU; when they touch, no density or shape rule separates them.
   Lung = the rib envelope; you cut the heart out with the polygon tool.
   NOTE: lung areas are now LARGER by default (161.8mm2 on 105819 vs your manual
   149.45) because nothing is auto-subtracted. Your polygon does that work.

2. "SAVE ALL VIEWED" BUG — FIXED. This was a real data-loss bug, my fault.
   It reloaded each file before saving, which wiped the edits you'd just made
   (and it jumped stacks to the middle slice). Proven: a 2500px edit saved as
   0px in v6, saves as 2500px in v7. It now saves exactly what you viewed,
   at the slice you chose, edits included.

3. SAVING — "Save this slice" writes FOUR files (not just PNG):
       TAG_overlay.png   the picture
       TAG_mask.tif      label mask: 0=background, 1=lung, 2=solid  <- opens in ImageJ
       TAG_edits.tif     your manual edits: 0=none, 1=added, 2=removed  <- RELOADABLE
       TAG_params.json   the settings used
   To resume editing later:  File > "Load saved edits (*_edits.tif)".
   (The mask TIFF was always being written in v6 too — but there was no way to
   reload it, which is what you were actually asking for.)

4. REPRODUCIBILITY — two new options under the File menu:
       "Save session (.lqs)"  -> settings + file list + EVERY manual edit, in one
                                 compressed file. "Load session" restores all of it.
       "Export/Import settings (.json)" -> just the parameters, to reuse or share.
   Save a session with your figures and the analysis is exactly reproducible.

5. DRAG & DROP still needs tkinterdnd2:   python -m pip install tkinterdnd2
   Without it, drag&drop silently does nothing — hence "Add TIFFs…" being your
   only working route. Install it and drag&drop starts working (the startup line
   prints which mode you're in). "Add TIFFs…" is also now in the File menu.

ON TRAINING A MODEL FROM YOUR MASKS
   Yes — this is exactly the right data for it, and the tool now saves it in the
   right form (image + label mask pairs). But be aware of the honest numbers:
   a U-Net for this kind of 2D segmentation typically needs on the order of
   50-200 annotated slices to beat a tuned classical pipeline, and the value is
   highest for the LUNG boundary (learnable from shape/context) — NOT for the
   heart-vs-tumor problem, where the pixels genuinely lack the information and a
   model would just learn to guess. Keep saving masks as you work; once you have
   ~50+ approved slices, that's a real dataset and worth revisiting.

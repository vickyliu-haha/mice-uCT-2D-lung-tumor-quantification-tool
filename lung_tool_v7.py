#!/usr/bin/env python3
"""
uCT Lung Solid-Tissue Quantification — SINGLE-FILE tool.
VERSION 7.0

New in v7:
  - Heart auto-detection REMOVED (it could not separate heart from tumor at equal
    HU; use the polygon tool instead).
  - BUGFIX: "Save ALL viewed" lost manual edits and jumped stacks to the middle
    slice. It now saves exactly what you saw, edits included.
  - Session save/load: settings + all manual edits -> one .lqs file. Reopen it and
    everything is restored, so runs are reproducible.
  - Settings can be exported/imported separately as .json.
  - Saved masks can be RE-LOADED and edited further.

Older notes (v6):
  - Resizable file list (drag the divider).
  - Saving a slice from a stack auto-adds it to the file list, ready to quantify.
  - Saved single slices can be re-opened (the output folder is no longer blanket-skipped;
    only _mask/_overlay files are excluded).
  - Drag & drop TIFFs onto the file list (needs tkinterdnd2; falls back to an Add button).
  - Right-click the file list to remove entries.
  - Heart is now fitted as a CLOSED ELLIPSE, so it stays a sane shape even when
    tumor and heart share the same HU.
  - Export CSV writes only the SELECTED rows.

Older notes (v5):
  - SIMPLIFIED panel: one rib knob ("Lung edge inset") up front; everything else
    behind an "Advanced" checkbox. Concave-tightness removed.
  - Mouse WHEEL scrolls through stack slices.
  - Default slice = middle of the stack (256 of 512) - a sane starting point.
  - BATCH: process every scan in a folder unattended, with per-scan QC overlays.
  - Boundary simplified to: Ribs / Air / Ribs OR Air (the modes you actually used).

Older notes (v4):
  - BUGFIX: sliders no longer clobber parameter defaults on startup.
  - Opens 512-layer STACKS directly (no ImageJ/Bio-Formats round trip).
    Slice scrubber + "suggest slice" (largest lung area / last slice before liver).
    You confirm the slice — it is never chosen silently.
  - Per-slice edits are REMEMBERED when you switch files and come back.
  - Separate Show/Hide for the LUNG mask and the SOLID mask.
  - Undo / Redo for manual edits.
  - Polygon editing (brush removed - polygon only).
  - Combined boundary modes: ribs, air, intersect, union, air-grown-to-ribs.
  - QC: rib-coverage check flags gaps between lung edge and rib ring.
  - File list lets you filter/choose which TIFFs to load.

Run from a terminal (NOT Jupyter):
    python lung_tool_v3.py
    python lung_tool_v3.py "D:\\CT images\\CT_2025\\vl 2_5_2025"

Requires: numpy scipy scikit-image pillow matplotlib   (tkinter ships with Python)
"""
__version__ = "7.0"

import os, sys, glob, csv, json, warnings
from dataclasses import dataclass, field

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, ConvexHull
from skimage import morphology, measure, filters, draw

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _HAS_DND = True
except Exception:
    _HAS_DND = False

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================ CORE ============================

@dataclass
class Params:
    # calibration
    pixel_size_um: float = 46.9

    # boundary mode:
    #   'ribs'      - thorax from rib dots minus mediastinum (best match to manual)
    #   'air'       - classic air-based lung only
    #   'intersect' - ribs AND air (conservative)
    #   'union'     - ribs OR air (inclusive)
    #   'grow'      - air lung grown outward, clipped by the rib thorax
    #   'none' - raw air mask (no smoothing)
    boundary_mode: str = "ribs"

    # --- rib-anchored settings ---
    body_hu: float = -500.0      # above this = body (vs surrounding air)
    bone_hu: float = 200.0       # above this = bone (rib dots)
    rib_min_px: int = 6          # smallest blob accepted as a rib
    rib_max_px: int = 400        # largest blob accepted as a rib (excludes spine mass)
    rib_inner_pct: float = 25.0  # drop the innermost N% of bone dots (spine)
    rib_shrink: int = 10         # erode inward from the rib ring (px). Tunes lung edge.
    # NOTE: automatic heart/mediastinum detection was removed in v7. Heart and
    # tumor have the same density, so when they touch, no density or shape rule
    # can separate them reliably. Exclude the heart with the polygon tool.

    # --- air-seed settings (used by concave/convex/none) ---
    air_hu: float = -300.0
    min_air_object_px: int = 64
    min_lung_seed_px: int = 500
    n_lungs: int = 2
    seed_close_radius: int = 3
    post_close_radius: int = 3

    # --- solid threshold ---
    solid_hu: float = -266.0
    threshold_mode: str = "fixed"   # 'fixed' | 'otsu'


def _rm_small(mask, min_size):
    try:
        return morphology.remove_small_objects(mask, min_size=min_size)
    except TypeError:
        return morphology.remove_small_objects(mask, min_size)


def body_mask(arr, p):
    b = ndi.binary_fill_holes(arr > p.body_hu)
    b = _rm_small(b, 5000)
    lbl = measure.label(b)
    props = sorted(measure.regionprops(lbl), key=lambda r: r.area, reverse=True)
    return (lbl == props[0].label) if props else b


def rib_points(arr, body, p):
    """Detect ribs as bone blobs; return their centroids (the 'dots')."""
    bone = (arr > p.bone_hu) & body
    bone = _rm_small(bone, p.rib_min_px)
    lbl = measure.label(bone)
    pts = [r.centroid for r in measure.regionprops(lbl)
           if p.rib_min_px <= r.area <= p.rib_max_px]
    if len(pts) < 3:
        return np.zeros((0, 2))
    pts = np.array(pts)
    cy, cx = ndi.center_of_mass(body)
    d = np.hypot(pts[:, 0] - cy, pts[:, 1] - cx)
    return pts[d > np.percentile(d, p.rib_inner_pct)]


def lung_from_ribs(arr, p):
    """Lung = inside the rib ring, minus the central mediastinum/heart mass.

    This mirrors the manual method: treat each rib as a dot, connect the dots,
    and exclude the heart. Because the outer edge comes from BONE and not from an
    air threshold, tumor sitting at the lung edge stays inside the lung.
    """
    body = body_mask(arr, p)
    pts = rib_points(arr, body, p)
    info = {"n_ribs": len(pts)}
    if len(pts) < 3:
        info["warn"] = "too few ribs found"
        return np.zeros(arr.shape, bool), np.zeros(arr.shape, bool), info
    hull = ConvexHull(pts)
    poly = pts[hull.vertices]
    rr, cc = draw.polygon(poly[:, 0], poly[:, 1], arr.shape)
    thorax = np.zeros(arr.shape, bool)
    thorax[rr, cc] = True
    if p.rib_shrink > 0:
        thorax = morphology.erosion(thorax, morphology.disk(p.rib_shrink))

    heart = np.zeros(arr.shape, bool)   # no auto heart detection (see v7 note)
    lung = thorax
    lung = _rm_small(lung, 800)
    l2 = measure.label(lung)
    props = sorted(measure.regionprops(l2), key=lambda r: r.area, reverse=True)
    out = np.zeros(arr.shape, bool)
    for r in props[: p.n_lungs]:
        out |= (l2 == r.label)
    return out, heart, info


def alpha_shape_mask(mask, alpha, max_points=4000, seed=0):
    pts = np.column_stack(np.nonzero(mask))
    if len(pts) < 4:
        return mask.copy()
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    try:
        tri = Delaunay(pts)
    except Exception:
        return mask.copy()
    out = np.zeros(mask.shape, bool)
    for simp in tri.simplices:
        a, b, c = pts[simp]
        ab = np.linalg.norm(a - b); bc = np.linalg.norm(b - c); ca = np.linalg.norm(c - a)
        s = (ab + bc + ca) / 2.0
        area = max(s * (s - ab) * (s - bc) * (s - ca), 1e-9) ** 0.5
        if (ab * bc * ca) / (4.0 * area) < alpha:
            rr, cc = draw.polygon(pts[simp][:, 0], pts[simp][:, 1], mask.shape)
            out[rr, cc] = True
    return ndi.binary_fill_holes(out)


def _air_seeds(arr, p):
    air = arr < p.air_hu
    air = _rm_small(air, p.min_air_object_px)
    lbl = measure.label(air)
    border = set(lbl[0, :]) | set(lbl[-1, :]) | set(lbl[:, 0]) | set(lbl[:, -1])
    internal = np.isin(lbl, list(border), invert=True) & (lbl > 0)
    l2 = measure.label(internal)
    props = sorted(measure.regionprops(l2), key=lambda r: r.area, reverse=True)
    return l2, [r for r in props if r.area > p.min_lung_seed_px][: p.n_lungs]


def lung_from_air(arr, p):
    l2, seeds = _air_seeds(arr, p)
    env = np.zeros(arr.shape, bool)
    for r in seeds:
        m = (l2 == r.label)
        if p.seed_close_radius > 0:
            m = morphology.closing(m, morphology.disk(p.seed_close_radius))
        if p.boundary_mode == "convex":
            env |= morphology.convex_hull_image(m)
        else:
            env |= m
    if p.boundary_mode == "none":
        env = ndi.binary_fill_holes(env)
    if p.post_close_radius > 0:
        env = morphology.closing(env, morphology.disk(p.post_close_radius))
    return env, np.zeros(arr.shape, bool), {"n_ribs": 0}


def solid_threshold(arr, lung, p):
    if p.threshold_mode == "otsu":
        vals = arr[lung]
        band = vals[(vals > -900) & (vals < 300)]
        if band.size > 100:
            return float(filters.threshold_otsu(band))
    return float(p.solid_hu)


def _keep_largest(mask, n, min_px=800):
    mask = _rm_small(mask, min_px)
    l2 = measure.label(mask)
    props = sorted(measure.regionprops(l2), key=lambda r: r.area, reverse=True)
    out = np.zeros(mask.shape, bool)
    for r in props[:n]:
        out |= (l2 == r.label)
    return out


def rib_coverage(lung, arr, p):
    """QC: what fraction of the rib-ring interior does the lung reach?

    A big gap between the lung edge and the ribs (e.g. edge tumor excluded, or a
    mis-set air threshold) shows up as low coverage. Returns (coverage, thorax_px).
    """
    body = body_mask(arr, p)
    pts = rib_points(arr, body, p)
    if len(pts) < 3:
        return float("nan"), 0
    hull = ConvexHull(pts)
    poly = pts[hull.vertices]
    rr, cc = draw.polygon(poly[:, 0], poly[:, 1], arr.shape)
    thx = np.zeros(arr.shape, bool)
    thx[rr, cc] = True
    if p.rib_shrink > 0:
        thx = morphology.erosion(thx, morphology.disk(p.rib_shrink))
    # exclude the mediastinum from the reference so coverage is comparable
    ref = thx
    if ref.sum() == 0:
        return float("nan"), 0
    return float((lung & ref).sum()) / float(ref.sum()), int(ref.sum())


def quantify(arr, p, edit_add=None, edit_sub=None):
    """edit_add / edit_sub are boolean masks of manual corrections."""
    mode = p.boundary_mode
    if mode == "ribs":
        lung, heart, info = lung_from_ribs(arr, p)
    elif mode in ("air", "convex", "none"):
        sub = p.boundary_mode
        if mode == "air":
            p.boundary_mode = "none"
        lung, heart, info = lung_from_air(arr, p)
        p.boundary_mode = sub
    elif mode in ("intersect", "union", "grow"):
        ribm, heart, info = lung_from_ribs(arr, p)
        saved = p.boundary_mode
        p.boundary_mode = "none"
        airm, _h2, _i2 = lung_from_air(arr, p)
        p.boundary_mode = saved
        if mode == "intersect":
            lung = ribm & airm
        elif mode == "union":
            lung = ribm | airm
        else:  # grow: air lung expanded but clipped to rib thorax
            g = airm.copy()
            for _ in range(25):
                g = morphology.binary_dilation(g, morphology.disk(3)) & ribm
            lung = ndi.binary_fill_holes(g)
        lung = _keep_largest(lung, p.n_lungs)
    else:
        lung, heart, info = lung_from_air(arr, p)

    if edit_add is not None:
        lung = lung | edit_add
    if edit_sub is not None:
        lung = lung & ~edit_sub

    thr = solid_threshold(arr, lung, p)
    solid = (arr > thr) & lung
    px2 = p.pixel_size_um ** 2
    lp, sp = int(lung.sum()), int(solid.sum())
    cov, ref_px = rib_coverage(lung, arr, p)
    res = {
        "lung_px": lp, "solid_px": sp,
        "lung_area_um2": lp * px2, "solid_area_um2": sp * px2,
        "lung_area_mm2": lp * px2 / 1e6, "solid_area_mm2": sp * px2 / 1e6,
        "burden_pct": (100.0 * sp / lp) if lp else float("nan"),
        "threshold_used_hu": thr,
        "n_ribs": info.get("n_ribs", 0),
        "rib_coverage": cov,
        "warn": info.get("warn", ""),
    }
    return res, {"lung": lung, "solid": solid, "heart": heart}


def n_frames(path):
    try:
        im = Image.open(path)
        return getattr(im, "n_frames", 1)
    except Exception:
        return 0


def is_derived(path):
    """True for files WE generated that are not scans (masks, overlays).

    Saved single slices (*_slice*.tif) ARE scans and must stay loadable.
    """
    n = os.path.basename(path).lower()
    return n.endswith("_mask.tif") or "_overlay" in n


def find_tiffs(root, recursive=True, skip_derived=True):
    """Find TIFFs. Returns (label, filename, path, nframes).

    Only mask/overlay outputs are excluded — single slices you saved into
    lungquant_output are still found, so you can quantify them directly.
    """
    pats = ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]
    hits = []
    if recursive:
        for dp, _dn, _fn in os.walk(root):
            for pat in pats:
                hits.extend(glob.glob(os.path.join(dp, pat)))
    else:
        for pat in pats:
            hits.extend(glob.glob(os.path.join(root, pat)))
    hits = sorted(set(hits))
    out = []
    for h in hits:
        if skip_derived and is_derived(h):
            continue
        parent = os.path.basename(os.path.dirname(h))
        stem = os.path.splitext(os.path.basename(h))[0]
        lab = parent if parent and parent != "lungquant_output" else stem
        out.append((lab, os.path.basename(h), h, n_frames(h)))
    return sorted(out, key=lambda t: (t[0], t[1]))


def slice_profile(path, p, step=4):
    """Per-slice metrics through a stack, for choosing the analysis slice.

    Returns (indices, air_area, liver_frac). air_area peaks near the largest lung
    cross-section; liver_frac rises once the liver enters the field.
    """
    im = Image.open(path)
    n = getattr(im, "n_frames", 1)
    idxs, airs, livers = [], [], []
    for i in range(0, n, step):
        im.seek(i)
        a = np.asarray(im, dtype=np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        air = a < p.air_hu
        air = _rm_small(air, 64)
        lbl = measure.label(air)
        border = set(lbl[0, :]) | set(lbl[-1, :]) | set(lbl[:, 0]) | set(lbl[:, -1])
        internal = np.isin(lbl, list(border), invert=True) & (lbl > 0)
        body = a > p.body_hu
        liver = (a > 0) & (a < 120) & body
        idxs.append(i)
        airs.append(int(internal.sum()))
        livers.append(float(liver.sum()) / max(float(body.sum()), 1.0))
    return np.array(idxs), np.array(airs), np.array(livers)


def suggest_slice(path, p, step=4):
    """Suggest the analysis slice: largest lung air area BEFORE the liver dominates.

    This is a SUGGESTION ONLY — the caller must let the user confirm/adjust,
    because the liver landmark is a judgement call this cannot reliably make.
    """
    idxs, airs, livers = slice_profile(path, p, step)
    if len(idxs) == 0:
        return 0, None
    # candidate region: slices where liver fraction is below its own midpoint
    thr = (np.nanmin(livers) + np.nanmax(livers)) / 2.0
    ok = livers <= thr
    if ok.sum() >= 3:
        cand = np.where(ok)[0]
        best = cand[int(np.argmax(airs[cand]))]
    else:
        best = int(np.argmax(airs))
    return int(idxs[best]), (idxs, airs, livers)


# ============================ GUI ============================

class LungTool:
    def __init__(self, root, folder=None):
        self.root = root
        root.title(f"uCT Lung Solid Quantification  v{__version__}")
        self.p = Params()
        self.entries = {}
        self.items = []          # (label, filename, path)
        self.idx = -1
        self.arr = None
        self.show_lung = True
        self.show_solid = True
        self.edit_add = None
        self.edit_sub = None
        self.edit_mode = "off"   # off | poly_add | poly_sub
        self.poly_pts = []
        self.results = {}
        self.masks = None
        self.frame_idx = 0
        self.n_frames = 1
        self.profile = None
        self._building = True     # guard: don't recompute while UI is being built
        self._undo = []           # per-slice edit history
        self._redo = []
        self.edit_store = {}      # path -> (add, sub, frame_idx) so edits persist
        self._build_ui()
        self._building = False      # UI built; slider callbacks may now fire
        if folder:
            self._load_folder(folder)

    # ---------- UI ----------
    def _build_ui(self):
        menubar = tk.Menu(self.root)
        fm = tk.Menu(menubar, tearoff=0)
        fm.add_command(label="Open folder…", command=self.open_folder)
        fm.add_command(label="Add TIFFs…", command=self.add_files)
        fm.add_separator()
        fm.add_command(label="Save session (.lqs)…", command=self.save_session)
        fm.add_command(label="Load session (.lqs)…", command=self.load_session)
        fm.add_separator()
        fm.add_command(label="Export settings (.json)…", command=self.save_settings)
        fm.add_command(label="Import settings (.json)…", command=self.load_settings)
        fm.add_separator()
        fm.add_command(label="Load saved edits (*_edits.tif)…", command=self.load_mask_edits)
        menubar.add_cascade(label="File", menu=fm)
        self.root.config(menu=menubar)

        bar = ttk.Frame(self.root, padding=4); bar.pack(fill="x")
        ttk.Button(bar, text="Open Folder", command=self.open_folder).pack(side="left")
        ttk.Button(bar, text="◀ Prev", command=self.prev).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Next ▶", command=self.next).pack(side="left")
        self.lung_chk = tk.BooleanVar(value=True)
        self.solid_chk = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Lung mask (L)", variable=self.lung_chk,
                        command=self._toggle_from_chk).pack(side="left", padx=(8, 0))
        ttk.Checkbutton(bar, text="Solid mask (S)", variable=self.solid_chk,
                        command=self._toggle_from_chk).pack(side="left")
        ttk.Button(bar, text="Undo (Ctrl+Z)", command=self.undo).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Redo (Ctrl+Y)", command=self.redo).pack(side="left")
        ttk.Button(bar, text="Save this slice", command=self.save_current).pack(side="right")
        ttk.Button(bar, text="Export CSV", command=self.export_csv).pack(side="right", padx=4)
        ttk.Button(bar, text="Save ALL viewed", command=self.save_all).pack(side="right")
        ttk.Button(bar, text="BATCH: run all", command=self.run_batch).pack(side="right", padx=4)

        # stack controls
        self.stackbar = ttk.Frame(self.root, padding=4); self.stackbar.pack(fill="x")
        self.frame_lbl = ttk.Label(self.stackbar, text="single image", width=22)
        self.frame_lbl.pack(side="left")
        self.frame_scale = ttk.Scale(self.stackbar, from_=0, to=0, command=self._on_frame)
        self.frame_scale.pack(side="left", fill="x", expand=True, padx=6)
        self.frame_ent = ttk.Entry(self.stackbar, width=6); self.frame_ent.pack(side="left")
        self.frame_ent.bind("<Return>", self._frame_from_entry)
        ttk.Button(self.stackbar, text="Middle",
                   command=self.go_middle).pack(side="left", padx=(4, 0))
        ttk.Button(self.stackbar, text="Suggest slice",
                   command=self.do_suggest).pack(side="left", padx=4)
        ttk.Button(self.stackbar, text="Save this slice as TIFF",
                   command=self.save_slice_tiff).pack(side="left")

        # PanedWindow -> all dividers are draggable, so the file list can be widened
        main = tk.PanedWindow(self.root, orient="horizontal", sashwidth=6,
                              sashrelief="raised")
        main.pack(fill="both", expand=True)

        # ---- left: file list (resizable, multi-select) ----
        left = ttk.Frame(main, padding=4)
        ttk.Label(left, text="TIFF files  (drag divider to widen)").pack(anchor="w")
        lb_wrap = ttk.Frame(left); lb_wrap.pack(fill="both", expand=True)
        xsb = ttk.Scrollbar(lb_wrap, orient="horizontal")
        ysb = ttk.Scrollbar(lb_wrap, orient="vertical")
        self.listbox = tk.Listbox(lb_wrap, width=40, height=18,
                                  selectmode="extended", exportselection=False,
                                  xscrollcommand=xsb.set, yscrollcommand=ysb.set)
        xsb.config(command=self.listbox.xview); ysb.config(command=self.listbox.yview)
        ysb.pack(side="right", fill="y"); xsb.pack(side="bottom", fill="x")
        self.listbox.pack(side="left", fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_pick)
        self.listbox.bind("<Button-3>", self._list_menu)
        self.count_lbl = ttk.Label(left, text="(no folder)"); self.count_lbl.pack(anchor="w")
        bl = ttk.Frame(left); bl.pack(anchor="w", pady=2)
        ttk.Button(bl, text="Add TIFFs…", command=self.add_files).pack(side="left")
        ttk.Button(bl, text="Remove selected", command=self.remove_selected).pack(side="left", padx=3)
        main.add(left, minsize=180, width=300)
        if _HAS_DND:
            try:
                self.listbox.drop_target_register(DND_FILES)
                self.listbox.dnd_bind("<<Drop>>", self._on_drop)
            except Exception:
                pass

        # ---- middle: params ----
        mid = ttk.Frame(main, padding=6)
        canvas = tk.Canvas(mid, width=280, highlightthickness=0)
        sb = ttk.Scrollbar(mid, orient="vertical", command=canvas.yview)
        panel = ttk.Frame(canvas)
        panel.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=panel, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="y", expand=True); sb.pack(side="right", fill="y")
        main.add(mid, minsize=240, width=320)

        ttk.Label(panel, text="Lung boundary", font=("", 9, "bold")).pack(anchor="w")
        self.bnd_var = tk.StringVar(value=self.p.boundary_mode)
        for v, lab in [("ribs", "Ribs — curve dot-to-dot in rib cage"),
                       ("air", "Air — aerated lung only"),
                       ("union", "Ribs OR Air (most inclusive)")]:
            ttk.Radiobutton(panel, text=lab, value=v, variable=self.bnd_var,
                            command=self.recompute).pack(anchor="w")

        ttk.Label(panel, text="— Main knobs —", font=("", 9, "bold")).pack(anchor="w", pady=(8, 0))
        self._num(panel, "solid_hu", "Solid threshold (HU)", -900, 400)
        self._num(panel, "rib_shrink", "Lung edge inset (px)", 0, 40)
        self._num(panel, "air_hu", "Air threshold (HU)", -900, 0)

        # ---- advanced (hidden by default) ----
        self.adv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Show advanced settings", variable=self.adv_var,
                        command=self._toggle_adv).pack(anchor="w", pady=(8, 0))
        self.adv_frame = ttk.Frame(panel)

        af = self.adv_frame
        ttk.Label(af, text="— Rib detection —", font=("", 8, "bold")).pack(anchor="w")
        self._num(af, "bone_hu", "Bone/rib threshold (HU)", 0, 1200)
        self._num(af, "rib_min_px", "Rib blob min (px)", 1, 200)
        self._num(af, "rib_max_px", "Rib blob max (px)", 20, 3000)
        self._num(af, "rib_inner_pct", "Drop inner dots (%)", 0, 60)

        ttk.Label(af, text="— Air seed —", font=("", 8, "bold")).pack(anchor="w", pady=(6, 0))
        self._num(af, "min_lung_seed_px", "Min lung seed (px)", 50, 5000)
        self._num(af, "seed_close_radius", "Seed close radius", 0, 20)
        self._num(af, "body_hu", "Body threshold (HU)", -900, 0)

        ttk.Label(panel, text="— Threshold mode —", font=("", 9, "bold")).pack(anchor="w", pady=(8, 0))
        self.thr_var = tk.StringVar(value=self.p.threshold_mode)
        for v, lab in [("fixed", "Fixed HU (recommended)"), ("otsu", "Adaptive Otsu")]:
            ttk.Radiobutton(panel, text=lab, value=v, variable=self.thr_var,
                            command=self.recompute).pack(anchor="w")

        ttk.Label(panel, text="— Manual edit —", font=("", 9, "bold")).pack(anchor="w", pady=(8, 0))
        self.edit_var = tk.StringVar(value="off")
        for v, lab in [("off", "Off (inspect)"),
                       ("poly_add", "Polygon: ADD to lung"),
                       ("poly_sub", "Polygon: REMOVE from lung")]:
            ttk.Radiobutton(panel, text=lab, value=v, variable=self.edit_var,
                            command=self._set_edit).pack(anchor="w")
        ttk.Label(panel, text="click points, then Close polygon\n(right-click also closes)",
                  font=("", 8)).pack(anchor="w")
        bf = ttk.Frame(panel); bf.pack(anchor="w", pady=2)
        ttk.Button(bf, text="Close polygon", command=self.close_poly).pack(side="left")
        ttk.Button(bf, text="Undo pt", command=self.undo_point).pack(side="left", padx=2)
        ttk.Button(bf, text="Clear edits", command=self.clear_edits).pack(side="left", padx=2)

        self.res_lbl = ttk.Label(panel, text="", justify="left", font=("TkFixedFont", 9))
        self.res_lbl.pack(anchor="w", pady=(10, 0))

        # ---- right: image ----
        self.fig = Figure(figsize=(7.2, 7.2), dpi=92)
        self.ax = self.fig.add_subplot(111); self.ax.axis("off")
        right = ttk.Frame(main)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        main.add(right, minsize=400)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        # Windows/Mac wheel over the canvas widget too
        w = self.canvas.get_tk_widget()
        w.bind("<MouseWheel>", self._tk_wheel)      # Windows / macOS
        w.bind("<Button-4>", lambda e: self._step_frame(-1))   # Linux up
        w.bind("<Button-5>", lambda e: self._step_frame(+1))   # Linux down
        self.root.bind("<space>", lambda e: (self.toggle_lung(), self.toggle_solid()))
        self.root.bind("<l>", lambda e: self.toggle_lung())
        self.root.bind("<s>", lambda e: self.toggle_solid())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-y>", lambda e: self.redo())

    def _num(self, parent, key, label, lo, hi):
        """Slider + typable entry box, kept in sync.

        NOTE: ttk.Scale fires its command while being constructed, which in v3
        overwrote the Params defaults with slider positions. self._building
        guards against that; the command is only attached AFTER the initial
        value is set.
        """
        row = ttk.Frame(parent); row.pack(fill="x", pady=1)
        ttk.Label(row, text=label, width=22).pack(side="left")
        cur = getattr(self.p, key)
        ev = tk.StringVar(value=str(cur))
        ent = ttk.Entry(row, textvariable=ev, width=8)
        ent.pack(side="right")
        ent.bind("<Return>", lambda e, k=key: self._from_entry(k))
        ent.bind("<FocusOut>", lambda e, k=key: self._from_entry(k))
        sv = tk.DoubleVar(value=float(cur))
        s = ttk.Scale(parent, from_=lo, to=hi, variable=sv)
        s.pack(fill="x")
        self.entries[key] = (ev, sv, type(cur), s)
        # attach the callback only now, so construction can't clobber defaults
        s.configure(command=lambda e, k=key: self._from_slider(k))

    def _num_local(self, parent, attr, label, lo, hi):
        row = ttk.Frame(parent); row.pack(fill="x", pady=1)
        ttk.Label(row, text=label, width=22).pack(side="left")
        ev = tk.StringVar(value=str(getattr(self, attr)))
        ent = ttk.Entry(row, textvariable=ev, width=8); ent.pack(side="right")

        def apply(*_):
            try:
                setattr(self, attr, int(float(ev.get())))
            except ValueError:
                pass
        ent.bind("<Return>", apply); ent.bind("<FocusOut>", apply)

    def _from_entry(self, key):
        ev, sv, typ, _s = self.entries[key]
        try:
            v = float(ev.get())
        except ValueError:
            return
        setattr(self.p, key, int(v) if typ is int else v)
        sv.set(v)
        self.recompute()

    def _from_slider(self, key):
        if self._building:
            return
        ev, sv, typ, _s = self.entries[key]
        v = sv.get()
        v = int(round(v)) if typ is int else round(v, 2)
        setattr(self.p, key, v)
        ev.set(str(v))
        self.recompute()

    # ---------- files ----------
    def open_folder(self):
        d = filedialog.askdirectory()
        if d:
            self._load_folder(d)

    def _load_folder(self, d):
        self.items = find_tiffs(d, recursive=True)
        self.listbox.delete(0, tk.END)
        if not self.items:
            self.count_lbl.config(text="0 TIFFs found")
            messagebox.showwarning("No TIFFs",
                f"No .tif/.tiff under\n{d}\n\nPoint at the PARENT folder holding your scan folders.")
            return
        for lab, fn, _p, nf in self.items:
            tag = f"[{nf} frames]" if nf > 1 else "[single]"
            self.listbox.insert(tk.END, f"{lab} | {fn} {tag}")
        n_stack = sum(1 for it in self.items if it[3] > 1)
        self.count_lbl.config(text=f"{len(self.items)} TIFF(s): {n_stack} stack(s)")
        self.folder = d
        self.idx = 0
        self.listbox.selection_set(0)
        self._load_current()

    def _list_menu(self, e):
        try:
            i = self.listbox.nearest(e.y)
            if i not in self.listbox.curselection():
                self.listbox.selection_clear(0, tk.END)
                self.listbox.selection_set(i)
        except Exception:
            pass
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Remove selected", command=self.remove_selected)
        menu.add_command(label="Keep ONLY selected", command=self.keep_only_selected)
        menu.add_separator()
        menu.add_command(label="Add TIFFs…", command=self.add_files)
        menu.tk_popup(e.x_root, e.y_root)

    def remove_selected(self):
        sel = sorted(self.listbox.curselection(), reverse=True)
        if not sel: return
        for i in sel:
            self.listbox.delete(i)
            del self.items[i]
        self._after_list_change()

    def keep_only_selected(self):
        sel = set(self.listbox.curselection())
        if not sel: return
        self.items = [it for i, it in enumerate(self.items) if i in sel]
        self._refresh_list()
        self._after_list_change()

    def _after_list_change(self):
        self.count_lbl.config(
            text=f"{len(self.items)} TIFF(s): {sum(1 for i in self.items if i[3] > 1)} stack(s)")
        if not self.items:
            self.arr = None; self.masks = None; self._draw(); return
        self.idx = min(self.idx, len(self.items) - 1)
        self.listbox.selection_clear(0, tk.END); self.listbox.selection_set(self.idx)
        self._load_current()

    def _refresh_list(self):
        self.listbox.delete(0, tk.END)
        for lab, fn, _p, nf in self.items:
            tag = f"[{nf} frames]" if nf > 1 else "[single]"
            self.listbox.insert(tk.END, f"{lab} | {fn} {tag}")

    def add_files(self, paths=None):
        """Add TIFFs by dialog or drag & drop."""
        if paths is None:
            paths = filedialog.askopenfilenames(
                title="Add TIFF files",
                filetypes=[("TIFF", "*.tif *.tiff"), ("All", "*.*")])
        added = 0
        for pth in paths:
            pth = pth.strip("{}")           # tkdnd wraps paths with braces
            if not pth.lower().endswith((".tif", ".tiff")):
                continue
            if any(it[2] == pth for it in self.items):
                continue
            lab = os.path.basename(os.path.dirname(pth)) or os.path.splitext(os.path.basename(pth))[0]
            if lab == "lungquant_output":
                lab = os.path.splitext(os.path.basename(pth))[0]
            self.items.append((lab, os.path.basename(pth), pth, n_frames(pth)))
            added += 1
        if added:
            if not hasattr(self, "folder"):
                self.folder = os.path.dirname(paths[0].strip("{}"))
            self._refresh_list()
            self._after_list_change()

    def _on_drop(self, event):
        try:
            paths = self.root.tk.splitlist(event.data)
        except Exception:
            paths = str(event.data).split()
        self.add_files(paths)

    def _on_pick(self, e):
        sel = self.listbox.curselection()
        if sel and sel[0] != self.idx:
            self._stash_edits()
            self.idx = sel[0]; self._load_current()

    def _stash_edits(self):
        """Remember this slice's manual edits so switching files doesn't lose them.

        v7 fix: always store, and store the frame you were actually on. Previously
        only non-empty edits were kept, and "Save ALL viewed" reloaded each file
        (resetting edits) before saving — so it silently saved un-edited masks.
        """
        if self.arr is None or not self.items or self.edit_add is None:
            return
        path = self.items[self.idx][2]
        self.edit_store[(path, self.frame_idx)] = (self.edit_add.copy(),
                                                   self.edit_sub.copy())

    def _load_current(self, keep_frame=False):
        self._stash_edits()
        lab, fn, path, nf = self.items[self.idx]
        self.n_frames = max(int(nf), 1)
        if not keep_frame:
            # start in the MIDDLE of a stack - usually near the largest lung area
            self.frame_idx = self.n_frames // 2 if self.n_frames > 1 else 0
        self._read_frame(path, self.frame_idx)
        # restore any stashed edits for this file+frame
        key = (path, self.frame_idx)
        if key in self.edit_store:
            a, s = self.edit_store[key]
            self.edit_add, self.edit_sub = a.copy(), s.copy()
        else:
            self.edit_add = np.zeros(self.arr.shape, bool)
            self.edit_sub = np.zeros(self.arr.shape, bool)
        self._undo.clear(); self._redo.clear()
        self.poly_pts = []
        # stack UI
        if self.n_frames > 1:
            self.frame_scale.configure(to=self.n_frames - 1)
            self.frame_lbl.config(text=f"slice {self.frame_idx+1}/{self.n_frames}")
            self.frame_scale.set(self.frame_idx)
        else:
            self.frame_scale.configure(to=0)
            self.frame_lbl.config(text="single image")
        self.frame_ent.delete(0, tk.END); self.frame_ent.insert(0, str(self.frame_idx))
        self.listbox.selection_clear(0, tk.END); self.listbox.selection_set(self.idx)
        self.recompute()

    def _read_frame(self, path, i):
        im = Image.open(path)
        try:
            im.seek(int(i))
        except Exception:
            pass
        a = np.asarray(im, dtype=np.float32)
        if a.ndim == 3:
            a = a[..., 0]
        self.arr = a

    def _on_scroll(self, e):
        """matplotlib scroll event over the image -> change slice."""
        if e.button == "up":
            self._step_frame(-1)
        elif e.button == "down":
            self._step_frame(+1)

    def _tk_wheel(self, e):
        self._step_frame(-1 if e.delta > 0 else +1)

    def _step_frame(self, d):
        if self.n_frames <= 1 or not self.items:
            return
        i = max(0, min(self.frame_idx + d, self.n_frames - 1))
        if i == self.frame_idx:
            return
        self._stash_edits()
        self.frame_idx = i
        self._load_current(keep_frame=True)

    def _on_frame(self, e=None):
        if self._building or self.n_frames <= 1 or not self.items:
            return
        i = int(float(self.frame_scale.get()))
        if i == self.frame_idx:
            return
        self._stash_edits()
        self.frame_idx = i
        self._load_current(keep_frame=True)

    def _frame_from_entry(self, e=None):
        try:
            i = int(self.frame_ent.get())
        except ValueError:
            return
        i = max(0, min(i, self.n_frames - 1))
        self._stash_edits()
        self.frame_idx = i
        self._load_current(keep_frame=True)

    def do_suggest(self):
        """Jump to the largest-lung-area slice. Advisory only."""
        if not self.items: return
        path = self.items[self.idx][2]
        if self.n_frames <= 1:
            messagebox.showinfo("Single image", "This TIFF has only one slice.")
            return
        self.root.config(cursor="watch"); self.root.update()
        try:
            best, prof = suggest_slice(path, self.p, step=4)
        finally:
            self.root.config(cursor="")
        self.profile = prof
        self._stash_edits()
        self.frame_idx = best
        self._load_current(keep_frame=True)
        messagebox.showinfo("Suggested slice",
            f"Jumped to slice {best} (largest lung air area).\n\n"
            "ADVISORY ONLY. Scroll the mouse wheel over the image to check nearby "
            "slices and confirm this is your landmark (last slice before the liver).")

    def go_middle(self):
        if self.n_frames <= 1: return
        self._stash_edits()
        self.frame_idx = self.n_frames // 2
        self._load_current(keep_frame=True)

    def save_slice_tiff(self):
        """Export the current slice as a raw HU TIFF and add it to the file list.

        This replaces the ImageJ/Bio-Formats duplicate-and-save step: pick the
        slice here, save it, and it appears in the list ready to quantify.
        """
        if self.arr is None: return
        lab = self.items[self.idx][0]
        d = self._outdir()
        out = os.path.join(d, f"{lab}_slice{self.frame_idx}.tif")
        Image.fromarray(self.arr.astype(np.float32)).save(out)
        # auto-add to the list and jump to it
        if not any(it[2] == out for it in self.items):
            self.items.append((f"{lab}_s{self.frame_idx}", os.path.basename(out), out, 1))
            self._refresh_list()
            self.idx = len(self.items) - 1
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(self.idx)
            self.listbox.see(self.idx)
            self.count_lbl.config(
                text=f"{len(self.items)} TIFF(s): {sum(1 for i in self.items if i[3] > 1)} stack(s)")
            self._load_current()
        messagebox.showinfo("Saved",
            f"{os.path.basename(out)}\n\nAdded to the file list and selected — "
            "you can quantify it now.")

    def prev(self):
        if self.items and self.idx > 0:
            self.idx -= 1; self._load_current()

    def next(self):
        if self.items and self.idx < len(self.items) - 1:
            self.idx += 1; self._load_current()

    # ---------- editing ----------
    def _toggle_adv(self):
        if self.adv_var.get():
            self.adv_frame.pack(anchor="w", fill="x", pady=2)
        else:
            self.adv_frame.pack_forget()

    def _set_edit(self):
        self.edit_mode = self.edit_var.get()
        self.poly_pts = []

    def _push_undo(self):
        if self.arr is None: return
        self._undo.append((self.edit_add.copy(), self.edit_sub.copy()))
        if len(self._undo) > 40:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self):
        if not self._undo: return
        self._redo.append((self.edit_add.copy(), self.edit_sub.copy()))
        self.edit_add, self.edit_sub = self._undo.pop()
        self.recompute()

    def redo(self):
        if not self._redo: return
        self._undo.append((self.edit_add.copy(), self.edit_sub.copy()))
        self.edit_add, self.edit_sub = self._redo.pop()
        self.recompute()

    def undo_point(self):
        if self.poly_pts:
            self.poly_pts.pop(); self._draw()

    def clear_edits(self):
        if self.arr is None: return
        self._push_undo()
        self.edit_add = np.zeros(self.arr.shape, bool)
        self.edit_sub = np.zeros(self.arr.shape, bool)
        self.poly_pts = []
        self.recompute()

    def close_poly(self):
        if len(self.poly_pts) >= 3 and self.arr is not None:
            self._push_undo()
            pts = np.array(self.poly_pts)
            rr, cc = draw.polygon(pts[:, 0], pts[:, 1], self.arr.shape)
            if self.edit_mode == "poly_add":
                self.edit_add[rr, cc] = True; self.edit_sub[rr, cc] = False
            elif self.edit_mode == "poly_sub":
                self.edit_sub[rr, cc] = True; self.edit_add[rr, cc] = False
        self.poly_pts = []
        self.recompute()

    def _press(self, e):
        if self.arr is None or e.inaxes != self.ax or e.ydata is None: return
        if e.button == 3:            # right-click closes the polygon
            self.close_poly(); return
        if self.edit_mode.startswith("poly"):
            self.poly_pts.append((e.ydata, e.xdata)); self._draw()

    def _move(self, e):
        pass

    def _release(self, e):
        pass

    def _toggle_from_chk(self):
        self.show_lung = self.lung_chk.get()
        self.show_solid = self.solid_chk.get()
        self._draw()

    def toggle_lung(self):
        self.lung_chk.set(not self.lung_chk.get()); self._toggle_from_chk()

    def toggle_solid(self):
        self.solid_chk.set(not self.solid_chk.get()); self._toggle_from_chk()

    # ---------- compute ----------
    def _sync(self):
        self.p.boundary_mode = self.bnd_var.get()
        self.p.threshold_mode = self.thr_var.get()


    def recompute(self):
        if self.arr is None: return
        self._sync()
        res, masks = quantify(self.arr, self.p, self.edit_add, self.edit_sub)
        self.masks = masks
        lab = self.items[self.idx][0]
        res["_edited"] = bool(self.edit_add.any() or self.edit_sub.any())
        res["_frame"] = self.frame_idx
        key = lab if self.n_frames <= 1 else f"{lab}_s{self.frame_idx}"
        self.results[key] = res
        self.res = res
        self._draw()

    def _draw(self):
        if self.arr is None: return
        self.ax.clear(); self.ax.axis("off")
        base = np.clip((self.arr + 1350) / 1500, 0, 1)
        rgb = np.stack([base] * 3, axis=-1)
        if self.masks is not None:
            if self.show_lung:
                rgb[self.masks["lung"]] = [0.10, 0.10, 0.35]
            if self.show_solid:
                rgb[self.masks["solid"]] = [1.0, 0.2, 0.2]
        self.ax.imshow(rgb)
        if self.poly_pts:
            pts = np.array(self.poly_pts)
            self.ax.plot(pts[:, 1], pts[:, 0], "y.-", lw=1, ms=4)
        r = getattr(self, "res", None)
        if r:
            cov = r.get("rib_coverage", float("nan"))
            t = f"burden {r['burden_pct']:.1f}%  |  thr {r['threshold_used_hu']:.0f} HU  |  ribs {r['n_ribs']}"
            if self.n_frames > 1:
                t = f"slice {self.frame_idx}/{self.n_frames-1}   " + t
            hidden = []
            if not self.show_lung: hidden.append("lung")
            if not self.show_solid: hidden.append("solid")
            if hidden: t += f"   [{'+'.join(hidden)} hidden]"
            if r["warn"]: t += f"   ⚠ {r['warn']}"
            if cov == cov and cov < 0.85:
                t += f"   ⚠ GAP: lung covers only {100*cov:.0f}% of rib cage"
            self.ax.set_title(t, fontsize=10)
            covs = f"{100*cov:.0f}%" if cov == cov else "n/a"
            self.res_lbl.config(text=(
                f"lung  : {r['lung_area_mm2']:.2f} mm²\n"
                f"solid : {r['solid_area_mm2']:.2f} mm²\n"
                f"burden: {r['burden_pct']:.2f} %\n"
                f"thr   : {r['threshold_used_hu']:.1f} HU\n"
                f"ribs  : {r['n_ribs']}\n"
                f"ribcage cover: {covs}\n"
                f"edited: {'YES' if r.get('_edited') else 'no'}"))
        self.canvas.draw()

    # ---------- saving ----------
    def _outdir(self):
        d = os.path.join(getattr(self, "folder", "."), "lungquant_output")
        os.makedirs(d, exist_ok=True)
        return d

    def save_current(self):
        if self.arr is None or self.masks is None: return
        self._stash_edits()
        self.save_current_silent()
        tag = self._tag()
        messagebox.showinfo("Saved",
            f"{tag}_overlay.png   (picture)\n"
            f"{tag}_mask.tif      (0=bg 1=lung 2=solid)\n"
            f"{tag}_edits.tif     (your manual edits - reloadable)\n"
            f"{tag}_params.json   (settings)\n\nin {self._outdir()}")

    def save_all(self):
        """Save every file you have VIEWED, exactly as you left it (edits included).

        v7 fix: previously this reloaded each file (wiping the current edits) and
        jumped stacks to their middle slice, so it saved un-edited masks at the
        wrong slice. Now it saves the stored state for each viewed file+frame.
        """
        if not self.items:
            return
        self._stash_edits()                     # capture the slice you're on now
        cur_idx, cur_frame = self.idx, self.frame_idx
        # what have we actually viewed? -> anything with a stored edit state
        viewed = [(p, f) for (p, f) in self.edit_store.keys()]
        if not viewed:
            messagebox.showinfo("Nothing viewed",
                "Open the slices you want first — this saves what you've viewed.")
            return
        n = 0
        for path, frame in viewed:
            match = [i for i, it in enumerate(self.items) if it[2] == path]
            if not match:
                continue
            self.idx = match[0]
            self.frame_idx = frame
            self._load_current(keep_frame=True)   # restores stored edits
            self.save_current_silent()
            n += 1
        # restore where the user was
        self.idx, self.frame_idx = cur_idx, cur_frame
        self._load_current(keep_frame=True)
        messagebox.showinfo("Saved",
            f"Saved {n} slice(s) WITH your edits to\n{self._outdir()}")

    def _tag(self):
        lab = self.items[self.idx][0]
        return lab if self.n_frames <= 1 else f"{lab}_s{self.frame_idx}"

    def save_current_silent(self):
        """Write overlay PNG + label mask TIFF + editable edit-mask TIFF."""
        if self.arr is None or self.masks is None: return
        d = self._outdir(); tag = self._tag()
        base = np.clip((self.arr + 1350) / 1500, 0, 1)
        rgb = np.stack([base] * 3, axis=-1)
        rgb[self.masks["lung"]] = [0.10, 0.10, 0.35]
        rgb[self.masks["solid"]] = [1.0, 0.2, 0.2]
        Image.fromarray((rgb * 255).astype(np.uint8)).save(os.path.join(d, f"{tag}_overlay.png"))
        # label mask: 0=bg 1=lung 2=solid  (open in ImageJ, or re-load here)
        m = np.zeros(self.arr.shape, np.uint8)
        m[self.masks["lung"]] = 1; m[self.masks["solid"]] = 2
        Image.fromarray(m).save(os.path.join(d, f"{tag}_mask.tif"))
        # editable state: 0=none 1=added 2=removed  -> lets you resume editing later
        e = np.zeros(self.arr.shape, np.uint8)
        if self.edit_add is not None:
            e[self.edit_add] = 1
            e[self.edit_sub] = 2
        Image.fromarray(e).save(os.path.join(d, f"{tag}_edits.tif"))
        # per-slice settings
        with open(os.path.join(d, f"{tag}_params.json"), "w") as fh:
            json.dump({k: getattr(self.p, k) for k in self.p.__dataclass_fields__}, fh, indent=2)

    def run_batch(self):
        """Process every scan in the loaded list with the CURRENT settings.

        For stacks it uses the slice you are on (same index) unless "use middle"
        is chosen; it CANNOT know your liver landmark per animal, so review the
        QC overlays and the ribcage_coverage column afterwards.
        """
        if not self.items:
            messagebox.showinfo("No files", "Open a folder first."); return
        stacks = [it for it in self.items if it[3] > 1]
        choice = "current"
        if stacks:
            ans = messagebox.askyesnocancel(
                "Stacks found",
                f"{len(stacks)} of {len(self.items)} files are stacks.\n\n"
                "YES  = use the MIDDLE slice of each stack\n"
                "NO   = use the same slice index you're on now "
                f"(slice {self.frame_idx})\n"
                "CANCEL = abort\n\n"
                "Neither can detect your liver landmark per animal — review the QC "
                "overlays afterwards.")
            if ans is None:
                return
            choice = "middle" if ans else "current"

        d = self._outdir()
        rows, n_flag = [], 0
        prog = tk.Toplevel(self.root); prog.title("Batch")
        lbl = ttk.Label(prog, text="starting..."); lbl.pack(padx=20, pady=10)
        bar = ttk.Progressbar(prog, length=340, maximum=len(self.items)); bar.pack(padx=20, pady=10)
        prog.update()

        for i, (lab, fn, path, nf) in enumerate(self.items):
            lbl.config(text=f"{i+1}/{len(self.items)}  {lab}"); bar["value"] = i; prog.update()
            try:
                fi = (nf // 2) if (nf > 1 and choice == "middle") else (self.frame_idx if nf > 1 else 0)
                fi = max(0, min(fi, max(nf - 1, 0)))
                im = Image.open(path)
                try: im.seek(fi)
                except Exception: pass
                a = np.asarray(im, dtype=np.float32)
                if a.ndim == 3: a = a[..., 0]
                # reuse stored manual edits if the user made any for this file+frame
                ea, es = self.edit_store.get((path, fi), (None, None))
                res, masks = quantify(a, self.p, ea, es)
                cov = res.get("rib_coverage", float("nan"))
                flag = (cov == cov and cov < 0.85)
                n_flag += flag
                # QC overlay
                base = np.clip((a + 1350) / 1500, 0, 1)
                rgb = np.stack([base] * 3, axis=-1)
                rgb[masks["lung"]] = [0.10, 0.10, 0.35]
                rgb[masks["solid"]] = [1.0, 0.2, 0.2]
                suffix = "_REVIEW" if flag else ""
                Image.fromarray((rgb * 255).astype(np.uint8)).save(
                    os.path.join(d, f"{lab}_s{fi}_overlay{suffix}.png"))
                mm = np.zeros(a.shape, np.uint8)
                mm[masks["lung"]] = 1; mm[masks["solid"]] = 2
                Image.fromarray(mm).save(os.path.join(d, f"{lab}_s{fi}_mask.tif"))
                rows.append([lab, fi, f"{res['lung_area_mm2']:.4f}", f"{res['solid_area_mm2']:.4f}",
                             f"{res['burden_pct']:.3f}", f"{res['threshold_used_hu']:.1f}",
                             res["n_ribs"], f"{cov:.3f}" if cov == cov else "",
                             "YES" if (ea is not None and ea.any()) else "",
                             "REVIEW" if flag else ""])
            except Exception as ex:
                rows.append([lab, "", "ERROR", str(ex)[:40], "", "", "", "", "", "ERROR"])
        prog.destroy()

        # config + csv
        with open(os.path.join(d, "batch_config.json"), "w") as fh:
            json.dump({k: getattr(self.p, k) for k in self.p.__dataclass_fields__}, fh, indent=2)
        csv_path = os.path.join(d, "batch_results.csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample", "slice", "lung_area_mm2", "solid_area_mm2", "burden_pct",
                        "threshold_used_hu", "n_ribs", "ribcage_coverage",
                        "manually_edited", "needs_review"])
            w.writerows(rows)
        messagebox.showinfo("Batch done",
            f"{len(rows)} scans -> {csv_path}\n\n"
            f"{n_flag} flagged for review (ribcage coverage < 85%); their overlays "
            "are named *_REVIEW.png.\n\nAlways check the overlays before using the numbers.")

    # ---------- reproducibility: settings & sessions ----------
    def save_settings(self):
        """Export just the parameters as .json (share/reuse across sessions)."""
        out = filedialog.asksaveasfilename(defaultextension=".json",
                                           initialfile="lung_settings.json",
                                           filetypes=[("JSON", "*.json")])
        if not out: return
        with open(out, "w") as fh:
            json.dump({"_tool_version": __version__,
                       **{k: getattr(self.p, k) for k in self.p.__dataclass_fields__}},
                      fh, indent=2)
        messagebox.showinfo("Saved", f"Settings written to\n{out}")

    def load_settings(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not path: return
        try:
            with open(path) as fh:
                d = json.load(fh)
        except Exception as ex:
            messagebox.showerror("Bad file", str(ex)); return
        for k, v in d.items():
            if k in self.p.__dataclass_fields__:
                setattr(self.p, k, v)
        self._refresh_widgets_from_params()
        self.recompute()
        messagebox.showinfo("Loaded", f"Settings loaded from\n{os.path.basename(path)}")

    def _refresh_widgets_from_params(self):
        """Push Params back into the sliders/entries/radios after a load."""
        self._building = True
        try:
            for key, (ev, sv, typ, _s) in self.entries.items():
                v = getattr(self.p, key)
                ev.set(str(v)); sv.set(float(v))
            self.bnd_var.set(self.p.boundary_mode)
            self.thr_var.set(self.p.threshold_mode)
        finally:
            self._building = False

    def save_session(self):
        """Save settings + every manual edit + the file list into one .lqs file.

        Reopen it later and everything is exactly as you left it — this is what
        makes a run reproducible (and re-editable).
        """
        if not self.items:
            messagebox.showinfo("Nothing", "Open some files first."); return
        self._stash_edits()
        out = filedialog.asksaveasfilename(defaultextension=".lqs",
                                           initialfile="session.lqs",
                                           filetypes=[("Lung session", "*.lqs")])
        if not out: return
        edits = {}
        for (path, frame), (a, s) in self.edit_store.items():
            if a.any() or s.any():
                edits[f"{path}||{frame}"] = {
                    "shape": list(a.shape),
                    "add": np.flatnonzero(a).astype(np.int32).tolist(),
                    "sub": np.flatnonzero(s).astype(np.int32).tolist(),
                }
        blob = {
            "_tool_version": __version__,
            "params": {k: getattr(self.p, k) for k in self.p.__dataclass_fields__},
            "files": [{"label": l, "name": n, "path": p_, "frames": f} for l, n, p_, f in self.items],
            "edits": edits,
            "results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                        for k, v in self.results.items()},
        }
        import gzip
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            json.dump(blob, fh)
        messagebox.showinfo("Session saved",
            f"{os.path.basename(out)}\n\n"
            f"{len(self.items)} file(s), {len(edits)} edited slice(s), all settings.")

    def load_session(self):
        path = filedialog.askopenfilename(filetypes=[("Lung session", "*.lqs"), ("All", "*.*")])
        if not path: return
        import gzip
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                blob = json.load(fh)
        except Exception as ex:
            messagebox.showerror("Bad session", str(ex)); return
        for k, v in blob.get("params", {}).items():
            if k in self.p.__dataclass_fields__:
                setattr(self.p, k, v)
        missing = []
        items = []
        for d in blob.get("files", []):
            if os.path.exists(d["path"]):
                items.append((d["label"], d["name"], d["path"], d["frames"]))
            else:
                missing.append(d["name"])
        if not items:
            messagebox.showerror("No files",
                "None of the files in this session were found on disk."); return
        self.items = items
        self._refresh_list()
        self.edit_store = {}
        for key, e in blob.get("edits", {}).items():
            p_, fr = key.rsplit("||", 1)
            shape = tuple(e["shape"])
            a = np.zeros(shape, bool).ravel(); a[np.array(e["add"], dtype=np.int64)] = True
            s = np.zeros(shape, bool).ravel(); s[np.array(e["sub"], dtype=np.int64)] = True
            self.edit_store[(p_, int(fr))] = (a.reshape(shape), s.reshape(shape))
        self.folder = os.path.dirname(items[0][2])
        self.idx = 0
        self._refresh_widgets_from_params()
        self._after_list_change()
        msg = f"Loaded {len(items)} file(s) and {len(self.edit_store)} edited slice(s)."
        if missing:
            msg += f"\n\n{len(missing)} file(s) not found on disk:\n" + "\n".join(missing[:5])
        messagebox.showinfo("Session loaded", msg)

    def load_mask_edits(self):
        """Re-load a previously saved *_edits.tif to continue editing that slice."""
        if self.arr is None:
            messagebox.showinfo("No image", "Load an image first."); return
        path = filedialog.askopenfilename(
            title="Open a saved *_edits.tif",
            filetypes=[("Edit mask", "*_edits.tif"), ("TIFF", "*.tif"), ("All", "*.*")])
        if not path: return
        try:
            e = np.asarray(Image.open(path))
        except Exception as ex:
            messagebox.showerror("Bad file", str(ex)); return
        if e.shape != self.arr.shape:
            messagebox.showerror("Size mismatch",
                f"Edit mask is {e.shape}, image is {self.arr.shape}."); return
        self._push_undo()
        self.edit_add = (e == 1)
        self.edit_sub = (e == 2)
        self.recompute()
        messagebox.showinfo("Loaded",
            f"Restored {int((e==1).sum())} added and {int((e==2).sum())} removed pixels.")

    def export_csv(self):
        """Export ONLY the rows for the files selected in the list.

        (Select several with Ctrl-click / Shift-click. With nothing selected, the
        current image only.)
        """
        if not self.results:
            messagebox.showinfo("Nothing", "No slices measured yet."); return
        sel = list(self.listbox.curselection()) or [self.idx]
        want = set()
        for i in sel:
            if i < 0 or i >= len(self.items):
                continue
            lab, _fn, _p, nf = self.items[i]
            for k in self.results:
                if k == lab or k.startswith(lab + "_s"):
                    want.add(k)
        if not want:
            messagebox.showinfo("Nothing selected",
                "The selected file(s) have no measurements yet. View them first.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".csv",
                                           initialfile="tumor_burden_results.csv")
        if not out: return
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample", "slice", "lung_area_mm2", "solid_area_mm2", "burden_pct",
                        "threshold_used_hu", "n_ribs", "ribcage_coverage",
                        "manually_edited", "lung_px", "solid_px"])
            for k, r in self.results.items():
                if k not in want:
                    continue
                cov = r.get("rib_coverage", float("nan"))
                w.writerow([k, r.get("_frame", 0),
                            f"{r['lung_area_mm2']:.4f}", f"{r['solid_area_mm2']:.4f}",
                            f"{r['burden_pct']:.3f}", f"{r['threshold_used_hu']:.1f}",
                            r["n_ribs"], f"{cov:.3f}" if cov == cov else "",
                            "YES" if r.get("_edited") else "",
                            r["lung_px"], r["solid_px"]])
        messagebox.showinfo("Exported", f"Wrote {len(want)} selected row(s) to\n{out}")


def _startup_check():
    missing = []
    for mod, pipname in [("numpy", "numpy"), ("scipy", "scipy"), ("skimage", "scikit-image"),
                         ("PIL", "pillow"), ("matplotlib", "matplotlib")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pipname)
    if missing:
        print("ERROR: missing packages: " + ", ".join(missing), file=sys.stderr)
        print("Install:\n    python -m pip install " + " ".join(missing), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    _startup_check()
    print(f"uCT Lung Quant Tool v{__version__}")
    if _HAS_DND:
        root = TkinterDnD.Tk()
        print("  drag & drop enabled")
    else:
        root = tk.Tk()
        print("  (drag & drop off - install with:  python -m pip install tkinterdnd2)")
    root.geometry("1450x860")
    LungTool(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()

#!/usr/bin/env python3
"""
Slice-to-Volume Registration with Coarse-to-Fine Plane Search using MatchAnything-ROMA

What this script does (fast & practical):
  • Extracts the EOSIN channel from your histology H&E RGB and converts to 16-bit grayscale.
  • Normalizes the tomographic volume per your spec: clip [0.01, 99.99] percentiles → z-score → clip [-3, 3] → 16-bit.
  • Builds a **coarse** in-plane downsampled copy of the volume at a **user-selected pixel size** (e.g., 8 µm) and resamples histology to both coarse and native volume resolutions.
  • Coarse plane search @ **coarse pixel size**: user-tunable pitch/roll ranges and steps, Z step, thin slab resliced with NEAREST (no averaging).
    - Uses **MatchAnything ROMA** (via your repo modules) with **ransac_affine** to score each candidate by inlier count.
    - Keeps top-K (default 5) candidates.
  • Refinement @ **coarse pixel size** around top candidates: user-tunable step/window in deg & Z.
  • Finalization @ **native volume pixel size**: reslice best plane, compute robust **affine** again (ROMA + RANSAC).
  • Outputs:
    - Forward and inverse 2D affine transforms (plane→histology and histology→plane) at **volume** and **histology-native** pixel sizes.
    - A 2D projection of the co-registered tomo slab **warped into the histology native frame** as 16-bit TIFF.

It uses your MatchAnything environment if available (imports from your repo), with graceful fallbacks:
  1) MatchAnything-ROMA (preferred), else
  2) pip `roma` library if installed, else
  3) OpenCV SIFT/ORB.

Usage (example)
---------------
CUDA_VISIBLE_DEVICES=0 \
python 2Dto3D_MatchAnything_coRegistration.py \
  --hist_rgb /path/HnE_rgb.tif \
  --hist_um 0.5 \
  --vol_dir /path/pc_tomo_tiff_series/ \
  --vol_um_xy 4.0 \
  --vol_um_z 4.0 \
  --coarse_um 8.0 \
  --pitch_min -45 --pitch_max 45 --roll_min -45 --roll_max 45 \
  --coarse_step_deg 5 --coarse_step_z 10 \
  --refine_step_deg 2 --refine_step_z 2 --refine_window_deg 5 --refine_window_z 10 \
  --out_dir /path/out/ \
  --roma_repo_root /path/to/MatchAnything/repo \
  --roma_cfg configs/models/roma_model.py \
  --roma_ckpt weights/matchanything_roma.ckpt \
  --imgresize 1216 \
  --keep_top 5 \
  --plot_top_coarse 3 --plot_top_refine 1

Notes
-----
• Coarse & refine stages reslice **thin slabs** with nearest neighbor (as requested). No averaging/MIP during search.
• All plane images are matched against the **coarse** or **native volume**-resolution histology respectively.
• Final histology-native warp uses a direct affine mapping with optional **tiled warping** to avoid OpenCV size limits.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Tuple, Optional

import numpy as np
import tifffile as tiff

# Optional deps
try:
    import zarr
    from numcodecs import Blosc
except Exception:
    zarr = None
try:
    import cv2
except Exception:
    cv2 = None

# -----------------------------
# Matchers: prefer your MatchAnything ROMA, else pip `roma`, else OpenCV
# -----------------------------
class MatcherBackend:
    MATCHANYTHING_ROMA = 'matchanything_roma'
    ROMA_PIP = 'roma_pip'
    OPENCV = 'opencv'


class MatchAnythingROMA:
    """Wrapper around your PL_LoFTR matcher (ROMA variant).
    Requires your repo on PYTHONPATH. Falls back if imports fail.
    """
    def __init__(self, repo_root: Optional[str], cfg_path: Optional[str], ckpt_path: Optional[str], imgresize: int, fp16: bool=True, thr_px: float=3.0, method: str='matchanything_roma'):
        self.backend = MatcherBackend.MATCHANYTHING_ROMA
        self.imgresize = int(imgresize)
        self.thr_px = float(thr_px)
        self.fp16 = bool(fp16)
        self.valid = False
        try:
            if repo_root:
                sys.path.append(str(Path(repo_root).resolve()))
            from src.lightning.lightning_loftr import PL_LoFTR
            from src.config.default import get_cfg_defaults
            self._PL_LoFTR = PL_LoFTR
            self._get_cfg_defaults = get_cfg_defaults
            self.device = 'cuda'
            # Build config like in your examples
            cfg = self._get_cfg_defaults()
            if cfg_path:
                cfg.merge_from_file(cfg_path)
            # Follow roma_model.py defaults you shared
            cfg.DATASET.RESIZE_BY_STRETCH = True
            cfg.ROMA.RESIZE_BY_STRETCH = True
            cfg.LOFTR.FP16 = bool(fp16)
            # Instantiate matcher
            cfg.METHOD = method
            self.matcher = self._PL_LoFTR(cfg, pretrained_ckpt=ckpt_path, test_mode=True).matcher
            self.matcher.eval().cuda()
            self.valid = True
        except Exception as e:
            self.err = e
            self.valid = False

    def _prep_tensor_pair(self, img0_u16: np.ndarray, img1_u16: np.ndarray):
        # Stretch-resize both to (imgresize, imgresize) as in your eval script
        H0, W0 = img0_u16.shape
        H1, W1 = img1_u16.shape
        if cv2 is None:
            raise RuntimeError('OpenCV is required for resizing in ROMA backend')
        img0 = cv2.resize(img0_u16, (self.imgresize, self.imgresize), interpolation=cv2.INTER_AREA)
        img1 = cv2.resize(img1_u16, (self.imgresize, self.imgresize), interpolation=cv2.INTER_AREA)
        # Normalize to [0,1]
        f0 = (img0.astype(np.float32) / 65535.0)
        f1 = (img1.astype(np.float32) / 65535.0)
        # Build grayscale (1C) + fake-RGB (3C) tensors like the repo's eval expects
        t0_1 = f0[None, None]  # [1,1,H,W]
        t1_1 = f1[None, None]
        t0_3 = np.repeat(f0[None, None], 3, axis=1)  # [1,3,H,W]
        t1_3 = np.repeat(f1[None, None], 3, axis=1)
        import torch
        batch = {
            'image0': torch.from_numpy(t0_1).cuda(non_blocking=True),     # plane (gray)
            'image1': torch.from_numpy(t1_1).cuda(non_blocking=True),     # hist (gray)
            'image0_rgb_origin': torch.from_numpy(t0_3).cuda(non_blocking=True),  # plane (RGB-origin)
            'image1_rgb_origin': torch.from_numpy(t1_3).cuda(non_blocking=True),  # hist (RGB-origin)
        }
        # Keep scale mappings to undo stretch when forming affine in original coords
        S0 = np.diag([W0 / self.imgresize, H0 / self.imgresize, 1.0]).astype(np.float32)
        S1 = np.diag([W1 / self.imgresize, H1 / self.imgresize, 1.0]).astype(np.float32)
        return batch, S0, S1

    def match_affine(self, plane_u16: np.ndarray, hist_u16: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        if not self.valid:
            return 0, None
        import torch
        with torch.no_grad():
            with torch.autocast(enabled=self.fp16, device_type='cuda'):
                batch, S0, S1 = self._prep_tensor_pair(plane_u16, hist_u16)
                self.matcher(batch)
                mkpts0 = batch['mkpts0_f'].detach().cpu().numpy()
                mkpts1 = batch['mkpts1_f'].detach().cpu().numpy()
        if mkpts0.shape[0] < 3:
            return 0, None
        # Estimate affine in resized space, then map back to original by A_orig = S1 * A_resized * S0^{-1}
        A_resized, inliers = cv2.estimateAffine2D(mkpts0, mkpts1, ransacReprojThreshold=self.thr_px, maxIters=5000, confidence=0.999)
        if A_resized is None:
            return 0, None
        inl = int(inliers.sum()) if inliers is not None else 0
        A3 = np.eye(3, dtype=np.float32)
        A3[:2, :3] = A_resized
        A_orig = (S1 @ A3 @ np.linalg.inv(S0))[:2, :3]
        return inl, A_orig.astype(np.float32)


class RomaPip:
    def __init__(self, max_features: int=5000, thr_px: float=2.0):
        self.backend = MatcherBackend.ROMA_PIP
        self.thr_px = float(thr_px)
        try:
            import torch, roma
            self.roma = roma.RoMa().eval().cuda()
            self.torch = torch
            self.valid = True
        except Exception as e:
            self.valid = False
            self.err = e

    def _to_tensor(self, img_u16: np.ndarray):
        t = (img_u16.astype(np.float32) / 65535.0)[None, None]
        return self.torch.from_numpy(t).cuda(non_blocking=True)

    def match_affine(self, plane_u16: np.ndarray, hist_u16: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        if not self.valid:
            return 0, None
        with self.torch.no_grad():
            flow_h2p = self.roma(self._to_tensor(hist_u16), self._to_tensor(plane_u16))  # hist→plane
            # Sample sparse grid
            H, W = hist_u16.shape
            n = min(5000, (H*W)//16)
            rng = np.random.default_rng(0)
            ys = rng.integers(0, H, size=n)
            xs = rng.integers(0, W, size=n)
            pts_hist = np.stack([xs, ys], axis=1).astype(np.float32)
            # Bilinear sample flow
            grid = self.torch.from_numpy(np.stack([(pts_hist[:,0]/(W-1))*2-1, (pts_hist[:,1]/(H-1))*2-1], axis=1)).float().cuda()[None,None]
            fx = self.torch.nn.functional.grid_sample(flow_h2p[:,0:1], grid, align_corners=False).view(-1).cpu().numpy()
            fy = self.torch.nn.functional.grid_sample(flow_h2p[:,1:2], grid, align_corners=False).view(-1).cpu().numpy()
            pts_plane = (pts_hist + np.stack([fx, fy], axis=1)).astype(np.float32)
            A, inliers = cv2.estimateAffine2D(pts_plane, pts_hist, ransacReprojThreshold=self.thr_px, maxIters=5000, confidence=0.999)
            if A is None:
                return 0, None
            inl = int(inliers.sum()) if inliers is not None else 0
            return inl, A.astype(np.float32)


class OpenCVLocal:
    def __init__(self, max_features: int=5000, thr_px: float=2.0):
        self.backend = MatcherBackend.OPENCV
        self.thr_px = float(thr_px)
        if cv2 is None:
            raise RuntimeError('OpenCV not available')
        if hasattr(cv2, 'SIFT_create'):
            self.det = cv2.SIFT_create(nfeatures=max_features)
            self.norm = cv2.NORM_L2
        else:
            self.det = cv2.ORB_create(nfeatures=max_features)
            self.norm = cv2.NORM_HAMMING
        self.flann = None
        if self.norm == cv2.NORM_L2:
            index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=64)
            self.flann = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            self.bf = cv2.BFMatcher(self.norm, crossCheck=True)

    def match_affine(self, plane_u16: np.ndarray, hist_u16: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        g0 = (plane_u16/257).astype(np.uint8)
        g1 = (hist_u16/257).astype(np.uint8)
        k0, d0 = self.det.detectAndCompute(g0, None)
        k1, d1 = self.det.detectAndCompute(g1, None)
        if d0 is None or d1 is None:
            return 0, None
        if self.flann is not None:
            matches = self.flann.knnMatch(d0, d1, k=2)
            good = [m for m,n in matches if m.distance < 0.7*n.distance]
            pts0 = np.array([k0[m.queryIdx].pt for m in good], np.float32)
            pts1 = np.array([k1[m.trainIdx].pt for m in good], np.float32)
        else:
            matches = self.bf.match(d0, d1)
            pts0 = np.array([k0[m.queryIdx].pt for m in matches], np.float32)
            pts1 = np.array([k1[m.trainIdx].pt for m in matches], np.float32)
        if len(pts0) < 3:
            return 0, None
        A, inliers = cv2.estimateAffine2D(pts0, pts1, ransacReprojThreshold=self.thr_px, maxIters=5000, confidence=0.999)
        if A is None:
            return 0, None
        inl = int(inliers.sum()) if inliers is not None else 0
        return inl, A.astype(np.float32)


# -----------------------------
# Image & volume utilities
# -----------------------------
try:
    from skimage import color, exposure
except Exception:
    color = None
    exposure = None


def ensure_dir(p: str|Path) -> Path:
    p = Path(p); p.mkdir(parents=True, exist_ok=True); return p


def percentile_clip_zscore_uint16(vol: np.ndarray, lo=0.01, hi=99.99) -> np.ndarray:
    flat = vol.reshape(-1)
    n = flat.size
    if n > 10_000_000:
        idx = np.random.default_rng(42).choice(n, 10_000_000, replace=False)
        samp = flat[idx]
    else:
        samp = flat
    lo_v, hi_v = np.percentile(samp, [lo, hi])
    volc = np.clip(vol, lo_v, hi_v)
    mu = volc.mean(); sigma = volc.std() + 1e-8
    zn = np.clip((volc - mu)/sigma, -3.0, 3.0)
    zn01 = (zn + 3.0)/6.0
    return np.round(zn01*65535.0).astype(np.uint16)


def load_histology_eosin_16bit(path_rgb: str|Path) -> np.ndarray:
    rgb = tiff.imread(str(path_rgb))
    if rgb.ndim!=3 or rgb.shape[-1] not in (3,4):
        raise ValueError('Expected RGB/RGBA histology image')
    if rgb.shape[-1]==4:
        rgb = rgb[...,:3]
    if rgb.dtype!=np.uint8:
        if exposure:
            rgb8 = exposure.rescale_intensity(rgb, in_range='image', out_range=(0,255)).astype(np.uint8)
        else:
            rgb8 = (255.0*(rgb-rgb.min())/(rgb.max()-rgb.min()+1e-8)).astype(np.uint8)
    else:
        rgb8 = rgb
    if color is not None:
        rgbf = (rgb8.astype(np.float32)+1e-6)/255.0
        hed = color.separate_stains(rgbf, color.hed_from_rgb)
        eos = hed[...,1]
        e = eos - np.percentile(eos, 0.5)
        e = e/(np.percentile(eos,99.5)-np.percentile(eos,0.5)+1e-8)
        e = np.clip(e,0,1)
        return np.round(e*65535.0).astype(np.uint16)
    else:
        gray = (0.299*rgb8[...,0]+0.587*rgb8[...,1]+0.114*rgb8[...,2]).astype(np.float32)
        lo, hi = np.percentile(gray,[0.5,99.5])
        g = np.clip((gray-lo)/(hi-lo+1e-8),0,1)
        return np.round(g*65535.0).astype(np.uint16)


def resample_to_pixel_size(img: np.ndarray, src_um: float, dst_um: float, method: str='area') -> np.ndarray:
    if abs(src_um-dst_um) < 1e-9:
        return img
    scale = src_um/dst_um
    new_w = int(round(img.shape[1]*scale)); new_h = int(round(img.shape[0]*scale))
    if cv2 is None:
        yy = np.linspace(0, img.shape[0]-1, new_h)
        xx = np.linspace(0, img.shape[1]-1, new_w)
        xi, yi = np.meshgrid(xx, yy)
        xi = np.clip(np.round(xi).astype(int),0,img.shape[1]-1)
        yi = np.clip(np.round(yi).astype(int),0,img.shape[0]-1)
        return img[yi, xi]
    interp = cv2.INTER_AREA if method=='area' else cv2.INTER_NEAREST
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def read_tiff_series_as_array(folder: str|Path, pattern: Optional[str]=None) -> np.ndarray:
    folder = Path(folder)
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in ('.tif','.tiff')])
    if pattern:
        import fnmatch
        files = [p for p in files if fnmatch.fnmatch(p.name, pattern)]
    if not files:
        raise FileNotFoundError(f'No TIFF files in {folder}')
    s = tiff.imread(str(files[0]))
    z = len(files); h, w = s.shape[:2]
    vol = np.empty((z,h,w), dtype=s.dtype)
    for i,f in enumerate(files):
        vol[i] = tiff.imread(str(f))
    return vol


def resample_volume_inplane_area(vol: np.ndarray, scale_xy: float) -> np.ndarray:
    """Downsample [Z,H,W] volume in-plane by scale_xy (0<scale_xy<=1) using cv2.INTER_AREA per-slice."""
    assert 0 < scale_xy <= 1.0
    z, h, w = vol.shape
    nh, nw = max(1, int(round(h*scale_xy))), max(1, int(round(w*scale_xy)))
    out = np.empty((z, nh, nw), dtype=vol.dtype)
    for i in range(z):
        out[i] = cv2.resize(vol[i], (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def build_normalized_and_coarse(vol_in: np.ndarray, out_dir: Path, vol_um_xy: float, coarse_um: float) -> Tuple[Path, Path]:
    """Normalize native volume and build a **coarse** in-plane downsampled copy.
    Saves as Zarr for streaming. Returns (path_native, path_coarse).
    """
    if zarr is None:
        raise RuntimeError('zarr is required for efficient on-disk arrays. Please install zarr and numcodecs.')
    out_dir = ensure_dir(out_dir)
    z, h, w = vol_in.shape

    print(f'Normalizing native volume (percentile clip → z-score → clip [-3,3] → uint16)...')
    vol_norm = percentile_clip_zscore_uint16(vol_in)

    compressor = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
    zn_path = out_dir / 'volume_native.zarr'
    if zn_path.exists():
        import shutil; shutil.rmtree(zn_path)
    zn = zarr.open(zn_path, mode='w', shape=vol_norm.shape, chunks=(1, 512, 512), dtype=np.uint16, compressor=compressor)
    for i in range(z):
        zn[i] = vol_norm[i]
        if (i % 10) == 0:
            print(f'  wrote native slice {i+1}/{z}')

    # Build coarse by in-plane downsampling to the requested coarse_um
    if coarse_um <= vol_um_xy:
        raise ValueError('coarse_um must be > vol_um_xy')
    scale_xy = vol_um_xy / coarse_um  # e.g., 4→8 µm => 0.5
    print(f'Building coarse volume by in-plane area-resize (scale={scale_xy:.3f}) ...')
    vol_coarse = resample_volume_inplane_area(vol_norm, scale_xy)
    zc_path = out_dir / 'volume_coarse.zarr'
    if zc_path.exists():
        import shutil; shutil.rmtree(zc_path)
    zc = zarr.open(zc_path, mode='w', shape=vol_coarse.shape, chunks=(1, 512, 512), dtype=np.uint16, compressor=compressor)
    for i in range(z):
        zc[i] = vol_coarse[i]
        if (i % 10) == 0:
            print(f'  wrote coarse slice {i+1}/{z}')

    return zn_path, zc_path

# -----------------------------
# Plane geometry & nearest-neighbor reslice
# -----------------------------
@dataclass
class PlaneParams:
    pitch_deg: float
    roll_deg: float
    z_index: int


def rotation_matrix_rx_ry(pitch_deg: float, roll_deg: float) -> np.ndarray:
    rx = math.radians(pitch_deg); ry = math.radians(roll_deg)
    c1,s1 = math.cos(rx), math.sin(rx)
    c2,s2 = math.cos(ry), math.sin(ry)
    Rx = np.array([[1,0,0],[0,c1,-s1],[0,s1,c1]], np.float32)
    Ry = np.array([[c2,0,s2],[0,1,0],[-s2,0,c2]], np.float32)
    return Ry @ Rx


def reslice_plane_nearest(vol: np.ndarray, params: PlaneParams, out_hw: Tuple[int,int], center: Optional[Tuple[float,float,float]]=None) -> np.ndarray:
    zdim,h,w = vol.shape; H,W = out_hw
    if center is None:
        cx,cy,cz = (w-1)/2.0, (h-1)/2.0, (zdim-1)/2.0
    else:
        cx,cy,cz = center
    R = rotation_matrix_rx_ry(params.pitch_deg, params.roll_deg)
    ex = R @ np.array([1.0,0.0,0.0], np.float32)
    ey = R @ np.array([0.0,1.0,0.0], np.float32)
    O = np.array([0.0,0.0,float(params.z_index)-cz], np.float32)
    uu = (np.arange(W, dtype=np.float32) - W/2.0)
    vv = (np.arange(H, dtype=np.float32) - H/2.0)
    U,V = np.meshgrid(uu, vv)
    X = O[0] + ex[0]*U + ey[0]*V + cx
    Y = O[1] + ex[1]*U + ey[1]*V + cy
    Z = O[2] + ex[2]*U + ey[2]*V + cz
    xi = np.clip(np.rint(X).astype(np.int32), 0, w-1)
    yi = np.clip(np.rint(Y).astype(np.int32), 0, h-1)
    zi = np.clip(np.rint(Z).astype(np.int32), 0, zdim-1)
    return vol[zi, yi, xi].astype(np.uint16)

# -----------------------------
# Search & refinement orchestration
# -----------------------------
@dataclass
class Candidate:
    params: PlaneParams
    inliers: int
    affine_2x3: Optional[np.ndarray]


def evaluate_candidates(vol: np.ndarray, hist: np.ndarray, params_list: List[PlaneParams], matcher) -> List[Candidate]:
    H,W = hist.shape
    out: List[Candidate] = []
    for i,p in enumerate(params_list):
        slab = reslice_plane_nearest(vol, p, (H,W))
        inl, A = matcher.match_affine(slab, hist)
        out.append(Candidate(p, inl, A))
        if (i%10)==0:
            print(f'  cand {i+1}/{len(params_list)} → inliers={inl}')
    out.sort(key=lambda c: c.inliers, reverse=True)
    return out

# -----------------------------
# Final warping to histology native (tiled if huge)
# -----------------------------

def invert_affine_2x3(A: np.ndarray) -> np.ndarray:
    M = np.eye(3, np.float32); M[:2,:3]=A; Minv=np.linalg.inv(M); return Minv[:2,:3]


def warp_affine_tiled(src_u16: np.ndarray, A_src_to_dst: np.ndarray, out_shape: Tuple[int,int], tile: int = 8192) -> np.ndarray:
    H, W = out_shape
    out = np.zeros((H, W), dtype=np.uint16)
    for y0 in range(0, H, tile):
        h = min(tile, H - y0)
        for x0 in range(0, W, tile):
            w = min(tile, W - x0)
            M = A_src_to_dst.copy()
            M[0, 2] -= x0
            M[1, 2] -= y0
            patch = cv2.warpAffine(src_u16, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[y0:y0+h, x0:x0+w] = patch
    return out


def warp_plane_to_hist_native_direct(plane_native_res: np.ndarray, A_plane_to_hist_native_res: np.ndarray, hist_native_shape: Tuple[int, int]) -> np.ndarray:
    """Warp plane image (at native *volume* resolution) directly to the histology native canvas using a 2x3 affine.
    Falls back to tiled warping if dimensions are too large for OpenCV's single-call warp.
    """
    Hn, Wn = hist_native_shape
    if max(Hn, Wn) >= 32760 or max(plane_native_res.shape) >= 32760:
        return warp_affine_tiled(plane_native_res, A_plane_to_hist_native_res, (Hn, Wn), tile=8192)
    return cv2.warpAffine(plane_native_res, A_plane_to_hist_native_res, (Wn, Hn), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

# -----------------------------
# Plotting utilities
# -----------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _to_uint8_vis(img_u16: np.ndarray) -> np.ndarray:
    # percentile stretch to [0,255] for visualization only
    lo, hi = np.percentile(img_u16, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    x = np.clip((img_u16.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return (x * 255.0 + 0.5).astype(np.uint8)


def save_match_plot(hist: np.ndarray, plane: np.ndarray, pts_hist: np.ndarray, pts_plane: np.ndarray, inlier_mask: Optional[np.ndarray], out_path: Path, title: str):
    """Save a side-by-side plot with lines connecting matched points (inliers emphasized)."""
    H, W = hist.shape
    Hp, Wp = plane.shape
    # Make canvases same height by simple resize if needed
    if Hp != H:
        plane_vis = cv2.resize(plane, (Wp, H), interpolation=cv2.INTER_AREA)
        scale_y = H / Hp
        pts_plane = pts_plane.copy(); pts_plane[:,1] *= scale_y
        Hp = H
    else:
        plane_vis = plane
    hist8  = _to_uint8_vis(hist)
    plane8 = _to_uint8_vis(plane_vis)
    canvas = np.zeros((H, W + Wp, 3), dtype=np.uint8)
    canvas[:H, :W, 0] = hist8
    canvas[:H, :W, 2] = hist8  # magenta-ish tint on left
    canvas[:H, W:W+Wp, 1] = plane8  # green tint on right

    # Shift plane points by W in x for concatenation
    pts_hist = pts_hist.reshape(-1,2)
    pts_plane = pts_plane.reshape(-1,2)
    pts_plane_shift = pts_plane.copy(); pts_plane_shift[:,0] += W

    # Draw lines
    fig, ax = plt.subplots(figsize=(10, 10*H/max(1,W)))
    ax.imshow(canvas)
    if inlier_mask is None:
        inlier_mask = np.ones((pts_hist.shape[0],), dtype=bool)
    for (x1,y1),(x2,y2),ok in zip(pts_hist, pts_plane_shift, inlier_mask):
        c = 'lime' if ok else 'r'
        ax.plot([x1, x2], [y1, y2], c=c, linewidth=0.6, alpha=0.8)
        if ok:
            ax.scatter([x1, x2], [y1, y2], s=4, c=c)
    ax.set_title(title)
    ax.axis('off')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def save_composite_plot(hist: np.ndarray, plane: np.ndarray, A_plane_to_hist: np.ndarray, out_path: Path, title: str):
    """Warp plane into hist coords and save a green-magenta composite image."""
    H, W = hist.shape
    plane_w = cv2.warpAffine(plane, A_plane_to_hist, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    hist8  = _to_uint8_vis(hist)
    plane8 = _to_uint8_vis(plane_w)
    comp = np.zeros((H, W, 3), dtype=np.uint8)
    comp[..., 0] = hist8  # R
    comp[..., 2] = hist8  # B  -> magenta for hist
    comp[..., 1] = plane8 # G  -> green for plane
    fig, ax = plt.subplots(figsize=(10, 10*H/max(1,W)))
    ax.imshow(comp)
    ax.set_title(title)
    ax.axis('off')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)

# -----------------------------
# Extend matcher backends with a method to return points for plotting
# -----------------------------
# We add a common .compute_matches(...) that returns (pts_plane, pts_hist, inlier_mask, A)

# Patch for MatchAnythingROMA

def _roma_compute_matches(self, plane_u16: np.ndarray, hist_u16: np.ndarray):
    import torch
    with torch.no_grad():
        with torch.autocast(enabled=self.fp16, device_type='cuda'):
            batch, S0, S1 = self._prep_tensor_pair(plane_u16, hist_u16)
            self.matcher(batch)
            mkpts0 = batch.get('mkpts0_f', None)
            mkpts1 = batch.get('mkpts1_f', None)
            if mkpts0 is None or mkpts1 is None:
                return np.empty((0,2),np.float32), np.empty((0,2),np.float32), np.zeros((0,),bool), None
            p0 = mkpts0.detach().cpu().numpy()
            p1 = mkpts1.detach().cpu().numpy()
    if p0.shape[0] < 3:
        return p0.astype(np.float32), p1.astype(np.float32), np.zeros((p0.shape[0],), dtype=bool), None
    # Estimate affine in resized space, then map points back to original coords
    A_resized, inliers = cv2.estimateAffine2D(p0, p1, ransacReprojThreshold=self.thr_px, maxIters=5000, confidence=0.999)
    if A_resized is None:
        return p0.astype(np.float32), p1.astype(np.float32), np.zeros((p0.shape[0],), dtype=bool), None
    inlier_mask = (inliers.ravel().astype(bool) if inliers is not None else np.zeros((p0.shape[0],), dtype=bool))
    A3 = np.eye(3, dtype=np.float32); A3[:2,:3] = A_resized
    A_orig = (S1 @ A3 @ np.linalg.inv(S0))[:2,:3].astype(np.float32)
    # Map points back to original (un-resized) coords
    def _map_pts(pts, S):
        pts_h = np.concatenate([pts, np.ones((pts.shape[0],1),np.float32)], axis=1)
        out = (S @ pts_h.T).T
        return out[:,:2]
    p0_orig = _map_pts(p0, S0)
    p1_orig = _map_pts(p1, S1)
    return p0_orig.astype(np.float32), p1_orig.astype(np.float32), inlier_mask, A_orig

MatchAnythingROMA.compute_matches = _roma_compute_matches

# Patch for RomaPip

def _romapip_compute_matches(self, plane_u16: np.ndarray, hist_u16: np.ndarray):
    pts_plane = None; pts_hist = None; mask = None; A = None
    if not self.valid:
        return np.empty((0,2),np.float32), np.empty((0,2),np.float32), np.zeros((0,),bool), None
    # Reuse logic from match_affine but keep points
    with self.torch.no_grad():
        flow_h2p = self.roma(self._to_tensor(hist_u16), self._to_tensor(plane_u16))
        H, W = hist_u16.shape
        n = min(5000, (H*W)//16)
        rng = np.random.default_rng(0)
        ys = rng.integers(0, H, size=n)
        xs = rng.integers(0, W, size=n)
        pts_hist = np.stack([xs, ys], axis=1).astype(np.float32)
        grid = self.torch.from_numpy(np.stack([(pts_hist[:,0]/(W-1))*2-1, (pts_hist[:,1]/(H-1))*2-1], axis=1)).float().cuda()[None,None]
        fx = self.torch.nn.functional.grid_sample(flow_h2p[:,0:1], grid, align_corners=False).view(-1).cpu().numpy()
        fy = self.torch.nn.functional.grid_sample(flow_h2p[:,1:2], grid, align_corners=False).view(-1).cpu().numpy()
        pts_plane = (pts_hist + np.stack([fx, fy], axis=1)).astype(np.float32)
    A, inliers = cv2.estimateAffine2D(pts_plane, pts_hist, ransacReprojThreshold=self.thr_px, maxIters=5000, confidence=0.999)
    if A is None:
        return pts_plane.astype(np.float32), pts_hist.astype(np.float32), np.zeros((pts_hist.shape[0],), dtype=bool), None
    mask = (inliers.ravel().astype(bool) if inliers is not None else np.zeros((pts_hist.shape[0],), dtype=bool))
    return pts_plane.astype(np.float32), pts_hist.astype(np.float32), mask, A.astype(np.float32)

RomaPip.compute_matches = _romapip_compute_matches

# Patch for OpenCVLocal

def _opencv_compute_matches(self, plane_u16: np.ndarray, hist_u16: np.ndarray):
    g0 = (plane_u16/257).astype(np.uint8)
    g1 = (hist_u16/257).astype(np.uint8)
    k0, d0 = self.det.detectAndCompute(g0, None)
    k1, d1 = self.det.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0)==0 or len(k1)==0:
        return np.empty((0,2),np.float32), np.empty((0,2),np.float32), np.zeros((0,),bool), None
    if self.flann is not None:
        matches = self.flann.knnMatch(d0, d1, k=2)
        good = [m for m,n in matches if m.distance < 0.7*n.distance]
        pts0 = np.array([k0[m.queryIdx].pt for m in good], np.float32)
        pts1 = np.array([k1[m.trainIdx].pt for m in good], np.float32)
    else:
        matches = self.bf.match(d0, d1)
        pts0 = np.array([k0[m.queryIdx].pt for m in matches], np.float32)
        pts1 = np.array([k1[m.trainIdx].pt for m in matches], np.float32)
    if len(pts0) < 3:
        return pts0, pts1, np.zeros((len(pts0),), dtype=bool), None
    A, inliers = cv2.estimateAffine2D(pts0, pts1, ransacReprojThreshold=self.thr_px, maxIters=5000, confidence=0.999)
    mask = (inliers.ravel().astype(bool) if inliers is not None else np.zeros((len(pts0),), dtype=bool))
    return pts0.astype(np.float32), pts1.astype(np.float32), mask, (A.astype(np.float32) if A is not None else None)

OpenCVLocal.compute_matches = _opencv_compute_matches

# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser('2D Histology ↔ 3D Tomo slice-to-volume with MatchAnywhere ROMA')
    ap.add_argument('--hist_rgb', required=True)
    ap.add_argument('--vol_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--pattern', default=None, help='Optional glob for TIFF series (e.g. slice_*.tif)')
    # Pixel sizes (µm)
    ap.add_argument('--hist_um', type=float, default=0.5, help='Histology pixel size (µm/px)')
    ap.add_argument('--vol_um_xy', type=float, default=4.0, help='Volume in-plane voxel size (µm)')
    ap.add_argument('--vol_um_z', type=float, default=None, help='Volume z spacing (µm). Defaults to vol_um_xy if not set')
    ap.add_argument('--coarse_um', type=float, default=None, help='Coarse working pixel size (µm). Defaults to 2*vol_um_xy')
    # Search parameters (user-tunable)
    ap.add_argument('--keep_top', type=int, default=5)
    ap.add_argument('--pitch_min', type=float, default=-45.0)
    ap.add_argument('--pitch_max', type=float, default=45.0)
    ap.add_argument('--roll_min',  type=float, default=-45.0)
    ap.add_argument('--roll_max',  type=float, default=45.0)
    ap.add_argument('--coarse_step_deg', type=float, default=5.0)
    ap.add_argument('--coarse_step_z',   type=int,   default=10)
    ap.add_argument('--refine_step_deg', type=float, default=2.0)
    ap.add_argument('--refine_step_z',   type=int,   default=2)
    ap.add_argument('--refine_window_deg', type=float, default=5.0)
    ap.add_argument('--refine_window_z',   type=int,   default=10)
    # Plotting options
    ap.add_argument('--plot_top_coarse', type=int, default=3)
    ap.add_argument('--plot_top_refine', type=int, default=1)
    ap.add_argument('--no_plots', action='store_true', help='Disable plotting outputs')
    # ROMA / matcher options
    ap.add_argument('--roma_repo_root', default=None)
    ap.add_argument('--roma_cfg', default=None)
    ap.add_argument('--roma_ckpt', default=None)
    ap.add_argument('--roma_method', default='matchanything_roma')
    ap.add_argument('--imgresize', type=int, default=832)
    ap.add_argument('--fp16', action='store_true', default=True)
    ap.add_argument('--ransac_thr_px', type=float, default=3.0)
    ap.add_argument('--max_features', type=int, default=5000)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)

    # Resolve pixel sizes
    vol_um_xy = float(args.vol_um_xy)
    vol_um_z = float(args.vol_um_z) if args.vol_um_z is not None else vol_um_xy
    coarse_um = float(args.coarse_um) if args.coarse_um is not None else (2.0 * vol_um_xy)
    hist_um = float(args.hist_um)
    print(f'Pixel sizes: hist={hist_um} µm, vol_xy={vol_um_xy} µm, vol_z={vol_um_z} µm, coarse={coarse_um} µm')

    # 1) Histology → EOSIN 16-bit and resampled versions
    print('Loading histology & extracting eosin channel → 16-bit ...')
    hist_e16 = load_histology_eosin_16bit(args.hist_rgb)
    Hn, Wn = hist_e16.shape
    # Build histology at native volume resolution and at coarse resolution
    hist_vol = resample_to_pixel_size(hist_e16, src_um=hist_um, dst_um=vol_um_xy, method='area')
    hist_coarse = resample_to_pixel_size(hist_e16, src_um=hist_um, dst_um=coarse_um, method='area')
    tiff.imwrite(str(out_dir/'hist_eosin_16bit.tif'), hist_e16, compression='zlib')
    tiff.imwrite(str(out_dir/'hist_at_volres.tif'), hist_vol, compression='zlib')
    tiff.imwrite(str(out_dir/'hist_at_coarseres.tif'), hist_coarse, compression='zlib')

    # 2) Volume → normalize (native) → build coarse in-plane copy
    print('Reading volume TIFF series ...')
    vol_raw = read_tiff_series_as_array(args.vol_dir, pattern=args.pattern)
    print(f'Volume shape: {vol_raw.shape} dtype={vol_raw.dtype}')
    zn_path, zc_path = build_normalized_and_coarse(vol_raw, out_dir, vol_um_xy=vol_um_xy, coarse_um=coarse_um)
    if zarr is None:
        raise RuntimeError('zarr required')
    z_native = zarr.open(zn_path, mode='r')
    z_coarse = zarr.open(zc_path, mode='r')

    # 3) Build matcher backend
    matcher = None
    roma_pref = MatchAnythingROMA(args.roma_repo_root, args.roma_cfg, args.roma_ckpt, imgresize=args.imgresize, fp16=args.fp16, thr_px=args.ransac_thr_px, method=args.roma_method)
    if roma_pref.valid:
        print('Using MatchAnything-ROMA backend')
        matcher = roma_pref
    else:
        rp = RomaPip(max_features=args.max_features, thr_px=args.ransac_thr_px)
        if rp.valid:
            print('Using pip `roma` backend')
            matcher = rp
        else:
            print('Falling back to OpenCV features')
            matcher = OpenCVLocal(max_features=args.max_features, thr_px=args.ransac_thr_px)

    # 4) Coarse search @ coarse_um
    print(f'Coarse plane search @ {coarse_um} µm ...')
    nz, hC, wC = z_coarse.shape
    HC, WC = hist_coarse.shape
    pitch_vals = np.arange(args.pitch_min, args.pitch_max + 1e-6, args.coarse_step_deg)
    roll_vals  = np.arange(args.roll_min,  args.roll_max  + 1e-6, args.coarse_step_deg)
    z_vals     = np.arange(0, nz, args.coarse_step_z)
    coarse_params = [PlaneParams(float(px), float(ry), int(zz)) for px in pitch_vals for ry in roll_vals for zz in z_vals]
    print(f'  candidates: {len(coarse_params)}')
    coarse = evaluate_candidates(z_coarse, hist_coarse, coarse_params, matcher)
    top_cands = coarse[:max(1,args.keep_top)]
    print('Top coarse candidates:')
    for i,c in enumerate(top_cands,1):
        print(f'  {i}: pitch={c.params.pitch_deg:.1f}, roll={c.params.roll_deg:.1f}, z={c.params.z_index}, inliers={c.inliers}')
    # Plot coarse top-N
    if not args.no_plots:
        plot_dir = Path(out_dir)/'plots'
        for rank, c in enumerate(top_cands[:max(0,args.plot_top_coarse)], 1):
            slab = reslice_plane_nearest(z_coarse, c.params, (HC, WC))
            # get points & affine for plotting
            if hasattr(matcher, 'compute_matches'):
                pts_p, pts_h, mask, A = matcher.compute_matches(slab, hist_coarse)
                if A is None:
                    continue
                save_match_plot(hist_coarse, slab, pts_h, pts_p, mask, plot_dir/f'coarse_top{rank}_matches.png',
                                title=f'Coarse Top {rank}: pitch={c.params.pitch_deg:.1f}, roll={c.params.roll_deg:.1f}, z={c.params.z_index}, inliers={c.inliers}')
                save_composite_plot(hist_coarse, slab, A, plot_dir/f'coarse_top{rank}_composite.png',
                                    title=f'Coarse Top {rank} Composite')

    # 5) Refinement @ coarse_um
    print(f'Refinement @ {coarse_um} µm around top candidates (plotting enabled) ... ')
    refined_all: List[Candidate] = []
    for base in top_cands:
        p0 = base.params
        pitch_vals = np.arange(p0.pitch_deg-args.refine_window_deg, p0.pitch_deg+args.refine_window_deg+1e-6, args.refine_step_deg)
        roll_vals  = np.arange(p0.roll_deg-args.refine_window_deg,  p0.roll_deg+args.refine_window_deg+1e-6,  args.refine_step_deg)
        z_vals     = np.arange(max(0,p0.z_index-args.refine_window_z), min(nz-1,p0.z_index+args.refine_window_z)+1, args.refine_step_z)
        ref_params = [PlaneParams(float(px), float(ry), int(zz)) for px in pitch_vals for ry in roll_vals for zz in z_vals]
        print(f'  refining around (pitch={p0.pitch_deg:.1f}, roll={p0.roll_deg:.1f}, z={p0.z_index}) with {len(ref_params)} candidates')
        refined = evaluate_candidates(z_coarse, hist_coarse, ref_params, matcher)
        refined_all.extend(refined[:5])
    refined_all.sort(key=lambda c: c.inliers, reverse=True)
    best8 = refined_all[0]
    print(f'Best @ {coarse_um} µm → pitch={best8.params.pitch_deg:.2f}, roll={best8.params.roll_deg:.2f}, z={best8.params.z_index}, inliers={best8.inliers}')
    # Plot refine best-N (default 1)
    if not args.no_plots:
        plot_dir = Path(out_dir)/'plots'
        refine_to_plot = [best8] + [c for c in refined_all[1:args.plot_top_refine]]
        for rank, c in enumerate(refine_to_plot, 1):
            slab = reslice_plane_nearest(z_coarse, c.params, (HC, WC))
            if hasattr(matcher, 'compute_matches'):
                pts_p, pts_h, mask, A = matcher.compute_matches(slab, hist_coarse)
                if A is None:
                    continue
                save_match_plot(hist_coarse, slab, pts_h, pts_p, mask, plot_dir/f'refine_top{rank}_matches.png',
                                title=f'Refine Top {rank}: pitch={c.params.pitch_deg:.1f}, roll={c.params.roll_deg:.1f}, z={c.params.z_index}, inliers={c.inliers}')
                save_composite_plot(hist_coarse, slab, A, plot_dir/f'refine_top{rank}_composite.png',
                                    title=f'Refine Top {rank} Composite')

    # 6) Final @ native volume pixel size
    print(f'Finalize @ {vol_um_xy} µm ... ')
    nzN, hN, wN = z_native.shape
    HV, WV = hist_vol.shape
    best_native_params = PlaneParams(best8.params.pitch_deg, best8.params.roll_deg, int(best8.params.z_index))
    slab_native = reslice_plane_nearest(z_native, best_native_params, (HV, WV))

    # Re-match at native volume res for final affine (and get points for plotting)
    if hasattr(matcher, 'compute_matches'):
        pts_p4, pts_h4, mask4, A_plane_to_hist_vol = matcher.compute_matches(slab_native, hist_vol)
        if A_plane_to_hist_vol is None:
            print('ERROR: final affine estimation failed.'); sys.exit(2)
        inl_final = int(mask4.sum())
    else:
        inl_final, A_plane_to_hist_vol = matcher.match_affine(slab_native, hist_vol)
        if A_plane_to_hist_vol is None:
            print('ERROR: final affine estimation failed.'); sys.exit(2)
        pts_p4 = pts_h4 = mask4 = None

    print(f'Final inliers @ {vol_um_xy} µm: {inl_final}')

    # Plot final matches & composite at native volume res
    if not args.no_plots and pts_p4 is not None:
        plot_dir = Path(out_dir)/'plots'
        save_match_plot(hist_vol, slab_native, pts_h4, pts_p4, mask4, plot_dir/'final_vol_matches.png', title=f'Final @ {vol_um_xy} µm Matches')
        save_composite_plot(hist_vol, slab_native, A_plane_to_hist_vol, plot_dir/'final_vol_composite.png', title=f'Final @ {vol_um_xy} µm Composite')

    # Build histology-native affine: x_native = S_out * (A_vol * x_planeVol)
    A3 = np.eye(3, dtype=np.float32); A3[:2,:3] = A_plane_to_hist_vol
    S_out = np.diag([vol_um_xy / hist_um, vol_um_xy / hist_um, 1.0]).astype(np.float32)
    A_native = (S_out @ A3)[:2,:]

    # Warp slab→hist native (tiled if necessary)
    print(f'Warping plane into histology native ({hist_um} µm) ...')
    warped_native = warp_plane_to_hist_native_direct(slab_native, A_native, hist_native_shape=(Hn, Wn))

    # Save outputs
    tiff.imwrite(str(out_dir/'tomo_plane_at_volres.tif'), slab_native, compression='zlib')
    tiff.imwrite(str(out_dir/'tomo_plane_warped_to_hist_native.tif'), warped_native, compression='zlib')

    # Transforms JSON (both directions, at volume & native hist scales)
    A_vol = A_plane_to_hist_vol.astype(np.float32)
    A_vol_inv = invert_affine_2x3(A_vol)
    A_native_inv = invert_affine_2x3(A_native)
    meta = {
        'plane_params_coarse': asdict(best8.params),
        'plane_params_native': asdict(best_native_params),
        'affine_plane_to_hist_volres': A_vol.tolist(),
        'affine_hist_to_plane_volres': A_vol_inv.tolist(),
        'affine_plane_to_hist_native': A_native.tolist(),
        'affine_hist_to_plane_native': A_native_inv.tolist(),
        'inliers_final': int(inl_final),
        'scales': {'hist_um': hist_um, 'vol_um_xy': vol_um_xy, 'vol_um_z': vol_um_z, 'coarse_um': coarse_um},
        'notes': 'Affine maps plane image coordinates to histology coordinates at the indicated pixel size.'
    }
    with open(out_dir/'registration_transforms.json','w') as f:
        json.dump(meta, f, indent=2)

    print('Done. Results saved to:', out_dir)


if __name__ == '__main__':
    main()

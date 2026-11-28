"""RQ2 ?⑥꽌 蹂??梨꾩젏 (dev ?뺤씤 ??理쒖쥌 hold ??踰?. CLIP 쨌 DINOv2 쨌 DINOv3 + A 遺꾨쪟湲? SIFT v3 + C ?욊린 ?숈뒿.

outputs/d_rq2_check/rerun_dev.py 쨌 sift_rerun.py (dev ?ы쁽, D ?명듃遺곴낵 PSNR 280/280 ?쇱튂)瑜?split ??怨좊? ???덇쾶 ??릿 寃껋씠??
蹂???⑥닔??D/scripts/DINOv3_control_rerun.py ??寃껋쓣 洹몃?濡???꼈?? ?뱀쭠? B 諛⑹떇(src/features/d_bridge.py)?쇰줈 戮묐뒗??

  --split dev   dev 20留덈━. ?댁쟾 dev ?ы쁽(outputs/d_rq2_check/scores_team.csv)怨?媛숈? 媛믪씠 ?섏삤?붿? ?뺤씤??
  --split hold  hold 80留덈━ (梨꾩젏? truth_UF.csv ???덈뒗 誘뱀뒪寃?77留덈━). ???'理쒖쥌'?쇰줈 ?뺥븳 ????踰덈쭔 ?뚮┛??

?댁뼱???뚮━湲? 蹂???ъ쭊 쨌 ?뱀쭠(.npy)? 議곌굔留덈떎 ??ν븯怨? 媛숈? 紐낅졊???ㅼ떆 ?ㅽ뻾?섎㈃ ?덈뒗 ?뚯씪? 嫄대꼫?대떎.
?뱀쭠? ?꾩떆 ?뚯씪???????대쫫??諛붽퓭 ??ν븳??

?낅젰 (紐⑤몢 ??μ냼 諛?
  --photos   UF ?먮낯 ?ъ쭊 {dog}.jpg (face + body 移몄씠 遺숈? ????
  --masks    SAM 3 留덉뒪??{dog}.npz (body, head). hold ??D ??sam3_test_masks + UFxxx ?섎룞 癒몃━ 諛뺤뒪??
  --uf-dir   eval_index_UF.csv, truth_UF.csv, dna_UF.csv, breed_map_UF_draft.csv
  --a-weights  A ??RQ1-{bb}-clf-s{n}_linear_weights.npz ?대뜑
  --sift-dir   C ??RQ1-sift-mix-v3-s{n}.pt, sift_codebook.npy
  --b-features B 怨듭쑀 ?뱀쭠 猷⑦듃 (DINOv3 ?泥?異붿텧湲?寃利앹슜, dev 移??ъ쭊留??쎈뒗??
異쒕젰 --out (湲곕낯 ../outputs/final_rq2/{split})
  images/{dog}__{cond}.jpg, features/{bb}__{cond}.npy        蹂???ъ쭊 쨌 ?뱀쭠 (媛??⑥쐞 ?먮즺, git 諛?
  per_dog_{split}.csv      媛?횞 異붿텧湲?횞 議곌굔 횞 ?쒕뱶(?됯퇏 ?ы븿) ?ъ갑@3 (?먮옒 鍮꾩쑉). hold 瑜??ㅼ떆 ?뚮━吏 ?딆쑝?ㅺ퀬 ?④릿??
  scores_{split}.csv       議곌굔蹂??먯닔 (?쒕뱶 ?됯퇏 ??梨꾩젏) + ?쒕뱶 踰붿쐞
  extra_drop_{split}.csv   異붽? ?섎씫 = ?議곌뎔 ?먯닔 - 蹂???먯닔, 媛??⑥쐞 ?됯퇏 짹 2SE
  濡쒓렇: {logs}/runs.jsonl ??RQ2-final-{split} ??以?

?ъ슜 (B/ ?덉뿉?? 濡쒖뺄 CPU. hold ??1?쒓컙 ?댁긽 嫄몃┛??
  python scripts/final_rq2.py --split dev
  python scripts/final_rq2.py --split hold --masks ../data/d_rq2/sam3_masks_all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

B = Path(__file__).resolve().parents[1]
ROOT = B.parent
sys.path.insert(0, str(B))
sys.path.insert(0, str(B / "scripts"))

DEEP = ["clip", "dinov2", "dinov3"]
SEEDS = [1, 2, 3]

# ---- D/scripts/DINOv3_control_rerun.py ?먯꽌 洹몃?濡???? ----
CONDS = ["original", "gray", "blur_01", "blur_03", "blur_06", "blur_12", "panel_face", "panel_body",
         "control_gray", "control_blur_01", "control_blur_03", "control_blur_06", "control_blur_12",
         "control_panel_face", "control_panel_body"]
PAIR = {"gray": "control_gray", "blur_01": "control_blur_01", "blur_03": "control_blur_03",
        "blur_06": "control_blur_06", "blur_12": "control_blur_12",
        "panel_face": "control_panel_face", "panel_body": "control_panel_body"}
BLUR = {"blur_01": 0.01, "blur_03": 0.03, "blur_06": 0.06, "blur_12": 0.12}
RERUN_SEED = 20261125

# ---- B 異붽? (?ㅺ퀎 議곌굔, D 踰붿쐞 諛?: 諛곌꼍留?+ ?議곌뎔, ? 瑜?'媛??곸뿭(SAM 3 紐?諛뺤뒪) 吏㏃? 蹂' 鍮꾩쑉濡???釉붾윭 + ?議곌뎔 ----
EXTRA_PAIR = {"area_background": "control_area_background",
              **{f"blurdog_{k[-2:]}": f"control_blurdog_{k[-2:]}" for k in BLUR}}
CONDS = CONDS + list(EXTRA_PAIR) + list(EXTRA_PAIR.values())
PAIR = {**PAIR, **EXTRA_PAIR}


def stable_seed(*parts):
    raw = "|".join(map(str, parts)).encode("utf-8")
    return RERUN_SEED + int(hashlib.sha256(raw).hexdigest()[:8], 16) % 1000000


def crop_to_body(img, body):
    ys, xs = np.where(body)
    h, w = body.shape
    px = int(0.10 * (xs.max() - xs.min() + 1))
    py = int(0.10 * (ys.max() - ys.min() + 1))
    return img.crop((max(0, xs.min() - px), max(0, ys.min() - py),
                     min(w, xs.max() + 1 + px), min(h, ys.max() + 1 + py)))


def fill_outside(arr, keep):
    fill = np.median(arr.reshape(-1, 3), axis=0).round().astype(np.uint8)
    out = np.broadcast_to(fill, arr.shape).copy()
    out[keep] = arr[keep]
    return out


def random_same_area_mask(shape, area, seed):
    total = shape[0] * shape[1]
    n = min(max(int(area), 1), total)
    out = np.zeros(total, dtype=bool)
    out[np.random.default_rng(seed).choice(total, size=n, replace=False)] = True
    return out.reshape(shape)


def blur(arr, ratio, short_side=None):
    sigma = max(0.5, ratio * (short_side if short_side is not None else min(arr.shape[:2])))
    k = 2 * max(1, int(math.ceil(3 * sigma))) + 1
    return cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma)


def matched_noise(original, target, seed):
    a = np.asarray(original).astype(np.float32)
    b = np.asarray(target).astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    noise = np.random.default_rng(seed).normal(0, 1, size=a.shape).astype(np.float32)
    noise *= math.sqrt(max(mse, 1e-8) / float(np.mean(noise ** 2)))
    return np.clip(a + noise, 0, 255).astype(np.uint8)


def make_image(photos: Path, masks: Path, dog: str, cond: str):
    arr = np.asarray(Image.open(photos / f"{dog}.jpg").convert("RGB"))
    z = np.load(masks / f"{dog}.npz", allow_pickle=False)
    body, head = z["body"].astype(bool), z["head"].astype(bool)
    assert body.shape == arr.shape[:2], (dog, body.shape, arr.shape)
    body_only = body & ~head
    gray = lambda a: np.asarray(Image.fromarray(a).convert("L").convert("RGB"))  # noqa: E731
    if cond == "original":
        out = arr
    elif cond == "gray":
        out = gray(arr)
    elif cond in BLUR:
        out = blur(arr, BLUR[cond])
    elif cond == "panel_face":
        out = fill_outside(arr, head)
    elif cond == "panel_body":
        out = fill_outside(arr, body_only)
    elif cond == "control_gray":
        out = matched_noise(arr, gray(arr), stable_seed(dog, cond))
    elif cond.startswith("control_blur_"):
        out = matched_noise(arr, blur(arr, BLUR[cond.replace("control_", "")]), stable_seed(dog, cond))
    elif cond == "control_panel_face":
        out = fill_outside(arr, random_same_area_mask(head.shape, int(head.sum()), stable_seed(dog, cond)))
    elif cond == "control_panel_body":
        out = fill_outside(arr, random_same_area_mask(body_only.shape, int(body_only.sum()), stable_seed(dog, cond)))
    elif cond == "area_background":
        out = fill_outside(arr, ~body)
    elif cond == "control_area_background":
        out = fill_outside(arr, random_same_area_mask(body.shape, int((~body).sum()), stable_seed(dog, cond)))
    elif cond.startswith("blurdog_") or cond.startswith("control_blurdog_"):
        ys, xs = np.where(body)
        dog_short = min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
        b = blur(arr, BLUR["blur_" + cond[-2:]], dog_short)
        out = b if cond.startswith("blurdog_") else matched_noise(arr, b, stable_seed(dog, cond))
    else:
        raise KeyError(cond)
    return crop_to_body(Image.fromarray(out), body)
# ---- ??? ??----


class Dinov3NoTorchvision:
    """HF DINOv3 ?꾩쿂由ш린??torchvision ???덉뼱???쒕떎. ?녿뒗 ?섍꼍(濡쒖뺄 .venv)?먯꽌??媛숈? 怨꾩궛
    (224x224 bilinear antialias, /255, ImageNet ?뺢퇋????torch 濡?吏곸젒 ?쒕떎. ?곌린 ?꾩뿉 validate() 濡??뺤씤?쒕떎."""

    def __init__(self):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m").eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def encode(self, images):
        import torch.nn.functional as F
        t = self.torch
        out = []
        for i in range(0, len(images), 20):
            xs = [t.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32)).permute(2, 0, 1)[None]
                  for im in images[i:i + 20]]
            x = t.cat([F.interpolate(v, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
                       for v in xs])
            x = (x / 255.0 - self.mean) / self.std
            with t.no_grad():
                out.append(self.model(pixel_values=x).last_hidden_state[:, 0].numpy())
        return np.concatenate(out)

    def validate(self, b_features: Path, panels: Path, dev_dogs: list[str]) -> float:
        """dev 移??ъ쭊 40?μ뿉??B 怨듭쑀 ?뱀쭠(Colab, HF ?꾩쿂由ш린)怨?cos 瑜??곕떎. hold ???쎌? ?딅뒗??"""
        ref = {}
        for f in sorted((b_features / "dinov3" / "eval_uf_panels").glob("shard_*.npz")):
            z = np.load(f, allow_pickle=False)
            ref.update(zip(z["image_id"].astype(str), z["cls"].astype(np.float32)))
        ids = [f"{d}_{p}" for d in dev_dogs for p in ("face", "body")]
        mine = self.encode([Image.open(panels / f"{i}.jpg") for i in ids])
        r = np.stack([ref[i] for i in ids])
        cos = (mine * r).sum(1) / np.linalg.norm(mine, axis=1) / np.linalg.norm(r, axis=1)
        return float(cos.min())


def deep_extractor(bb: str, args, dev_dogs):
    from src.features.d_bridge import BExtractor
    if bb == "dinov3":
        try:
            import torchvision  # noqa: F401
        except ImportError:
            ext = Dinov3NoTorchvision()
            c = ext.validate(args.b_features, args.panels, dev_dogs)
            print(f"  DINOv3 ?泥?異붿텧湲?寃利? B 怨듭쑀 ?뱀쭠怨?cos 理쒖냼 {c:.4f}", flush=True)
            if c < 0.99:
                raise SystemExit("DINOv3 ?泥?異붿텧湲곌? B 怨듭쑀 ?뱀쭠怨??ㅻⅤ??(cos < 0.99). 以묐떒")
            return ext
    return BExtractor(bb, device=args.device, batch_size=20)


class Sift:
    """C/code/make_uf_features.py ??bovw (336x336 ?묐갚, ???肄붾뱶遺?理쒓렐??諛곗젙, L1 ??sqrt) + C ?욊린 ?숈뒿 v3."""

    def __init__(self, sift_dir: Path):
        import torch
        self.torch = torch
        self.centers = np.load(sift_dir / "sift_codebook.npy", allow_pickle=False).astype(np.float32)
        self.cs = (self.centers ** 2).sum(1)
        self.sift = cv2.SIFT_create()
        allow = [np.dtype, np.ndarray, np._core.multiarray._reconstruct,
                 type(np.dtype("float32")), type(np.dtype("float64"))]
        self.cks = []
        for s in SEEDS:
            with torch.serialization.safe_globals(allow):
                ck = torch.load(sift_dir / f"RQ1-sift-mix-v3-s{s}.pt", map_location="cpu", weights_only=True)
            lin = torch.nn.Linear(len(ck["mu"]), len(ck["classes"]))
            lin.load_state_dict(ck["state"])
            lin.eval()
            self.cks.append((lin, np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32),
                             [str(c) for c in ck["classes"]]))
        self.classes = self.cks[0][3]

    def encode(self, paths):
        """?ъ쭊 寃쎈줈瑜?諛쏅뒗??(C ? 媛숈씠 cv2 濡??묐갚?쇰줈 諛붾줈 ?쎈뒗??."""
        out = []
        for p in paths:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert g is not None, p
            h = np.zeros(len(self.centers), np.float32)
            _, d = self.sift.detectAndCompute(cv2.resize(g, (336, 336)), None)
            if d is not None and len(d):
                d = d.astype(np.float32)
                a = ((d ** 2).sum(1, keepdims=True) - 2 * d @ self.centers.T + self.cs).argmin(1)
                h = np.bincount(a, minlength=len(self.centers)).astype(np.float32)
                h /= max(h.sum(), 1)
                h = np.sqrt(h)
            out.append(h)
        return np.stack(out)

    def predict(self, X):
        Ps = []
        with self.torch.no_grad():
            for lin, mu, sd, _ in self.cks:
                Ps.append(self.torch.softmax(lin(self.torch.from_numpy((X - mu) / sd)), dim=1).numpy())
        return Ps


def a_predict(X, a_dir: Path, bb: str):
    """A README 諛⑹떇: ?ъ쭊蹂?L2 ?뺢퇋????W x + b ??softmax. ?쒕뱶 3媛?"""
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Ps, classes = [], None
    for s in SEEDS:
        z = np.load(a_dir / f"RQ1-{bb}-clf-s{s}_linear_weights.npz", allow_pickle=False)
        L = X @ z["weight"].astype(np.float32).T + z["bias"].astype(np.float32)
        L -= L.max(axis=1, keepdims=True)
        P = np.exp(L)
        Ps.append(P / P.sum(axis=1, keepdims=True))
        classes = [str(c) for c in z["classes"]]
    return Ps, classes


def save_npy(path: Path, arr: np.ndarray):
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def save_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def mean_2se(x):
    x = np.asarray(x, float)
    return x.mean(), 2 * x.std(ddof=1) / math.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "hold"], help="hold ??理쒖쥌 梨꾩젏 ????踰덈쭔")
    ap.add_argument("--extractors", nargs="+", default=DEEP + ["sift"], choices=DEEP + ["sift"])
    ap.add_argument("--photos", type=Path, default=ROOT / "data" / "uf_dogs" / "photos")
    ap.add_argument("--panels", type=Path, default=ROOT / "data" / "uf_dogs" / "panels")
    ap.add_argument("--masks", type=Path, default=ROOT / "data" / "d_rq2" / "sam3_masks")
    ap.add_argument("--uf-dir", type=Path, default=ROOT / "data" / "evalset_uf")
    ap.add_argument("--a-weights", type=Path, default=ROOT / "A" / "A" / "A_to_D_handoff")
    ap.add_argument("--sift-dir", type=Path, default=ROOT / "data" / "d_rq2" / "sift_v3")
    ap.add_argument("--b-features", type=Path, default=ROOT / "outputs" / "features_drive")
    ap.add_argument("--out", type=Path, default=None, help="湲곕낯 ../outputs/final_rq2/{split}")
    ap.add_argument("--logs", type=Path, default=ROOT / "outputs" / "logs")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = args.out or ROOT / "outputs" / "final_rq2" / args.split
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    record = {"run": f"RQ2-final-{args.split}", "split": args.split, "extractors": args.extractors,
              "n_conditions": len(CONDS), "masks": str(args.masks), "status": "failed"}
    try:
        idx = pd.read_csv(args.uf_dir / "eval_index_UF.csv")
        dogs = sorted(set(idx.loc[idx["split"] == args.split, "dog_id"]))
        dev_dogs = sorted(set(idx.loc[idx["split"] == "dev", "dog_id"]))
        miss = [d for d in dogs if not (args.photos / f"{d}.jpg").exists() or not (args.masks / f"{d}.npz").exists()]
        if miss:
            raise SystemExit(f"?ъ쭊?대굹 留덉뒪?ш? ?녿뒗 媛?{len(miss)}留덈━: {miss[:10]}")
        print(f"{args.split} {len(dogs)}留덈━ 횞 議곌굔 {len(CONDS)}媛? 異붿텧湲?{args.extractors}", flush=True)

        print("1/3 蹂???ъ쭊", flush=True)
        for d in dogs:
            for c in CONDS:
                p = out / "images" / f"{d}__{c}.jpg"
                if not p.exists():
                    tmp = p.with_name(p.stem + ".tmp.jpg")
                    make_image(args.photos, args.masks, d, c).save(tmp, quality=95)
                    tmp.replace(p)

        print("2/3 ?뱀쭠 (議곌굔留덈떎 ??? ?덉쑝硫?嫄대꼫?)", flush=True)
        feats, sift = {}, None
        for bb in args.extractors:
            ext = None
            for c in CONDS:
                f = out / "features" / f"{bb}__{c}.npy"
                if not f.exists():
                    if ext is None:
                        if bb == "sift":
                            ext = sift = sift or Sift(args.sift_dir)
                        else:
                            ext = deep_extractor(bb, args, dev_dogs)
                    paths = [out / "images" / f"{d}__{c}.jpg" for d in dogs]
                    imgs = paths if bb == "sift" else [Image.open(p).convert("RGB") for p in paths]
                    save_npy(f, np.asarray(ext.encode(imgs), dtype=np.float32))
                    print(f"  {bb}/{c} ({time.time() - t0:.0f}s)", flush=True)
                feats[(bb, c)] = np.load(f)
                assert len(feats[(bb, c)]) == len(dogs), (bb, c)

        print("3/3 梨꾩젏 (? ?뺤쓽: ?뺥솗 留ㅽ븨, ?먮옒 鍮꾩쑉, ?쒕뱶 ?됯퇏 ??", flush=True)
        from compare_rq1_dev import Scorer
        if "sift" in args.extractors and sift is None:
            sift = Sift(args.sift_dir)
        per_dog, score_rows, extra_rows = [], [], []
        for bb in args.extractors:
            res, res_s = {}, {s: {} for s in SEEDS}
            for c in CONDS:
                if bb == "sift":
                    Ps, classes = sift.predict(feats[(bb, c)]), sift.classes
                else:
                    Ps, classes = a_predict(feats[(bb, c)], args.a_weights, bb)
                sc = Scorer(args.uf_dir, classes, dogs)
                res[c] = sc(pd.DataFrame(np.mean(Ps, axis=0), index=dogs, columns=classes))
                for s, P in zip(SEEDS, Ps):
                    res_s[s][c] = sc(pd.DataFrame(P, index=dogs, columns=classes))
                for tag, r in [("mean", res[c])] + [(f"s{s}", res_s[s][c]) for s in SEEDS]:
                    for d, v in r["co"].items():
                        per_dog.append({"extractor": bb, "condition": c, "seed": tag, "dog_id": d, "captured_orig": v})
                seed_co = [res_s[s][c]["co"].mean() for s in SEEDS]
                score_rows.append({"extractor": bb, "condition": c, "n_dogs": len(res[c]["co"]),
                                   "captured_orig": res[c]["co"].mean(),
                                   "captured_orig_seed_min": min(seed_co), "captured_orig_seed_max": max(seed_co),
                                   "captured_norm": res[c]["cn"].mean(), "overlap_norm": res[c]["on"].mean(),
                                   "top1_hits": len(res[c]["hits"]), "top1_n": res[c]["n"]})
            for v, c in PAIR.items():
                mu, se2 = mean_2se((res[c]["co"] - res[v]["co"]).values)
                seed_ed = [(res_s[s][c]["co"] - res_s[s][v]["co"]).mean() for s in SEEDS]
                extra_rows.append({"extractor": bb, "condition": v, "scope": "B 異붽?" if v in EXTRA_PAIR else "D 踰붿쐞",
                                   "drop_variant": mean_2se((res["original"]["co"] - res[v]["co"]).values)[0],
                                   "drop_control": mean_2se((res["original"]["co"] - res[c]["co"]).values)[0],
                                   "extra_drop": mu, "two_se": se2,
                                   "extra_drop_seed_min": min(seed_ed), "extra_drop_seed_max": max(seed_ed),
                                   "judgement": "?먮떒 遺덇?" if abs(mu) <= se2
                                   else ("蹂?뺤씠 ???⑥뼱?⑤┝" if mu > 0 else "?議곌뎔?????⑥뼱?⑤┝")})
        save_csv(pd.DataFrame(per_dog).round(6), out / f"per_dog_{args.split}.csv")
        save_csv(pd.DataFrame(score_rows).round(4), out / f"scores_{args.split}.csv")
        save_csv(pd.DataFrame(extra_rows).round(4), out / f"extra_drop_{args.split}.csv")
        record.update(status="done", n_dogs=len(dogs), n_scored=int(score_rows[0]["n_dogs"]) if score_rows else 0)
        print(f"?? {out} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        record["seconds"] = round(time.time() - t0, 1)
        args.logs.mkdir(parents=True, exist_ok=True)
        with open(args.logs / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

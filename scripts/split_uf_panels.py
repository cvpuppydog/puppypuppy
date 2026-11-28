"""UF ?ъ쭊??移??쇨뎬 / ?꾩떊)?쇰줈 ?섎늿?? ?먮낯? 洹몃?濡??먭퀬 移??ъ쭊???곕줈 ??ν븳??

UF ?ъ쭊 ???μ뿉????諛뷀깢 ?꾩뿉 移???媛쒓? ?섎????볦뿬 ?덈떎 (?쇱そ ?쇨뎬, ?ㅻⅨ履??꾩떊).
移?寃쎄퀎??異붿륫?섏? ?딄퀬 ?쎌?濡?李얜뒗??
  - ?몃줈 以???留덈떎 '嫄곗쓽 ?곗깋'???쎌???鍮꾩쑉???곕떎. ?꾨? ?곗깋???댁? 移??ъ씠???덉씠??
    移몄? ?낆? ?뚯깋 ?뚮몢由???6px)瑜??먮Ⅴ怨??덉뼱?? 移??덉쓽 ??踰쎌? ?꾩븘???뚮몢由??뚮Ц???덉쑝濡??≫엳吏 ?딅뒗??
  - ?덉씠 ?꾨땶 ?댁씠 ?댁뼱吏?援ш컙??移몄씠?? 移몃쭏??媛숈? 諛⑸쾿?쇰줈 ?꾩븘???щ갚???섎씪 ?몃떎.
  - ?뚮몢由? 移?媛?μ옄由ъ뿉???덉そ?쇰줈 "諛앷린媛 怨좊Ⅴ怨??낆? ?뚯깋??以???紐?以??댁뼱吏?붿? ?곕떎.
    ??踰쎌씠 ?뚮몢由ъ쿂??蹂댁씠???ъ쭊???덉뼱, ?ъ쭊留덈떎 ??媛믪씠 ?꾨땲???꾩껜 以묒븰媛믩쭔????蹂?먯꽌 ?섎씪 ?몃떎.
  - 移몄씠 2媛쒓? ?꾨땲嫄곕굹 ?ш린媛 ?ㅻⅨ ?ъ쭊?ㅺ낵 留롮씠 ?ㅻⅤ硫?check ?댁뿉 ?곷뒗?? 洹몃윴 ?ъ쭊? ?щ엺??蹂몃떎.

?낅젰:  {src}/photos/*.jpg, {src}/photos.csv
異쒕젰:  {src}/panels/UFxxx_face.jpg, UFxxx_body.jpg
       {src}/panels.csv   dog_id, panel, file, width, height, x0, y0, x1, y1, src_file, check
                          (x0~y1 ? ?먮낯 ?ъ쭊?먯꽌 ?섎씪 ???꾩튂. ?뚮몢由щ? 類 ?ㅼ쓽 媛?
       (--contact-sheet) {src}/panels_check/sheet_face_*.jpg, sheet_body_*.jpg   ?덉쑝濡??묒뼱蹂?紐⑥븘 蹂닿린

  - ?뺣??섏? ?딅뒗?? ?섎씪 ???ш린 洹몃?濡?JPEG(?덉쭏 95)濡???ν븳?? ?꾩쿂由щ뒗 異붿텧湲곌? ?쒕떎.
  - ?대? ?덈뒗 移??ъ쭊? ?ㅼ떆 ?곗? ?딅뒗?? ?ㅼ떆 留뚮뱾?ㅻ㈃ --force.
  - 移몄씠 2媛쒕줈 ?섏삤吏 ?딆? ?ъ쭊? ??ν븯吏 ?딄퀬 紐⑸줉留?蹂댁뿬 以??

?ъ슜 (?꾨줈?앺듃 猷⑦듃?먯꽌):
  python scripts/split_uf_panels.py --src data/uf_dogs --dry-run          # 寃쎄퀎留?李얠븘??蹂닿퀬
  python scripts/split_uf_panels.py --src data/uf_dogs --contact-sheet    # ???+ 紐⑥븘 蹂닿린

?ъ쭊怨?移??ъ쭊, 紐⑥븘 蹂닿린??data/ ?꾨옒?먮쭔 ?먭퀬 git쨌蹂닿퀬?쑣룸컻?쒖뿉 ?ｌ? ?딅뒗??(UF ?댁슜 議곌굔).
"""
import argparse
import collections
import csv
import os
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

NAMES = ["face", "body"]          # ?쇱そ ???ㅻⅨ履??쒖꽌


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True 媛 ?댁뼱吏?援ш컙?ㅼ쓽 (?쒖옉, ??. ?앹? ?ы븿?섏? ?딅뒗??"""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def find_panels(img: Image.Image, white: int, frac: float, min_size: int, min_gap: int) -> list[tuple]:
    """移몃뱾??(x0, y0, x1, y1). ?쇱そ遺??"""
    a = np.asarray(img.convert("RGB"))
    is_white = a.min(axis=2) >= white                       # (H, W)
    content = is_white.mean(axis=0) < frac                  # ?щ갚???꾨땶 ??
    cols = runs(content)
    merged = []                                             # 醫곸? ????移??덉쓽 ??踰???? 媛숈? 移몄쑝濡?蹂몃떎
    for x0, x1 in cols:
        if merged and x0 - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], x1)
        else:
            merged.append((x0, x1))
    boxes = []
    for x0, x1 in merged:
        if x1 - x0 < min_size:
            continue
        rows = runs(is_white[:, x0:x1].mean(axis=1) < frac)
        if not rows:
            continue
        y0, y1 = rows[0][0], rows[-1][1]
        if y1 - y0 >= min_size:
            boxes.append((x0, y0, x1, y1))
    return boxes


def frame_width(m: np.ndarray, box: tuple, side: str, max_w: int = 20) -> int:
    """移몄쓽 ??蹂?먯꽌 ?덉そ?쇰줈 ?뚮몢由?諛앷린媛 怨좊Ⅸ ?낆? ?뚯깋 以?媛 紐?以??댁뼱吏?붿?.

    m: 梨꾨꼸 理쒖넖媛?(H, W). ?κ렐 紐⑥꽌由щ? ?쇳븯?ㅺ퀬 以꾩쓽 媛?대뜲 60% 留?蹂몃떎.
    """
    x0, y0, x1, y1 = box
    n = 0
    for k in range(max_w):
        if side in ("left", "right"):
            x = x0 + k if side == "left" else x1 - 1 - k
            lo, hi = y0 + int(0.2 * (y1 - y0)), y1 - int(0.2 * (y1 - y0))
            line = m[lo:hi, x]
        else:
            y = y0 + k if side == "top" else y1 - 1 - k
            lo, hi = x0 + int(0.2 * (x1 - x0)), x1 - int(0.2 * (x1 - x0))
            line = m[y, lo:hi]
        if line.std() < 4 and 190 <= np.median(line) <= 232:
            n += 1
        else:
            break
    return n


def contact_sheet(files: list[Path], out: Path, per_row: int = 10, cell: int = 110) -> None:
    rows = (len(files) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * cell, rows * (cell + 12)), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        im.thumbnail((cell - 4, cell - 4))
        x, y = (i % per_row) * cell, (i // per_row) * (cell + 12)
        d.text((x + 2, y), f.stem.split("_")[0], fill="black")
        sheet.paste(im, (x + 2, y + 12))
    sheet.save(out, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/uf_dogs")
    ap.add_argument("--white", type=int, default=235, help="??梨꾨꼸 紐⑤몢 ??媛??댁긽?대㈃ ?곗깋?쇰줈 蹂몃떎")
    ap.add_argument("--frac", type=float, default=0.99, help="?????????쎌? 鍮꾩쑉????媛??댁긽?대㈃ ?щ갚")
    ap.add_argument("--min-size", type=int, default=60, help="移몄쓽 理쒖냼 媛濡쑣룹꽭濡?px)")
    ap.add_argument("--min-gap", type=int, default=2, help="?대낫??醫곸? ???덉? 移?寃쎄퀎濡?蹂댁? ?딅뒗??px)")
    ap.add_argument("--keep-frame", action="store_true", help="?뚯깋 ?뚮몢由щ? ?섎씪 ?댁? ?딅뒗??)
    ap.add_argument("--dry-run", action="store_true", help="寃쎄퀎留?李얠븘 蹂닿퀬?섍퀬 ??ν븯吏 ?딅뒗??)
    ap.add_argument("--force", action="store_true", help="?대? ?덈뒗 移??ъ쭊???ㅼ떆 ?대떎")
    ap.add_argument("--contact-sheet", action="store_true", help="移??ъ쭊 紐⑥븘 蹂닿린瑜?panels_check/ ??留뚮뱺??)
    args = ap.parse_args()
    src = Path(args.src)
    out = src / "panels"

    with open(src / "photos.csv", encoding="utf-8-sig") as f:
        photos = [(r["dog_id"], r["file"]) for r in csv.DictReader(f)]

    found = []                                   # (dog_id, file, (W, H), boxes)
    for dog_id, fname in photos:
        img = Image.open(src / "photos" / fname)
        found.append((dog_id, fname, img.size, find_panels(img, args.white, args.frac, args.min_size, args.min_gap)))

    # ?뚮몢由??먭퍡: 移몃쭏????蹂?먯꽌 ?ш퀬, ?꾩껜 以묒븰媛믪쓣 ?대떎
    measured = collections.defaultdict(list)
    for dog_id, fname, _, boxes in found:
        m = np.asarray(Image.open(src / "photos" / fname).convert("RGB")).min(axis=2).astype(float)
        for box in boxes:
            for side in ("left", "right", "top", "bottom"):
                measured[side].append(frame_width(m, box, side))
    all_w = [w for ws in measured.values() for w in ws]
    frame = 0 if (args.keep_frame or not all_w) else int(statistics.median(all_w))
    raw = found
    found = [(d, f, size, [(x0 + frame, y0 + frame, x1 - frame, y1 - frame) for x0, y0, x1, y1 in boxes])
             for d, f, size, boxes in raw]

    two = [f for f in found if len(f[3]) == 2]
    med = {}
    if two:
        for k, name in enumerate(NAMES):
            med[name] = (statistics.median(b[3][k][2] - b[3][k][0] for b in two),
                         statistics.median(b[3][k][3] - b[3][k][1] for b in two))

    rows, problems, n_saved, n_kept = [], [], 0, 0
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    for dog_id, fname, (W, H), boxes in found:
        if len(boxes) != 2:
            problems.append(f"{dog_id} ({fname}, {W}x{H}): 移?{len(boxes)}媛?{boxes}")
            continue
        for name, (x0, y0, x1, y1) in zip(NAMES, boxes):
            w, h = x1 - x0, y1 - y0
            check = []
            if abs(w - med[name][0]) > 0.15 * med[name][0]:
                check.append(f"媛濡쒓? 以묒븰媛?{med[name][0]:.0f})怨?15% ?섍쾶 ?ㅻ쫫")
            if abs(h - med[name][1]) > 0.15 * med[name][1]:
                check.append(f"?몃줈媛 以묒븰媛?{med[name][1]:.0f})怨?15% ?섍쾶 ?ㅻ쫫")
            pname = f"{Path(fname).stem}_{name}.jpg"
            if not args.dry_run:
                target = out / pname
                if target.exists() and not args.force:
                    n_kept += 1
                else:
                    tmp = target.with_name(target.name + ".tmp")
                    Image.open(src / "photos" / fname).convert("RGB").crop((x0, y0, x1, y1)).save(
                        tmp, format="JPEG", quality=95)
                    os.replace(tmp, target)
                    n_saved += 1
            rows.append([dog_id, name, pname, w, h, x0, y0, x1, y1, fname, " | ".join(check)])

    # ---- 蹂닿퀬 ----
    print(f"?ъ쭊 {len(found)}??| ?먮낯 ?ш린: {dict(collections.Counter(f[2] for f in found).most_common(4))} ??"
          f"{len({f[2] for f in found})}醫?)
    print("移???遺꾪룷:", dict(sorted(collections.Counter(len(f[3]) for f in found).items())))

    def dist(vals):
        v = sorted(vals)
        return f"理쒖냼 {v[0]:>3} / 以묒븰 {v[len(v) // 2]:>3} / 理쒕? {v[-1]:>3}"
    print("\n?뚮몢由??먭퍡 痢≪젙 (px, 移몄쓽 ??蹂)")
    for side, label in (("left", "?쇱そ"), ("right", "?ㅻⅨ履?), ("top", "??), ("bottom", "?꾨옒")):
        c = collections.Counter(measured[side])
        print(f"  {label:<4}: 以묒븰 {int(statistics.median(measured[side]))} | 遺꾪룷 {dict(sorted(c.items()))}")
    print(f"  ????蹂?먯꽌 ?섎씪 ?대뒗 ?먭퍡: {frame}px" + (" (--keep-frame)" if args.keep_frame else " (?꾩껜 以묒븰媛?"))
    raw_two = [f for f in raw if len(f[3]) == 2]
    if raw_two:
        gaps = sorted(f[3][1][0] - f[3][0][2] for f in raw_two)
        print(f"移??ъ씠 ?쒕갚 ???뚮몢由?諛붽묑 湲곗?): 理쒖냼 {gaps[0]} / 以묒븰 {gaps[len(gaps) // 2]} / 理쒕? {gaps[-1]} px")
    if two:
        print("\n移?2媛쒖씤 ?ъ쭊???꾩튂 (px, ?뚮몢由щ? 類 ??")
        print("  ?쇱そ 移?x ?쒖옉 :", dist([f[3][0][0] for f in two]))
        print("  ?쇱そ 移?x ??  :", dist([f[3][0][2] for f in two]))
        print("  ?ㅻⅨ履?移?x ?쒖옉:", dist([f[3][1][0] for f in two]))
        print("  ?ㅻⅨ履?移?x ??:", dist([f[3][1][2] for f in two]))
        print("  ?쇱そ 移? 媛濡쑦쀬꽭濡?", dist([f[3][0][2] - f[3][0][0] for f in two]), "횞",
              dist([f[3][0][3] - f[3][0][1] for f in two]))
        print("  ?ㅻⅨ履?移?媛濡쑦쀬꽭濡?", dist([f[3][1][2] - f[3][1][0] for f in two]), "횞",
              dist([f[3][1][3] - f[3][1][1] for f in two]))
        wider_left = [f[0] for f in two if (f[3][0][2] - f[3][0][0]) >= (f[3][1][2] - f[3][1][0])]
        print(f"  ?쇱そ 移몄씠 ?ㅻⅨ履?移몃낫???볤굅??媛숈? ?ъ쭊: {len(wider_left)}??{wider_left}")
        short = sum(1 for r in rows if min(r[3], r[4]) < 224)
        print(f"  吏㏃? 蹂??224px 誘몃쭔??移? {short} / {len(rows)}")
    print(f"\n[移몄씠 2媛쒓? ?꾨땶 ?ъ쭊] {len(problems)}??)
    for p in problems:
        print("  ", p)
    flagged = [r for r in rows if r[10]]
    print(f"[?ш린媛 ?ㅻⅨ ?ъ쭊?ㅺ낵 ?ㅻⅨ 移? {len(flagged)}媛?)
    for r in flagged:
        print(f"   {r[2]}  {r[3]}x{r[4]}  x={r[5]}~{r[7]}  {r[10]}")
    print("\n?ъ쭊蹂??꾩튂 ??(?꾩껜??panels.csv):")
    print("   dog_id  ?먮낯      ?쇱そ 移?x0~x1 (媛濡쑦쀬꽭濡?   ?ㅻⅨ履?移?x0~x1 (媛濡쑦쀬꽭濡?")
    for dog_id, fname, (W, H), boxes in found[:8]:
        if len(boxes) == 2:
            (a0, b0, a1, b1), (c0, d0, c1, d1) = boxes
            print(f"   {dog_id}  {W}x{H}   {a0:>3}~{a1:<3} ({a1 - a0}횞{b1 - b0})          {c0:>3}~{c1:<3} ({c1 - c0}횞{d1 - d0})")

    if args.dry_run:
        print("\n(--dry-run: ??ν븯吏 ?딆쓬)")
        return
    target = src / "panels.csv"
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dog_id", "panel", "file", "width", "height", "x0", "y0", "x1", "y1", "src_file", "check"])
        w.writerows(rows)
    os.replace(tmp, target)
    print(f"\n移??ъ쭊 {len(rows)}??(?덈줈 ???{n_saved}, ?대? ?덉쓬 {n_kept}) ??{out}")
    print(f"?????{target}")
    if args.contact_sheet:
        cdir = src / "panels_check"
        cdir.mkdir(exist_ok=True)
        for name in NAMES:
            files = [out / r[2] for r in rows if r[1] == name]
            for k in range(0, len(files), 50):
                contact_sheet(files[k:k + 50], cdir / f"sheet_{name}_{k // 50 + 1}.jpg")
        print(f"紐⑥븘 蹂닿린 ??{cdir}  (?덉쑝濡??뺤씤?? 諛뽰쑝濡??대낫?댁? ?딅뒗??")


if __name__ == "__main__":
    main()

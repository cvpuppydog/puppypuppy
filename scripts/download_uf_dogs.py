"""UF Shelter Medicine 'Dog Breed Identification Photo Chart' ???(援먯쑁 紐⑹쟻).

?ъ슜:
  pip install requests beautifulsoup4
  python download_uf_dogs.py                     # 湲곕낯: ./uf_dogs ?????
  python download_uf_dogs.py data/uf_dogs
  python download_uf_dogs.py data/uf_dogs --refresh   # page.html ???ㅼ떆 諛쏆쓬

留뚮뱶??寃?
  page.html      ?섏씠吏 ?먮낯 (DNA 鍮꾩쑉????꺼 ?곸쓣 ??釉뚮씪?곗?濡??댁뼱 遊?
  page_text.txt  ?섏씠吏 湲?먮쭔 (寃?됀룸났?ъ슜)
  photos/        UFxxx.jpg 泥섎읆 媛?踰덊샇濡???ν븳 ?ъ쭊
  photos.csv     dog_id, ?뚯씪紐? ?먮낯 二쇱냼, alt 湲??

媛?踰덊샇????媛??됱쓽 ?쒕ぉ("Dog 92")?먯꽌 ?쎈뒗?? ?ъ쭊??alt 湲?먯? ?뚯씪紐낆? ?由?怨녹씠 ?덉뼱
(Dog 92 ??alt 媛 "dog 89", Dog 102 ???뚯씪紐낆씠 dog-1021.jpg) ?쒕ぉ???놁쓣 ?뚮쭔 ?대떎.

?댁뼱??諛쏄린: ?대? ?덈뒗 page.html 怨??ъ쭊? ?ㅼ떆 ?붿껌?섏? ?딅뒗?? ?ъ쭊? ?꾩떆 ?뚯씪???????대쫫??諛붽씔??

二쇱쓽: ?ъ쭊? ?섏뾽 ?꾨줈?앺듃 ?ㅽ뿕?먮쭔 ?곌퀬 蹂닿퀬?쑣룸컻?쑣텴itHub ?깆뿉 ?ｌ? ?딅뒗??
     (UF ?댁슜 議곌굔: 援먯쑁 紐⑹쟻 ??μ? ?덉슜, 寃뚯옱???쒕㈃ ?덈씫 ?꾩슂).
"""
import csv
import os
import re
import sys
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

URL = ("https://sheltermedicine.vetmed.ufl.edu/research/current-studies/"
       "dog-breed-identification/dog-breed-dna-and-survey-results/")
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = ARGS[0] if ARGS else "uf_dogs"
REFRESH = "--refresh" in sys.argv
HEADERS = {"User-Agent": "Mozilla/5.0 (university class project; educational use)"}
DOG_RE = re.compile(r"dog[\s_-]*0*(\d{1,3})(?!\d)", re.I)
WAIT = 1.0                                                      # ?붿껌 ?ъ씠 媛꾧꺽(珥?. ?쒕쾭??遺??二쇱? ?딄린


def get(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r


def dog_number(img):
    """(媛?踰덊샇, 踰덊샇瑜??쎌? 怨?. ???쒕ぉ ???뚯씪紐???alt ?쒖꽌."""
    tr = img.find_parent("tr")
    if tr is not None:
        for h in tr.find_all(["h2", "h3", "h4"]):
            m = DOG_RE.search(h.get_text(" ", strip=True))
            if m:
                return int(m.group(1)), "?쒕ぉ"
    src = img.get("data-src") or img.get("data-lazy-src") or img.get("src") or ""
    m = DOG_RE.search(os.path.basename(src))
    if m:
        return int(m.group(1)), "?뚯씪紐?
    m = DOG_RE.search(img.get("alt") or "")
    if m:
        return int(m.group(1)), "alt"
    return None, None


def main():
    os.makedirs(f"{OUT}/photos", exist_ok=True)
    page = f"{OUT}/page.html"
    if os.path.exists(page) and not REFRESH:
        print("page.html ???대? ?덉뼱 ?ㅼ떆 諛쏆? ?딆쓬 (--refresh 濡??ㅼ떆 諛쏄린)")
        with open(page, encoding="utf-8") as f:
            html = f.read()
    else:
        html = get(URL).text
        with open(page, "w", encoding="utf-8") as f:
            f.write(html)
        time.sleep(WAIT)
    soup = BeautifulSoup(html, "html.parser")
    with open(f"{OUT}/page_text.txt", "w", encoding="utf-8") as f:
        f.write(soup.get_text("\n", strip=True))

    imgs = soup.find_all("img")
    print(f"?섏씠吏???대?吏 ?쒓렇: {len(imgs)}媛?)
    rows, count, skipped, failed, n_kept, n_new = [], {}, [], [], 0, 0
    for img in imgs:
        src = img.get("data-src") or img.get("data-lazy-src") or img.get("src") or ""
        alt = img.get("alt") or ""
        num, where = dog_number(img)
        if not src or num is None:
            if src:
                skipped.append(src)
            continue
        dog_id = f"UF{num:03d}"
        if where != "?쒕ぉ":
            print(f"二쇱쓽: {dog_id} 踰덊샇瑜?{where}?먯꽌 ?쎌쓬 (???쒕ぉ ?놁쓬)")
        src = urljoin(URL, src)
        full = re.sub(r"-\d+x\d+(\.\w+)$", r"\1", src)      # ?몃꽕??二쇱냼硫??먮낯 ?ш린 二쇱냼 癒쇱? ?쒕룄
        n = count.get(dog_id, 0)                                # 媛숈? 媛쒖쓽 ??踰덉㎏ ?ъ쭊?대㈃ _2
        count[dog_id] = n + 1
        stem = f"{dog_id}{'' if n == 0 else f'_{n + 1}'}"
        ext = os.path.splitext(full.split("?")[0])[1].lower() or ".jpg"
        name = stem + ext
        if os.path.exists(f"{OUT}/photos/{name}"):              # ?대? 諛쏆? ?ъ쭊? 嫄대꼫?
            rows.append([dog_id, name, full, alt])
            n_kept += 1
            continue
        saved = None
        for u in dict.fromkeys([full, src]):
            try:
                r = get(u)
            except requests.RequestException:
                time.sleep(WAIT)
                continue
            if r.headers.get("content-type", "").startswith("image"):
                tmp = f"{OUT}/photos/{name}.tmp"
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, f"{OUT}/photos/{name}")
                saved = (name, u)
                break
            time.sleep(WAIT)
        if saved:
            rows.append([dog_id, saved[0], saved[1], alt])
            n_new += 1
            print("???", saved[0])
        else:
            failed.append((dog_id, src))
            print("?ㅽ뙣:", dog_id, src)
        time.sleep(WAIT)

    tmp = f"{OUT}/photos.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dog_id", "file", "url", "alt"])
        w.writerows(rows)
    os.replace(tmp, f"{OUT}/photos.csv")

    dogs = sorted({r[0] for r in rows})
    print(f"\n?ъ쭊 {len(rows)}??(?덈줈 諛쏆쓬 {n_new}, ?대? ?덉쓬 {n_kept}), 媛?{len(dogs)}留덈━ ??{OUT}")
    print(f"?ㅽ뙣 {len(failed)}嫄?", failed)
    extra = sorted(set(os.listdir(f"{OUT}/photos")) - {r[1] for r in rows})
    if extra:
        print("photos.csv ???녿뒗 ?뚯씪(?덉쟾 ?ㅽ뻾???④릿 寃껋씪 ???덉쓬. 吏?곗? ?딄퀬 洹몃?濡???:", extra)
    if not rows:
        print("媛??ъ쭊??李얠? 紐삵븿. ?대?吏 二쇱냼 ?덉떆(援ъ“ ?뺤씤??:")
        for s in skipped[:15]:
            print("  ", s)


if __name__ == "__main__":
    main()

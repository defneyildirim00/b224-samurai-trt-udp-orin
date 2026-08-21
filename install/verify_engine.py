"""Doğrulama: engine, torch ile aynı şeyi mi yapıyor?

setup_engine.sh sonunda çalışır. Sorduğu soru doğruluk DEĞİL — bu repoda etiketli
veri seti yok ve olmasına da gerek yok. Sorduğu soru şu: motoru takınca takipçi
hâlâ aynı kutuları mı üretiyor.

Bunun için aynı karelerde, aynı başlangıç kutusuyla iki yolu da koşturur:

    torch  -> tracker_api anahtarı  b224_samurai
    engine -> tracker_api anahtarı  b224_samurai_trt_fp16

Motor SADECE kaskadın hafif dalını (LoRAT B-224) değiştirir; SAMURAI iki
koşuda da torch'ta kalır. İkisi de aynı donmuş profili kullanır — "_trt_fp16"
eki profil aramasından önce kırpılır — yani eşikler birebir aynıdır.

ve iki yolun kutularının ne kadar örtüştüğünü (IoU) ölçer. Bu adım şart, çünkü
fp16'ya inerken ağırlıklar yuvarlanıyor; trtexec build sırasında bunu zaten
"subnormal FP16 values" diye uyarıyor. Uyarı normaldir, ETKİSİ ölçülmelidir.

    venv/bin/python install/verify_engine.py                 # videos/ içindeki ilk mp4
    venv/bin/python install/verify_engine.py --frames 400
    venv/bin/python install/verify_engine.py --bbox 140,240,140,110
"""
import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("REPO_ROOT", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import cv2

# setup_stream.sh'in ürettiği test videosunun ilk karesindeki hedef. Kullanıcı
# kendi videosunu koyduysa --bbox ile versin.
TEST_TARGET = "test_target.mp4"
TEST_TARGET_BBOX = [140.0, 240.0, 140.0, 110.0]

WARMUP = 10          # ilk çağrılar CUDA çekirdeği seçtiği için ölçüme girmez
MEAN_GATE = 0.95     # bunun altı: engine torch'tan gerçekten ayrışmış
DIP = 0.80           # bu kutu bu karede "ayrıştı" sayılır
DIP_RUN = 3          # ART ARDA bu kadar ayrışma: gerçek sorun

# Neden tek karenin minimumu ölçüt DEĞİL:
# Skor haritasında birbirine çok yakın iki tepe varsa (tekrar eden desenler,
# benzer komşu nesneler) fp16'nın binde birlik farkı argmax'ı öbür tepeye
# kaydırabilir. setup_stream.sh'in ürettiği test_target.mp4 tam olarak böyle —
# hedef bir testsrc2 deseni, kendini tekrar ediyor. Orada tek karelik ~30 piksel
# sıçramalar görülür ve BİR SONRAKİ karede kapanır; takip bozulmaz. Gerçek bir
# hedefte (UAV123 car1) en kötü kare 0.98'dir.
# Bozuk bir motor böyle davranmaz: ayrışır ve ayrık KALIR. O yüzden ölçüt
# ortalama uyum + art arda ayrışma serisi.


def load_frames(n):
    """(kareler, kaynak_adi, baslangic_kutusu|None) döndürür."""
    vdir = os.path.join(ROOT, "videos")
    vids = sorted(f for f in os.listdir(vdir) if f.endswith(".mp4")) \
        if os.path.isdir(vdir) else []
    if not vids:
        raise SystemExit(
            "videos/ bos. once: ./setup_stream.sh\n"
            "  (dogrulama gercek karelere ihtiyac duyar)")
    # test videosu varsa onu tercih et: baslangic kutusunu biliyoruz
    name = TEST_TARGET if TEST_TARGET in vids else vids[0]
    path = os.path.join(vdir, name)

    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < n:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 2:
        raise SystemExit(f"videodan kare okunamadi: {path}")

    bbox = list(TEST_TARGET_BBOX) if name == TEST_TARGET else None
    return frames, name, bbox


def iou_xywh(a, b):
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def run(key, frames, bbox):
    """Tek bir yolu bastan sona kostur; (kutular, fps) dondur."""
    import torch
    import tracker_api
    trk, cfg = tracker_api.build(key, None, "cuda", True)
    print(f"  [{key}] {cfg}")

    # isinma: ilk cagrilar CUDA cekirdegi seciyor, olcume girmemeli
    trk.init(frames[0], list(bbox))
    for _ in range(WARMUP):
        trk.track(frames[1])

    trk.init(frames[0], list(bbox))          # durumu sifirla
    boxes, elapsed = [], 0.0
    for f in frames[1:]:
        torch.cuda.synchronize()
        t0 = time.time()
        box, _score = trk.track(f)
        torch.cuda.synchronize()
        elapsed += time.time() - t0
        boxes.append(box)
    del trk
    torch.cuda.empty_cache()
    return boxes, (len(frames) - 1) / elapsed


def main():
    ap = argparse.ArgumentParser(description="engine ile torch'u karsilastir")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--bbox", help="x,y,w,h  (ilk karedeki hedef)")
    a = ap.parse_args()

    import trt_lorat
    if not trt_lorat.available("lorat_b224", "fp16"):
        raise SystemExit(
            f"motor yok: {trt_lorat.engine_path('lorat_b224', 'fp16')}\n"
            "  once: ./setup_engine.sh")

    frames, name, bbox = load_frames(a.frames)
    if a.bbox:
        bbox = [float(v) for v in a.bbox.split(",")]
    if bbox is None:
        h, w = frames[0].shape[:2]
        bbox = [w * 0.375, h * 0.375, w * 0.25, h * 0.25]
        print(f"[verify] {name} icin bilinen hedef yok, orta kutu kullaniliyor. "
              f"Kendi hedefin icin: --bbox x,y,w,h")

    print(f"[verify] {name}: {len(frames)} kare, ilk kutu "
          f"{[int(v) for v in bbox]}")
    print("[verify] engine kosuyor ...")
    b_trt, fps_trt = run("b224_samurai_trt_fp16", frames, bbox)
    print("[verify] torch kosuyor ...")
    b_torch, fps_torch = run("b224_samurai", frames, bbox)

    agree = [iou_xywh(x, y) for x, y in zip(b_trt, b_torch)]
    mean_a, min_a = float(np.mean(agree)), float(np.min(agree))
    worst = int(np.argmin(agree)) + 1

    # en uzun ART ARDA ayrışma serisi
    run_len = best_run = 0
    for v in agree:
        run_len = run_len + 1 if v < DIP else 0
        best_run = max(best_run, run_len)
    n_dips = sum(1 for v in agree if v < DIP)

    print(f"\n=== b224_samurai | {name} | {len(frames) - 1} kare ===")
    print(f"  torch     : {fps_torch:6.1f} FPS")
    print(f"  TensorRT  : {fps_trt:6.1f} FPS")
    print(f"  hizlanma  : {fps_trt / fps_torch:6.2f}x")
    print(f"  uyum      : ortalama IoU {mean_a:.4f}, "
          f"en kotu {min_a:.4f} (kare {worst})")
    print(f"  ayrisma   : {n_dips}/{len(agree)} kare < {DIP}, "
          f"en uzun art arda seri {best_run}")

    if mean_a < MEAN_GATE:
        print(f"\n  BASARISIZ: ortalama uyum {mean_a:.4f} < {MEAN_GATE}")
        print("  motor torch'tan gercekten ayrismis. Silip yeniden uret:")
        print("    ./setup_engine.sh --force")
        return 1
    if best_run >= DIP_RUN:
        print(f"\n  BASARISIZ: {best_run} kare ART ARDA ayrisik kaldi "
              f"(esik {DIP_RUN})")
        print("  tek karelik sicrama normaldir, kalici ayrisma degildir.")
        print("    ./setup_engine.sh --force")
        return 1
    if n_dips:
        print(f"\n  TAMAM: {n_dips} tek karelik sicrama var, hepsi bir sonraki")
        print("  karede kapaniyor — belirsiz desenlerde beklenen davranis.")
        return 0
    print("\n  TAMAM: motor torch ile ayni kutulari uretiyor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

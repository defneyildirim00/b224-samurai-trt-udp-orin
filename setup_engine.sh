#!/usr/bin/env bash
# ADIM 3/3 — TENSORRT MOTORU (kaskadın HAFİF dalı için).
#
# Kaskadın hafif dalını (LoRAT B-224) bu Jetson'a özel derler: torch modelini ONNX'e çıkarır, trtexec ile FP16
# motora dönüştürür ve motorun torch ile aynı kutuları ürettiğini doğrular.
#
#   ./setup_engine.sh              # motoru üret + doğrula
#   ./setup_engine.sh --check      # sadece doğrula, hiçbir şey üretme
#   ./setup_engine.sh --force      # motor varsa bile baştan üret
#   ./setup_engine.sh --keep-onnx  # 353 MB'lık ara dosyayı silme
#
# MOTOR TAŞINMAZ. trtexec derlerken bu çipte hangi çekirdeğin en hızlı olduğunu
# ölçüp dosyanın içine yazar. Başka bir cihazda —ya da JetPack/TensorRT sürümü
# değişince— o ölçüm geçersizdir: TensorRT "engine plan file across different
# models of devices" diye uyarır, yavaşlar veya hiç açılmaz. Bu yüzden motor
# repoya konmaz (.gitignore'da *.engine var); herkes kendi cihazında üretir.
#
# Süre: ~1-2 dakika. Disk: ~180 MB kalıcı (ara dosya silinir).
set -u
cd "$(dirname "$0")"
source ./env.sh

CHECK_ONLY=0; FORCE=0; KEEP_ONNX=""
for arg in "$@"; do
  case "$arg" in
    --check)     CHECK_ONLY=1 ;;
    --force)     FORCE=1 ;;
    --keep-onnx) KEEP_ONNX="--keep-onnx" ;;
    *) die "bilinmeyen argüman: $arg" ;;
  esac
done

ENGINE="$ENGINE_DIR/lorat_b224_fp16.engine"

# --------------------------------------------------------------- ön koşullar --
say "ön koşullar"
need_venv
ok "venv: $($PY -V 2>&1)"

# TensorRT python bağlaması: JetPack'in sistem paketi. venv
# --system-site-packages ile kurulduğu için görünür olmalı.
"$PY" - <<'EOF' || die "tensorrt python bağlaması yok. JetPack'in TensorRT paketini kur."
import sys
try:
    import tensorrt as trt
except ImportError:
    sys.exit(1)
print("  tensorrt", trt.__version__)
EOF
ok "tensorrt"

# trtexec: ONNX'i motora derleyen NVIDIA aracı.
TRTEXEC_BIN="${TRTEXEC:-}"
[ -z "$TRTEXEC_BIN" ] && TRTEXEC_BIN="$(command -v trtexec 2>/dev/null || true)"
[ -z "$TRTEXEC_BIN" ] && TRTEXEC_BIN="/usr/src/tensorrt/bin/trtexec"
[ -x "$TRTEXEC_BIN" ] || die "trtexec yok: $TRTEXEC_BIN
       başka yerdeyse: TRTEXEC=/yol/trtexec ./setup_engine.sh"
ok "trtexec: $TRTEXEC_BIN"

[ -s "$WEIGHTS/lorat/base.bin" ] || die "weights/lorat/base.bin yok. önce: ./setup_model.sh"
ok "ağırlıklar: $(du -h "$WEIGHTS/lorat/base.bin" | cut -f1)"

# ------------------------------------------------------------ --check modu --
if [ "$CHECK_ONLY" = 1 ]; then
  [ -s "$ENGINE" ] || die "motor yok: $ENGINE"
  ok "motor: $(du -h "$ENGINE" | cut -f1)"
  say "doğrulama"
  REPO_ROOT="$REPO_ROOT" "$PY" install/verify_engine.py || die "doğrulama başarısız"
  exit 0
fi

# ------------------------------------------------------------------- üretim --
if [ -s "$ENGINE" ] && [ "$FORCE" = 0 ]; then
  ok "motor zaten var: $(du -h "$ENGINE" | cut -f1) — baştan üretmek için --force"
else
  # ONNX (353 MB) + motor (179 MB) aynı anda diskte durur; ONNX sonra silinir.
  FREE_MB=$(df -Pm "$REPO_ROOT" | awk 'NR==2 {print $4}')
  [ "$FREE_MB" -gt 700 ] || die "diskte yer yok: ${FREE_MB} MB boş, ~700 MB gerekiyor"

  say "motor üretiliyor (ONNX -> trtexec, ~1-2 dk, ekran kartı tam yükte)"
  say "  trtexec 'subnormal FP16 values' diye uyarabilir — beklenen, ağırlıkların"
  say "  bir kısmı fp16'ya sığmayacak kadar küçük. Etkisi az sonra ölçülüyor."
  REPO_ROOT="$REPO_ROOT" ENGINE_DIR="$ENGINE_DIR" \
    "$PY" "$SRC/export_lorat_trt.py" $KEEP_ONNX || die "motor üretilemedi"
  [ -s "$ENGINE" ] || die "motor üretildi görünüyor ama dosya yok: $ENGINE"
  ok "motor: $(du -h "$ENGINE" | cut -f1)"
fi

# ---------------------------------------------------------------- doğrulama --
# Bu adım atlanamaz. fp16'ya inerken ağırlıklar yuvarlanıyor; motorun torch ile
# aynı kutuları ürettiğini ÖLÇMEDEN "hızlandı" demek anlamsız.
say "doğrulama (motor ile torch aynı karelerde karşılaştırılıyor)"
if ! ls "$VIDEO_DIR"/*.mp4 >/dev/null 2>&1; then
  warn "videos/ boş — doğrulama atlanıyor. Şunu çalıştır: ./setup_stream.sh && ./setup_engine.sh --check"
else
  REPO_ROOT="$REPO_ROOT" "$PY" install/verify_engine.py || die "doğrulama başarısız"
fi

echo
ok "MOTOR HAZIR"
echo "   ${B}./track.sh${N} artık motoru kullanıyor (TRACKER_KEY=b224_samurai_trt_fp16)"
echo "   torch ile karşılaştırmak için: ${B}TRACKER_KEY=b224_samurai ./track.sh${N}"
echo "   ${D}SAMURAI iki durumda da torch'ta — sadece hafif dal motorda.${N}"
echo
# Videonun adını doldur: publish.sh argümansız da ilk mp4'ü seçer, ama hangisi
# olduğunu görmek kopyala-yapıştır için kolaylık.
FIRST_VIDEO=$(ls "$VIDEO_DIR"/*.mp4 2>/dev/null | head -1)
echo "   3 terminal (hepsi bu makinede):"
echo "     ${B}1)${N} ./publish.sh${FIRST_VIDEO:+ $(basename "$FIRST_VIDEO")}"
echo "     ${B}2)${N} ./track.sh"
echo "     ${B}3)${N} ./view.sh"
echo
echo "   başka video      : ${B}./publish.sh /yol/video.mp4${N}"
echo "   izleyici başka makinede:"
echo "     ORIN'de         ${B}VIEW=<izleyici_ip>:1235 ./track.sh${N}"
echo "     o makinede      ${B}./view.sh 1235${N}   (ya da: vlc udp://@:1235)"
echo "   adresler/portlar : README bölüm 4 ve 5"

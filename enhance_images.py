import os
import sys
import json
import subprocess
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def ensure_packages():
    required = {
        "PIL": "pillow",
        "cv2": "opencv-python-headless",
        "numpy": "numpy",
    }
    for mod, pkg in required.items():
        try:
            __import__(mod)
        except ImportError:
            print(f"[INFO] Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageOps


def enhance_single_image(img_path: Path):
    """
    Khử mờ, cân bằng sáng tự nhiên, làm nét biên dịu và nâng độ phân giải 2x
    cho ảnh có chiều rộng < 1000px bằng Lanczos + làm mịn viền.
    """
    with Image.open(img_path) as pil_im:
        pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
        orig_w, orig_h = pil_im.size
        was_upscaled = False

        # Nâng độ phân giải 2x cho ảnh chiều rộng < 1000px bằng Lanczos
        if orig_w < 1000:
            new_w, new_h = orig_w * 2, orig_h * 2
            pil_im = pil_im.resize((new_w, new_h), Image.Resampling.LANCZOS)
            was_upscaled = True

        rgb = np.array(pil_im)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 1. Khử nhiễu hạt nhẹ, bảo toàn độ tự nhiên của làn da
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 4, 4, 7, 21)
    if was_upscaled:
        # Làm mịn viền nhẹ chống vỡ hạt sau khi upscale 2x
        smooth = cv2.bilateralFilter(denoised, d=5, sigmaColor=28, sigmaSpace=28)
        denoised = cv2.addWeighted(denoised, 0.72, smooth, 0.28, 0)

    # 2. Cân bằng tương phản cục bộ dịu (CLAHE trên kênh L của hệ màu LAB) để xóa lớp sương mờ
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.55, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    # Hòa trộn nhẹ giữa kênh L gốc và L đã CLAHE để màu da tự nhiên, không bị gắt
    l_blend = cv2.addWeighted(l_chan, 0.42, l_clahe, 0.58, 0)
    lab_enhanced = cv2.merge((l_blend, a_chan, b_chan))
    contrast_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 3. Bộ lọc tăng độ sắc nét biên (Unsharp Mask) vừa phải
    blur = cv2.GaussianBlur(contrast_bgr, (0, 0), sigmaX=1.35)
    sharpened = cv2.addWeighted(contrast_bgr, 1.48, blur, -0.48, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    final_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
    final_pil = Image.fromarray(final_rgb)
    final_w, final_h = final_pil.size

    # Lưu đè bản ảnh đã tối ưu chất lượng cao cho web
    save_kwargs = {"quality": 93, "optimize": True, "progressive": True}
    if img_path.suffix.lower() in {".jpg", ".jpeg"}:
        save_kwargs["subsampling"] = 0
        final_pil.save(img_path, format="JPEG", **save_kwargs)
    elif img_path.suffix.lower() == ".png":
        final_pil.save(img_path, format="PNG", optimize=True)
    else:
        out_jpg = img_path.with_suffix(".jpg")
        final_pil.save(out_jpg, format="JPEG", subsampling=0, **save_kwargs)

    return {
        "file": img_path.name,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "final_w": final_w,
        "final_h": final_h,
        "upscaled": was_upscaled,
        "low_res_origin": orig_w < 1280,
        "orientation": "portrait" if final_h > final_w * 1.08 else ("square" if abs(final_w - final_h) <= final_w * 0.12 else "landscape"),
    }


def main():
    base_dir = Path(__file__).resolve().parent
    images_dir = base_dir / "assets" / "images"
    if not images_dir.exists():
        print(f"[ERROR] Khong tim thay thu muc: {images_dir}")
        sys.exit(1)

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not files:
        print("[WARN] Khong co anh nao trong assets/images/")
        return

    report = []
    print(f"=== BAT DAU LAM NET & TOI UU {len(files)} ANH TRONG {images_dir} ===")
    for f in files:
        info = enhance_single_image(f)
        report.append(info)
        tag = " [UPSCALE 2x]" if info["upscaled"] else ""
        print(f"  + {info['file']}: {info['orig_w']}x{info['orig_h']} -> {info['final_w']}x{info['final_h']}{tag} ({info['orientation']})")

    meta_file = base_dir / "assets" / "images" / "photo_meta.json"
    meta_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== HOAN TAT! Da luu bao cao kich thuoc tai {meta_file} ===")


if __name__ == "__main__":
    main()

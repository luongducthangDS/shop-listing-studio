# Dữ liệu và model

## Amazon Berkeley Objects (ABO) — ảnh sản phẩm nguồn
- Nguồn: https://amazon-berkeley-objects.s3.amazonaws.com/ (metadata `images/metadata/images.csv.gz`, ảnh `images/original/<path>`).
- License: CC BY 4.0 (theo trang ABO; ghi công "Amazon Berkeley Objects", Collins et al., CVPR 2022). Không commit ảnh; chỉ commit script tải và manifest tham số.
- Chọn: `scripts/fetch_abo.py`, seed 0, 260 ảnh .jpg có cạnh ngắn 900–1600 px, tỉ lệ rộng/cao 0,8–1,25. Lưu ở `$STUDIO_CACHE/abo/original/<image_id>.jpg` (dấu `+` trong id đổi thành `_`). Revision: không có phiên bản ghim, tải ngày 2026-12-24 (unverified: S3 có thể đổi).

## Tập suy biến chất lượng (Q1)
- `scripts/build_synth.py` → `data/synth_manifest.json` (tham số từng mẫu; ảnh dựng lại bằng `studio.synth.render`, không lưu).
- Mỗi ảnh nguồn: 1 mẫu sạch (nhãn rỗng) + mỗi lỗi một mẫu nhẹ (nhãn rỗng, vẫn chấp nhận) và một mẫu rõ (nhãn = tên lỗi). Mỗi mẫu chỉ một lỗi. Riêng `lowres` chỉ có mẫu rõ; `edge` chỉ lấy ảnh nguồn mà vật thể chưa chạm mép (≥ 3 % lề).
- Dải tham số: xem `BANDS` trong `studio/synth.py` (blur: bán kính Gaussian 0,5–1 nhẹ / 3–6 rõ; dark: ×0,7–0,9 / ×0,2–0,4; bright: ×1,05–1,2 / ×1,6–2,2 rồi cắt 255; lowres: cạnh ngắn 240–560 px; edge: cắt 5–25 % bbox mỗi cạnh = chạm mép, giữ lề 5–15 % = không chạm). Khoảng cách giữa dải nhẹ và rõ cố ý để nhãn không mơ hồ.
- Chia dev/test theo ảnh nguồn bằng băm SHA-1 của id (chẵn = dev), nên không rò rỉ giữa hai tập. Seed manifest = 0.
- Số tự chạy ra (2026-12-24): 260 ảnh nguồn → 2210 mẫu. Dương dev: blur/dark/bright/lowres 141 mỗi lỗi, edge 46. Dương test: 119 mỗi lỗi, edge 19 (ít, CI sẽ rộng). Mẫu sạch: dev 610 / test 495 (kể cả mẫu nhẹ).
- Kiểm hình học: 130 mẫu edge dựng lại từ ảnh thật, nhãn khớp việc bbox có chạm mép (0 lệch).
- Giới hạn: nền ABO gần như trắng nên `bright` làm cháy ít thông tin hơn ảnh nền tối/lộn xộn; suy biến tổng hợp không thay thế ảnh chụp điện thoại thật.

## G1 Tách nền: model và tập mask
- Model: u2netp.onnx (U²-Net nhỏ, Apache-2.0, repo U-2-Net của Xuebin Qin). Lấy từ bản rembg `https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx`, 4 574 861 byte, sha256 `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8` (đo ngày 2026-12-25). Chạy bằng onnxruntime CPU, đầu vào 320×320.
- Tập mask: `finegrain/finegrain-product-masks-lite` (MIT), revision `17c618f809f87091e35533e0c4dacda065448d7d`, 120 ảnh sản phẩm + mask nhị phân (split test duy nhất). Tải bằng `scripts/fetch_g1.py` vào `$STUDIO_CACHE/g1`, không commit.
- Đo: `scripts/eval_segment.py u2netp|grabcut` → `data/seg_eval_*.json`. Ảnh và mask thu về cạnh dài ≤ 512 px trước khi đo; ngưỡng mask 0,5, không chọn tham số nào trên tập này. Boundary F: dung sai 2 px. CI 95 % bootstrap theo ảnh (1000 lần, seed 0). GrabCut: khung chữ nhật chừa lề 5 %, 5 vòng, chạy ở cạnh dài 320 px.

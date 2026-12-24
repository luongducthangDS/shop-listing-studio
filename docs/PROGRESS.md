# Progress

## Xong
- 2026-12-24: dựng repo, 6 docs, `studio/quality.py` điểm mờ bằng phương sai Laplacian và thống kê phơi sáng (tối, cháy sáng) trên ảnh xám numpy; 4 test.
- 2026-12-24: Q1 xong: `scripts/fetch_abo.py` (260 ảnh ABO, CC BY 4.0), `studio/synth.py`, `scripts/build_synth.py` → `data/synth_manifest.json` (2210 mẫu, dev/test chia theo ảnh nguồn); ghi `docs/DATA.md`; 8 test.

- 2026-12-24: Q2 xong: `studio/quality.py` (`features`, `pick_threshold`, `bootstrap_ci`, `check`, thông điệp tiếng Việt), `scripts/eval_quality.py` → `data/quality_eval.json`. Ngưỡng chọn trên dev (max F1), P/R trên test, CI 95 % bootstrap theo ảnh nguồn (1000 lần, seed 0). Mỗi lỗi: dương = nhãn lỗi đó, âm = mọi mẫu còn lại (kể cả lỗi khác). Số test (P / R): blur 0,66 / 0,67; dark 0,92 / 1,00; bright 0,34 / 0,59; lowres 0,96 / 1,00; edge 0,06 / 0,79 (19 dương). CI đầy đủ trong JSON. 11 test.
- 2026-12-25: G1 xong: `studio/segment.py` (u2netp onnxruntime, GrabCut, `iou`, `boundary_f`), `scripts/fetch_g1.py`, `scripts/eval_segment.py`; nguồn/license trong `docs/DATA.md`. Đo trên 120 ảnh finegrain-product-masks-lite (CPU 12 lõi, cạnh dài 512): u2netp IoU 0,535 [0,470–0,596], boundary F 0,497 [0,440–0,550], 0,48 s/ảnh (p95 0,63); GrabCut IoU 0,430 [0,367–0,489], boundary F 0,357 [0,310–0,402], 1,22 s/ảnh (p95 2,90). RAM: u2netp 78 MB sau khi nạp model, đỉnh cả process 938 MB (gồm giải mã ảnh gốc tới 12 MP và vùng nhớ onnxruntime); GrabCut đỉnh 431 MB. 3 test mới.

## Lỗi / còn hở
- Chưa có model L1. G1: IoU u2netp chỉ 0,535 (ảnh finegrain có cảnh khó, mask theo sản phẩm chính); chưa phân tích lỗi theo ảnh, chưa thử ngưỡng/kích thước đầu vào khác (không chọn trên tập này nên chưa có dev riêng). RAM đỉnh 938 MB vượt 512 MB của Render free: S3 phải giảm (giải mã ảnh nhỏ trước, giới hạn kích thước tải lên, tắt arena onnxruntime) hoặc dùng kết quả chạy sẵn. 0,1 CPU chưa đo. `edge` test chỉ 19 mẫu dương (CI rộng).
- Q2 yếu: bright (sat) P 0,34 vì nền ABO đã trắng; edge P 0,06 (nghi: nhiều ảnh nguồn sạch vốn chạm mép nên nhãn âm nhiễu, unverified); blur lẫn với ảnh thu nhỏ/cắt. Chưa thử đặc trưng khác.

## Bước tiếp
- C1: ghép ảnh nền trắng 1:1 từ mask (dùng `studio.segment.U2NetP.mask`).

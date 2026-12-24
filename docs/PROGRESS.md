# Progress

## Xong
- 2026-12-24: dựng repo, 6 docs, `studio/quality.py` điểm mờ bằng phương sai Laplacian và thống kê phơi sáng (tối, cháy sáng) trên ảnh xám numpy; 4 test.
- 2026-12-24: Q1 xong: `scripts/fetch_abo.py` (260 ảnh ABO, CC BY 4.0), `studio/synth.py`, `scripts/build_synth.py` → `data/synth_manifest.json` (2210 mẫu, dev/test chia theo ảnh nguồn); ghi `docs/DATA.md`; 8 test.

## Lỗi / còn hở
- Chưa có model hay số đo P/R. `edge` test chỉ 19 mẫu dương (CI rộng).

## Bước tiếp
- Q2: chọn ngưỡng trên dev, P/R + CI trên test.

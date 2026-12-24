# shop-listing-studio: agent notes

Ảnh sản phẩm → bộ ảnh chuẩn sàn + nội dung đăng bán: kiểm chất lượng ảnh, tách nền (u2netp, Apache-2.0), nền trắng 1:1, gợi ý tiêu đề/thuộc tính (VLM tuỳ chọn). Đo P/R kiểm chất lượng trên tập suy biến có nhãn, IoU tách nền, độ đúng thuộc tính.

Đọc trước: [docs/RULES.md](docs/RULES.md) > [docs/PRD.md](docs/PRD.md) > [ARCHITECTURE](docs/ARCHITECTURE.md), [DESIGN](docs/DESIGN.md), [TASKS](docs/TASKS.md), [PROGRESS](docs/PROGRESS.md).

## Trạng thái (2026-12-24)
- Q1 xong: tập suy biến từ ABO (`docs/DATA.md`, `data/synth_manifest.json`). Chạy lại: `scripts/fetch_abo.py` rồi `scripts/build_synth.py` (đặt `STUDIO_CACHE`). Q2 xong: `scripts/eval_quality.py` (~3 phút) → `data/quality_eval.json`; bright/edge yếu (xem PROGRESS).
- G1 xong (2026-12-25): `studio/segment.py`, `scripts/fetch_g1.py` + `eval_segment.py` → `data/seg_eval_*.json`; u2netp IoU 0,535 > GrabCut 0,430 trên 120 ảnh (xem PROGRESS). Cần `onnxruntime opencv-python-headless pyarrow psutil` trong venv.
- Việc tiếp: mục đầu tiên chưa tick trong `docs/TASKS.md`.

## Gotchas
- Dùng `.venv/Scripts/python.exe`; `python` trên PATH là venv của fraud-graph.
- Dữ liệu/model tải về để ngoài repo qua biến `STUDIO_CACHE` (bộ chạy đêm đặt bằng thư mục cache trong prompt). Thư viện nặng (onnxruntime, sherpa-onnx...) có thể cài vào venv trong cache, import kiểu lazy để test lõi chỉ cần pytest.
- Auto mode hay chặn chạy file exe tải về; chỉ dùng runtime cài bằng pip.
- Model ASR tiếng Việt đã đo sẵn ở repo anh em `../vi-asr-bench` (Zipformer-30M, Gipformer-68M, viet-asr qua sherpa-onnx; PhoWhisper gated). Đọc code ở đó để dùng lại, không copy số đo.

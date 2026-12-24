# Tasks

- [x] Điểm mờ (phương sai Laplacian) và thống kê phơi sáng trên ảnh xám numpy (`studio/quality.py`, test).
- [x] **Q1 Tập suy biến** từ ảnh sản phẩm license mở (ghi `docs/DATA.md`): làm mờ Gaussian, giảm/tăng sáng, thu nhỏ, cắt mép với tham số biết trước → nhãn lỗi; chia dev/test cố định.
- [ ] **Q2 Kiểm chất lượng** ngưỡng chọn trên dev cho từng lỗi (mờ, tối, cháy sáng, độ phân giải, chạm mép); P/R có CI trên test; thông điệp hướng dẫn chụp lại tiếng Việt.
- [ ] **G1 Tách nền** u2netp (onnxruntime) + baseline GrabCut; IoU/boundary F trên tập có mask công khai; RAM và thời gian CPU.
- [ ] **C1 Ghép ảnh** nền trắng, căn giữa theo bbox mask, lề 8–10 %, vuông 1:1, ≥ 800 px; test trên ảnh tổng hợp (vật thể biết vị trí).
- [ ] **L1 Nội dung** VLM mở chạy CPU (hoặc API tuỳ chọn) → thuộc tính + tiêu đề + mô tả; luật kiểm tiêu đề; độ đúng thuộc tính trên tập có nhãn.
- [ ] **S1 Sản phẩm: API** `app/main.py` FastAPI: endpoint xử lý chính (giới hạn dung lượng/độ dài, kiểm định dạng bằng nội dung file chứ không bằng đuôi), `/healthz`, `/api/samples`. Không lưu file người dùng. Test bằng TestClient với dữ liệu tự sinh.
- [ ] **S2 Sản phẩm: giao diện** trang HTML/JS theo `docs/DESIGN.md`: luồng chính, nút "Dùng mẫu", trang Đánh giá, ghi license model. Mở bằng Playwright ở 390 px và 1440 px, xem console sạch, chụp ảnh vào `docs/img/`.
- [ ] **S3 Sản phẩm: deploy-ready** `Dockerfile` đọc `$PORT`, model tải lúc build (revision ghim). Đích: Render free (512 MB RAM, 0,1 CPU, ngủ sau 15 phút). Đo RAM đỉnh bằng `docker run --memory=512m` và thời gian xử lý dữ liệu mẫu, ghi vào README. Phần không vừa 512 MB/0,1 CPU thì dùng kết quả chạy sẵn cho dữ liệu mẫu, ghi rõ trên giao diện. README: link demo ở đầu (`TODO: link` tới khi deploy), ảnh chụp, không hướng dẫn người dùng cuối chạy local. Deploy thật do phiên ban ngày làm (user đã cho phép), không phải bộ chạy đêm.
- [ ] **F1 README**: luồng, bảng số đo, giới hạn.

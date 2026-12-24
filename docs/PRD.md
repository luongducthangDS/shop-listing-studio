# PRD: shop-listing-studio

## Vấn đề
Người bán nhỏ trên sàn TMĐT chụp ảnh bằng điện thoại: mờ, tối, nền lộn xộn, sản phẩm lệch khung; tiêu đề thiếu thuộc tính (màu, chất liệu, kích thước). Xử lý ảnh và viết nội dung cho mỗi sản phẩm mất nhiều phút, ảnh xấu làm giảm hiển thị và tỉ lệ mua.

## Cho ai
Người bán nhỏ, shop online. Người đọc portfolio: nhà tuyển dụng AI engineer mảng computer vision / thương mại điện tử.

## Luồng tạo giá trị
1–20 ảnh → kiểm chất lượng từng ảnh (mờ, thiếu sáng, cháy sáng, độ phân giải thấp, sản phẩm chạm mép) và nói cách chụp lại → tách nền → nền trắng, căn giữa, vuông 1:1, cạnh ≥ 800 px → gợi ý tiêu đề + thuộc tính + mô tả tiếng Việt → người bán sửa → tải ZIP ảnh + CSV.

## Mục tiêu
1. Kiểm chất lượng ảnh: precision/recall từng lỗi trên tập suy biến có nhãn (làm mờ, tối, cháy sáng, thu nhỏ với tham số biết trước) dựng từ ảnh license mở; ngưỡng chọn trên dev, báo trên test.
2. Tách nền: IoU/boundary F trên tập công khai có mask (kiểm license), so u2netp với baseline GrabCut (OpenCV) và một model nhỏ khác nếu vừa 512 MB.
3. Nội dung: độ đúng thuộc tính (loại, màu, chất liệu) trên tập ảnh có nhãn công khai (vd Amazon Berkeley Objects, CC BY 4.0; kiểm lại) với VLM mở chạy CPU hoặc VLM qua API tuỳ chọn; luật tiêu đề (độ dài, không nhồi từ khoá, không viết hoa toàn bộ) kiểm tự động.
4. **Sản phẩm dùng thử trên Render free**: kéo thả ảnh hoặc dùng ảnh mẫu, xem cảnh báo chất lượng + ảnh trước/sau, sửa tiêu đề/thuộc tính, tải ZIP + CSV.

## Không làm
- Không tự đăng lên sàn, không dùng tài khoản người bán.
- Không tạo ảnh sai sự thật về sản phẩm (không đổi màu/hình dáng, không thêm chi tiết), không lưu ảnh người dùng.
- Không dùng model license AGPL (vd YOLO của Ultralytics) để giữ repo dễ dùng lại.

## Tiêu chí xong
Mục tiêu 1–4 có số tự chạy ra, test xanh, sản phẩm deploy-ready.

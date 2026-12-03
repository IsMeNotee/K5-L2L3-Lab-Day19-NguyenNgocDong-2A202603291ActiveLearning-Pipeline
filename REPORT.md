# Báo cáo Day 19 · Active learning

Bản chạy dựng lại trên laptop từ ảnh gốc trong repo. Nhãn phiên này do Codex đối chiếu ảnh và chỉnh từ các đề xuất của mô hình. Số liệu lấy từ pipeline chạy lại trên laptop. Bài làm buổi sáng trên PC là một phiên riêng.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). So sánh trên cùng 30 ảnh test đã chốt trước baseline.
- **Box test** `car` 87, `truck` 7, `pedestrian` 10.
- **Vòng 0** Công cụ chọn 20 ảnh với seed `42`, trải qua nhiều đoạn ghi và giữ khoảng cách tối thiểu ba giây trong mỗi đoạn để giảm các khung gần trùng nhau.
- **Quy ước áp dụng** Pickup thùng thấp tính là `car` (`d19_037.jpg`, `d19_220.jpg`). Thùng rơ-moóc tách khỏi xe kéo không được gán (`d19_220.jpg`). Shuttle cỡ lớn và phần capo ở đáy ảnh được bỏ qua (`d19_084.jpg`).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.721 | 0.847 | 0.798 | 0.822 | 0.920 | 0.465 | 0.776 |
| round0 | 20 | 0.813 | 0.899 | 0.856 | 0.877 | 0.946 | 0.714 | 0.779 |
| round1 | 35 | 0.918 | 0.881 | 0.923 | 0.901 | 0.942 | 0.982 | 0.831 |
| round2 | 50 | 0.921 | 0.929 | 0.885 | 0.906 | 0.952 | 1.000 | 0.809 |

AP50 đánh giá dự đoán tại ngưỡng IoU 0,50. mAP50 lấy trung bình AP50 của các lớp có nhãn test. Precision, recall và F1 tính ở ngưỡng confidence 0,25.
Các vòng train chạy trên CPU với Ultralytics 8.4.214, cùng 50 epoch, ảnh đầu vào 640 và `freeze=23`. Dataloader dùng `workers=0` trên Windows.

## 3. Từng vòng active learning

| Vòng | Ảnh duyệt / ảnh chọn | Giữ / chỉnh / đổi lớp / thêm / xóa | Ví dụ ảnh bất định |
|---|---:|---|---|
| round1 | 15 / 15 | 68 / 3 / 3 / 6 / 10 | `d19_089.jpg` (0,9176). Ngược nắng, dãy xe đỗ ở bên trái có nhiều box sát nhau và xe trắng dễ lẫn vào vùng sáng. |
| round2 | 15 / 15 | 36 / 1 / 1 / 8 / 9 | `d19_286.jpg` (0,7332). Hai đề xuất `car` và `truck` chồng lên rơ-moóc lưới ở giữa khung. Sau khi đối chiếu, bỏ cả hai box đó. |

## 4. Phân tích

- **round2 so với baseline** `car` 0.920 → 0.952 (+0.032), `truck` 0.465 → 1.000 (+0.535), `pedestrian` 0.776 → 0.809 (+0.033).
- **Theo lớp** `truck` tăng mạnh nhất (+0,535 AP50). Một khả năng là nhãn bổ sung giúp model học cách phân biệt xe tải với pickup và rơ-moóc theo quy ước của bài. Bộ test chỉ có 7 box `truck` nên không thể suy ra AP50 1,000 sẽ lặp lại trên dữ liệu khác. `pedestrian` thấp nhất ở vòng cuối và giảm từ 0,831 xuống 0,809 so với vòng 1. Người bị che hoặc đang cúi là các ca khó còn thấy trong test.
- **Vòng 1 → vòng 2** mAP50 tăng từ 0,918 lên 0,921. Ở ngưỡng confidence 0,25, precision tăng từ 0,881 lên 0,929 còn recall giảm từ 0,923 xuống 0,885. Vòng cuối đưa ra ít dự đoán sai hơn nhưng cũng bỏ sót nhiều vật hơn ở ngưỡng này.
- **Bỏ sót** `d19_266.jpg`. Vòng 2 bỏ sót người áo sáng đang cúi trước cốp xe. Tư thế cúi và phần thân hòa vào nền tối của cốp có thể làm dấu hiệu về người kém rõ.
- **Nhận nhầm** `d19_253.jpg`. Vòng 2 gán `pedestrian` (confidence 0,734) cho người đang ngồi trên xe đạp ở mép phải. Khi box tập trung vào thân người, bánh xe và tư thế ngồi có thể ít ảnh hưởng đến dự đoán. Theo guideline, người đang đạp xe nằm ngoài lớp `pedestrian`.
- **Chọn ảnh** Vòng 0 có 51 box trên 20 ảnh (2,55 box/ảnh). Vòng 1 có 80 box trên 15 ảnh (5,33 box/ảnh) và vòng 2 có 46 box trên 15 ảnh (3,07 box/ảnh). Hai lượt chọn theo bất định tập trung nhiều ảnh đông xe, nhưng điểm cũng có thể cao vì nhầm vật ngoài ba lớp, như rơ-moóc ở `d19_286.jpg`.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi, với 7 box `truck` và 10 box `pedestrian`. Các ảnh cùng đoạn có bối cảnh chung nên mAP dễ dao động theo vài box. Thử nghiệm chưa đo được khả năng tổng quát sang tuyến đường hoặc camera khác.
- Bộ nhãn dựng lại sử dụng box gợi ý từ YOLO26 trong quá trình rà ảnh. Điều đó có thể làm phép đo thiên về các vật họ mô hình này dễ nhận ra. Muốn đánh giá độc lập hơn cần nhãn test được kiểm lại từ ảnh gốc.
- Dừng sau vòng 2 theo phạm vi bắt buộc. Nếu có thêm hai giờ, ưu tiên rà độc lập bộ test và kiểm nhãn `truck` và `pedestrian` trên đoạn ghi khác. Giữ riêng mọi kết quả của bộ test bổ sung.

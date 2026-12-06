# Báo cáo thực nghiệm dự án FinQA

Mục tiêu là độ chính xác thực thi khoảng 65–70%, ưu tiên truy xuất đủ dữ kiện và suy luận từ hai bước.
Các cấu hình sử dụng cùng 827 ID test. Cấu hình được chọn trên validation.
Khi suy luận, mô hình nhận câu hỏi và dữ liệu tài chính. Evaluator FinQA gốc so khớp kết quả với exe_ans.

## Truy xuất bằng chứng

| Cấu hình | K | Đủ bằng chứng, mọi câu | Đủ bằng chứng, từ 2 bước | Đủ bằng chứng, từ 3 bước |
| --- | ---: | ---: | ---: | ---: |
| tfidf | 15 | 729/827 (88.15%) | 327/358 (91.34%) | 56/62 (90.32%) |
| supervised | 15 | 782/827 (94.56%) | 346/358 (96.65%) | 61/62 (98.39%) |
| multistep | 15 | 796/827 (96.25%) | 352/358 (98.32%) | 61/62 (98.39%) |
| multistep | 20 | 813/827 (98.31%) | 356/358 (99.44%) | 62/62 (100.00%) |

## Suy luận và thực thi


| Mô hình | Tất cả | 1 bước | 2 bước | Từ 3 bước | Từ 2 bước |
| --- | ---: | ---: | ---: | ---: | ---: |
| zero_shot_program | 1/827 (0.12%) | 1/469 (0.21%) | 0/296 (0.00%) | 0/62 (0.00%) | 0/358 (0.00%) |
| full_uniform | 591/827 (71.46%) | 354/469 (75.48%) | 207/296 (69.93%) | 30/62 (48.39%) | 237/358 (66.20%) |
| full_step_aware | 592/827 (71.58%) | 355/469 (75.69%) | 205/296 (69.26%) | 32/62 (51.61%) | 237/358 (66.20%) |

### Phân tích lỗi nhiều bước

- zero_shot_program sinh thiếu bước ở 62/358 (17.32%) câu từ hai bước.
- full_uniform sinh thiếu bước ở 80/358 (22.35%) câu từ hai bước.
- full_step_aware sinh thiếu bước ở 78/358 (21.79%) câu từ hai bước.
- Chênh lệch Step-Aware ở nhóm từ hai bước là +0.00 điểm phần trăm, khoảng tin cậy bootstrap 95% từ -2.79 đến +2.79.

Cấu hình được chọn trên validation đạt 71.46% trên test và đạt ít nhất 65%.

# LAB 21 · Nhóm

Tên nhóm: Phoenix · Lớp: L3B · Repo: K5-L3B-Track3-Day21-Phoenix-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Lê Nguyễn Anh Khôi (trưởng nhóm) | 2A202603755 | Trưởng nhóm · Phụ trách CP1, CP2, CP3 & REPORT §1–§3 | có |
| 2 | Lê Nguyễn Anh Nhân | 2A202603838 | Thành viên · Phụ trách CP4, Bonus & REPORT §4–§6 | có |

# Cá nhân

## LeNguyenAnhKhoi-2A202603755

- Checkpoint đã làm: CP1 / CP2 / CP3
- Đã làm gì: Thực hiện kiểm toán loss mask ở CP1 trên mẫu `A-0002` (`37 / 1,194` token = `3.1%` mang loss ở chế độ `decision`, loại hoàn toàn `<tool_response>` và xác nhận `prompt_alignment_ok = True`), kèm nhận xét kỹ thuật trong `submission/mask_audit.md`. Kiểm tra phễu dữ liệu LogiX ở CP2 (`1,058 → 782 PASS → 727 dedupe → 1,040` dòng SFT tách chặt theo `task_id` giữa `360` train và `60` dev không rò rỉ) và huấn luyện adapter LoRA `adapters/n21-lora` (`r=16, α=32, all-linear`, `10,092,544` tham số = `1.67%`, `lr=2e-4`, `1.0` epoch, `effective_batch=8`) trên `Kaggle GPU T4 x2` trong `6.0` phút (`360.6` giây). Thiết lập phép đo đối chứng công bằng ở CP3 trên `60` held-out dev task (`k = 3, T = 0.7`, nhãn `live`) giữa `Qwen/Qwen3-0.6B` base (`zero`, `few`, `many`) với model gắn LoRA (`pass^3` tăng từ `0.2833` lên `0.9000`, giảm `87.0%` `tokens_per_solved`), đo regression trên `60` dev task Contract B (`sql`: `0.1667 → 0.2500`, `Δ = +0.0833`) và biên soạn Header cùng các mục `§1–§3` của `submission/REPORT.md`.
- Đóng góp: 50%

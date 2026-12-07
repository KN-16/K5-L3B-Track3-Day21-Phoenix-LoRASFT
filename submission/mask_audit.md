# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

<!-- 3–5 câu: phần nào bị loại, vì sao tool result không được tính loss, điều gì xảy ra nếu dùng mode "everything". -->

Ở chế độ `decision`, chỉ đúng 37 / 1194 token (3.1%) thuộc quyết định cuối `<tool_call>…assign_vehicle…</tool_call><|im_end|>` (gồm cả token kết thúc lượt `<|im_end|>`) được đưa vào hàm loss; toàn bộ 1157 token đứng trước — bao gồm system prompt (5 quy tắc vận hành và 6 tool schema), câu yêu cầu của người dùng, hai lượt gọi tool trước đó (`get_shipment`, `find_vehicles`), các khối `<tool_response>` và khối `<think>\n\n</think>\n\n` rỗng của generation prompt — đều bị gán nhãn `-100` để chỉ đóng vai trò ngữ cảnh. Phần kết quả tool (`<tool_response>`) tuyệt đối không được tính loss vì đây là dữ liệu quan sát do môi trường cơ sở dữ liệu SQLite trả về chứ không phải quyết định của model; nếu tính loss lên phần này sẽ dạy model tự bịa đặt (hallucinate) kết quả thực thi tool ngay trong lúc suy luận. Nếu chuyển sang mode `everything` (1194 / 1194 token = 100% mang loss), gần 97% tín hiệu gradient sẽ bị lãng phí và pha loãng vào việc học thuộc lòng system prompt/schema tĩnh và câu hỏi của người dùng, đồng thời ép model học thói quen tự sinh thẻ `<tool_response>` giả. Ngoài ra, việc tách mỗi quyết định thành một dòng riêng với mask `decision` (thay vì gộp cả trajectory hoặc dùng `all-assistant` với 106 token, nơi chỉ 1/4 lượt khớp prefix) giúp đảm bảo prompt lúc inference luôn là prefix chính xác của văn bản lúc train do chat template của Qwen3 chỉ chèn khối `<think>\n\n</think>\n\n` ở lượt assistant cuối cùng.

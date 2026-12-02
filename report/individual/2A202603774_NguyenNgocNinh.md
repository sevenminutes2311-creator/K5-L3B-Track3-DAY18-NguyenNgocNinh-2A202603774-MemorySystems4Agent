# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Ngọc Ninh (`NguyenNgocNinh`)
- **MSSV:** `2A202603774`
- **Link repo:** https://github.com/sevenminutes2311-creator/K5-L3B-Track3-DAY18-NguyenNgocnNinh-2A202603774-MemorySystems4Agent
- **Commit code đã chạy và sinh log kết quả:** `6ce1d0a` (trên nhánh `main`, kế thừa từ commit đề gốc `fab9df1`)
- **Môi trường thực tế:** Python `3.12.7`, Windows 11 PowerShell, chạy hoàn toàn offline trong `.venv` với bộ thư viện cố định (`python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`).
- **Lệnh cài đặt và tái hiện đầy đủ từ thư mục gốc repo:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt

python lab/tools/check_frozen.py
python lab/tools/test_lab.py --smoke -q
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
python lab/src/benchmark.py --bonus
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp bộ nhớ và cách tách vai trò

Hệ thống được tách thành ba lớp bộ nhớ độc lập với phạm vi sống khác nhau, triển khai xuyên suốt [memory_store.py](../../lab/src/memory_store.py), [agent_baseline.py](../../lab/src/agent_baseline.py) và [agent_advanced.py](../../lab/src/agent_advanced.py):

1. **Short-term / Within-session Memory (Bộ nhớ ngắn hạn trong phiên):**
   - Ở `BaselineAgent` (`SessionState` và `_scoped_sessions`), toàn bộ lượt `user` và `assistant` chỉ lưu trên RAM theo từng cặp `(user_id, thread_id)`. Khi mở `thread_id` mới, lịch sử rỗng và agent không truy cập được thông tin cũ.
   - Ở `AdvancedAgent`, phần tin nhắn nguyên văn gần nhất (`keep_messages`) được giữ trong `CompactMemoryManager` để đảm bảo mạch hội thoại trực tiếp liền mạch.
2. **Persistent Profile Memory (`User.md` bền vững trên đĩa):**
   - Quản lý bởi `UserProfileStore` trong `memory_store.py`. Mỗi người dùng hợp lệ ánh xạ tới một tệp riêng `state/profiles/<folder>/User.md`.
   - Khi khởi tạo lại một instance `AdvancedAgent` mới (mô phỏng khởi động lại tiến trình), agent đọc trực tiếp từ `User.md` trên ổ đĩa thông qua `read_text()` và `read_facts()`, không phụ thuộc biến RAM của instance cũ.
3. **Compact Memory (Tóm tắt cuốn chiếu lịch sử dài trong thread):**
   - Quản lý bởi `CompactMemoryManager` (`append`, `context`, `compaction_count`) kết hợp hàm `summarize_messages` / `_build_compact_summary`.
   - Khi số lượng tin nhắn trong thread vượt `keep_messages` **và** tổng ước lượng token của `(summary + messages)` vượt ngưỡng kích hoạt `threshold_tokens`, phần tin nhắn cũ `messages[:-keep_messages]` được nén vào `summary`, chỉ giữ lại đúng `keep_messages` tin nhắn gần nhất nguyên văn và tăng bộ đếm `compactions` thêm `1`.
   - Điểm cốt lõi của `_build_compact_summary`: kế thừa cả **các fact ổn định đã rút trích** từ `previous_summary` (cập nhật đè khi có correction) lẫn danh sách tóm tắt lượt cũ có giới hạn độ dài (`max_items`), nhờ đó sau hàng chục lần compact liên tiếp, thông tin nền từ đầu luồng (ví dụ tên người dùng ở lượt 0) vẫn được bảo toàn mà `summary` không phình tuyến tính.

### 2. Bộ ước lượng token dùng chung (`estimate_tokens`)

Hàm `estimate_tokens(text)` trong `memory_store.py` loại bỏ khoảng trắng hai đầu (`strip()`), trả về `0` nếu chuỗi rỗng, và tính xấp xỉ ổn định theo công thức số nguyên dương:

$$\text{estimate\_tokens}(s) = \begin{cases} 0 & \text{nếu } \text{strip}(s) = \emptyset \\ \max\!\left(1,\; \left\lceil \dfrac{|\text{strip}(s)|}{4} \right\rceil\right) & \text{ngược lại} \end{cases}$$

Cùng một hàm `estimate_tokens` được dùng thống nhất ở `CompactMemoryManager`, `BaselineAgent`, `AdvancedAgent` và toàn bộ phép đo benchmark.

### 3. Định dạng hồ sơ `User.md`, CRUD và bảo vệ đường dẫn

- **Định dạng lưu trữ:** `User.md` lưu danh sách bullet có cấu trúc dễ đọc cho con người và dễ phân tích lại bằng chương trình:
  `- <Nhãn tiếng Việt> (<field_key>): <giá trị hiện hành>` (ví dụ `- Nơi ở hiện tại (location): Huế`). Đồng thời `upsert_facts()` vẫn bảo toàn các dòng ghi chú markdown tùy chỉnh nếu tệp được ghi thủ công từ trước, và `read_facts()` có cơ chế fallback trích xuất từ văn bản tự do.
- **Thao tác CRUD:**
  - `read_text(user_id)` / `write_text(user_id, content)` đọc/ghi UTF-8 chính xác từng byte (`newline=""` để tránh sai lệch CRLF trên Windows làm lệch `file_size`).
  - `edit_text(user_id, search_text, replacement)` thay thế đúng **một** lần xuất hiện đầu tiên (`str.replace(..., 1)`), trả `True` nếu có thay đổi và `False` nếu không tìm thấy chuỗi cần tìm.
- **Bảo vệ đường dẫn (`path_for`) và cô lập người dùng:**
  - Từ chối ngay bằng `ValueError` mọi `user_id` rỗng, chứa `..`, dấu phân cách `/`, `\`, ký tự null hoặc tiền tố ổ đĩa Windows (`C:...`), sau đó kiểm tra hậu nghiệm `target.resolve().is_relative_to(self.root_dir.resolve())`.
  - Với hệ thống tệp không phân biệt hoa thường trên Windows (NTFS), các ID có chữ hoa hoặc ký tự đặc biệt được gắn thêm hậu tố băm ngắn SHA-256 8 ký tự (`<slug>_<hash>/User.md`), đảm bảo hai `user_id` hợp lệ khác nhau không bao giờ dùng chung một tệp `User.md`.
  - Ở tầng hội thoại, cả `BaselineAgent` và `AdvancedAgent` đều phân tách khóa luồng theo `(user_id, thread_id)` (`_scoped_thread`), nên hai người dùng khác nhau dù truyền trùng tên `thread_id` vẫn không bao giờ lẫn ngữ cảnh.

### 4. Trích xuất fact, xử lý đính chính (correction) và lọc nhiễu

Hàm `extract_profile_updates` (cùng `extract_profile_updates_with_confidence`) xử lý văn bản tiếng Việt theo 4 bước:

1. **Chuẩn hóa và tách câu:** dùng `normalize_text` (Unicode NFC) và `split_sentences` từ `vi_text.py`.
2. **Loại bỏ câu hỏi và câu nhắc lệnh:** bỏ qua mọi câu kết thúc bằng `?` hoặc chứa cấu trúc nghi vấn/hỏi lại (`phải không`, `có ... không`, `là gì`, `ở đâu`, `nhắc lại giúp`, `sẽ hỏi lại...`) thông qua `_is_question_or_meta_prompt`, ngăn việc câu hỏi chứa địa danh cũ (như *"Mình có sống ở Đà Nẵng không?"*) ghi đè hồ sơ.
3. **Tách mệnh đề để lọc nhiễu cục bộ:**
   - Với **nơi ở (`location`)**: tách câu theo dấu phẩy và liên từ đối lập (`nhưng`, `chứ`, `còn`, `dù trước đó`). Các mệnh đề chứa dấu hiệu chuyến đi tạm thời hoặc phủ định (`nơi đi họp`, `ra họp`, `công tác`, `chỉ là nơi`, `không sống ở`, `không còn ở`, `lúc đầu mình nói`) bị loại bỏ độc lập; chỉ mệnh đề khẳng định cư trú hiện tại mới được trích xuất (kết hợp `find_known_locations` và biểu thức chính quy cho địa danh ngoài danh sách mẫu).
   - Với **nghề nghiệp (`profession`)**: loại bỏ mệnh đề chứa dấu hiệu bông đùa hoặc thông tin cũ (`chỉ là câu đùa`, `đùa với`, `hay là chuyển sang`, `không còn làm`, `đừng nói`, `thông tin cũ`), chỉ giữ mệnh đề khẳng định nghề hiện tại.
4. **Cập nhật đính chính (Correction):** các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được cập nhật ghi đè trực tiếp dòng cũ trong `User.md` bằng `edit_text`. Nhờ vậy hồ sơ không lưu song song giá trị cũ và mới, và `compose_recall_answer` chỉ phát biểu đúng thông tin đang có hiệu lực. Các trường tích lũy (`response_style`, `interests`) được gộp khử trùng lặp có giới hạn kích thước.

---

## Hai bảng benchmark CP4

Kết quả dưới đây được trích nguyên văn từ tệp log chạy thật [benchmark.txt](../../lab/results/benchmark.txt) bằng lệnh `python lab/src/benchmark.py`:

### 1. Standard Benchmark (`conversations.json` — 10 cuộc hội thoại, 101 lượt, 14 câu hỏi recall)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                3002 |                     13587 |                      0 |                1.2 |                       0 |             0 |
| Advanced |                3334 |                     27313 |                      1 |                5   |                     627 |             0 |

### 2. Long-Context Stress Benchmark (`advanced_long_context.json` — 1 cuộc hội thoại, 16 lượt dài, 3 câu hỏi recall)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2606 |                     21919 |                      0 |                1.2 |                       0 |             0 |
| Advanced |                2751 |                      9723 |                      1 |                5   |                     542 |            13 |

### 3. Định nghĩa chỉ số, công thức Quality và giao thức chạy sạch

- **Chuẩn hóa `Cross-session recall` (`recall_points`):** cả câu trả lời $a$ và từng chuỗi kỳ vọng $e \in E$ đều được chuẩn hóa `unicodedata.normalize("NFC", ...).casefold()`. Nếu $E = \emptyset$ trả `0.0`; nếu khớp toàn bộ $|E|$ chuỗi trả `1.0`; nếu khớp một phần ($0 < \text{hits} < |E|$) trả `0.5`; nếu không khớp chuỗi nào trả `0.0`.
- **Công thức `Response quality` (`heuristic_quality`, thang `0.0–5.0`):** nếu câu trả lời rỗng trả `0.0`; ngược lại tổng điểm gồm ba thành phần:

$$\text{Quality}(a, E) = \min\!\Big(5.0,\; 3.0 \cdot \text{Recall}(a, E) + S_{\text{coherence}}(a) + S_{\text{concise}}(a)\Big)$$

  Trong đó:
  - $3.0 \cdot \text{Recall}(a, E) \in \{0.0, 1.5, 3.0\}$ đo mức độ bao phủ thông tin cần truy xuất.
  - $S_{\text{coherence}}(a) \in [0.0, 1.0]$ cộng `0.5` nếu câu hoàn chỉnh ($\ge 8$ ký tự), cộng thêm `0.5` nếu phản hồi mang nội dung trả lời thực chất hoặc `+0.2` nếu từ chối trung thực khi thiếu bộ nhớ (*"chưa có thông tin"*).
  - $S_{\text{concise}}(a) \in [0.0, 1.0]$ cộng `0.5` nếu độ dài gọn gàng ($8 \le |a| \le 350$ ký tự) và cộng `0.5` nếu trình bày có cấu trúc rõ ràng (`- `, `: `, `; `).
  - *Lưu ý:* Đây là thang đo heuristic tất định cho chế độ offline, không phải đánh giá ngữ nghĩa của mô hình ngôn ngữ lớn thật.
- **Phạm vi cộng các bộ đếm:**
  - Mỗi cuộc hội thoại nạp toàn bộ `turns` vào một thread huấn luyện riêng `train-<i>-<id>`, ngay sau đó hỏi từng câu trong `recall_questions` trên **một thread hoàn toàn mới** `recall-<i>-<id>-<q>`. `expected_contains` chỉ truyền cho hàm chấm điểm, tuyệt đối không truyền vào agent.
  - `Agent tokens only`: tổng `estimate_tokens(user_msg) + estimate_tokens(assistant_msg)` trên mọi lượt huấn luyện **và** mọi lượt recall (mỗi lượt tính đúng một lần).
  - `Prompt tokens processed`: tổng ngữ cảnh đầu vào thực sự phải nạp ở từng lượt trên mọi thread huấn luyện và recall. Với `Baseline`, mỗi lượt nạp toàn bộ lịch sử của thread hiện tại; với `Advanced`, mỗi lượt nạp `estimate_tokens(User.md) + estimate_tokens(summary) + sum(estimate_tokens(recent_messages))` (trong đó tin nhắn hiện tại nằm trong `recent_messages`, chỉ tính đúng một lần).
  - `Memory growth (bytes)`: tổng kích thước tệp `User.md` của mọi user trong suite sau khi chạy trừ đi trước khi chạy (`Baseline` luôn bằng `0`).
  - `Compactions`: tổng số lần kích hoạt nén trên toàn bộ các thread của suite.
- **Khởi tạo state sạch và tính lặp lại:** hàm `run_suite` trong `benchmark.py` tạo một `tempfile.TemporaryDirectory` riêng cho từng bộ benchmark (`Standard` và `Stress`) và dùng `dataclasses.replace(base_config, state_dir=Path(tmp_dir))`. Đối chiếu hai lần chạy `python lab/src/benchmark.py` liên tiếp cho kết quả giống hệt nhau từng con số (0 sai lệch).

---

## Phân tích và test CP5

### 1. Phân tích kết quả thực nghiệm và đánh đổi thiết kế

- **Vì sao `Advanced` nhớ được qua phiên và qua instance mới còn `Baseline` bằng `0.00`?**
  Mọi câu hỏi recall đều được đặt trong một `thread_id` mới tinh. `Baseline` chỉ tra cứu lịch sử của chính `thread_id` đó nên hoàn toàn trống (`Recall = 0.00`). Ngược lại, `Advanced` đã bền vững hóa các fact ổn định vào `User.md` trên đĩa ở các lượt hội thoại trước và nạp lại hồ sơ này khi sang thread mới hoặc khởi tạo lại đối tượng `AdvancedAgent`, đạt `Recall = 1.00` trên cả 14/14 câu Standard (kể cả hai lần đính chính `Đà Nẵng → Huế` và `backend engineer → MLOps engineer`) lẫn 3/3 câu Stress (`Huế → Đà Nẵng`, bỏ qua nhiễu `Hà Nội` và câu đùa `product manager`).
- **Vì sao `Advanced` tốn nhiều `Prompt tokens processed` hơn ở hội thoại ngắn (`Standard`: `27,313` so với `13,587`)?**
  Ở bộ `Standard`, mỗi cuộc hội thoại chỉ dài 10 lượt câu ngắn (~250–300 token mỗi thread), thấp hơn ngưỡng mặc định `compact_threshold_tokens = 600` nên compact không kích hoạt (`Compactions = 0`). Trong khi đó, ở tất cả `101 + 14 = 115` lượt gọi, `Advanced` luôn phải đính kèm thêm nội dung `User.md` (~120–155 token/lượt) vào ngữ cảnh đầu vào. Khoản chi phí cố định (profile overhead) lặp lại 115 lần giải thích mức chênh lệch `~13,726` prompt token — đây là cái giá tất yếu để đổi lấy khả năng nhớ xuyên phiên.
- **Compact thay đổi tải ngữ cảnh thế nào ở hội thoại dài (`Stress`: giảm `55.6%` từ `21,919` xuống `9,723`)?**
  Khi hội thoại kéo dài với các lượt văn bản dày đặc, `Agent tokens only` chỉ tăng tuyến tính $\mathcal{O}(N)$ theo lượng chữ mới (`2,606` ở Baseline và `2,751` ở Advanced), nhưng `Prompt tokens processed` của `Baseline` tăng bậc hai $\mathcal{O}(N^2)$ vì mọi đoạn văn dài từ lượt 1 đều bị nạp lặp lại ở lượt 2, 3, ..., 16 (`21,919` token). Ngược lại, `Advanced` kích hoạt **13 lần compact**, giữ nguyên văn đúng `keep_messages = 4` tin nhắn gần nhất và cô đọng lịch sử cũ vào `summary` kích thước chặn trên ổn định. Nhờ chuyển chi phí mỗi lượt về xấp xỉ hằng số $\mathcal{O}(1)$ (tổng tích lũy $\mathcal{O}(N)$), `Advanced` cắt giảm hơn một nửa tổng prompt token mà vẫn giữ trọn `Recall = 1.00`.
- **Chi phí tăng trưởng bộ nhớ, rủi ro sai lệch và giới hạn của mô phỏng offline:**
  - *Memory growth:* `User.md` tăng lên `627 bytes` (Standard) và `542 bytes` (Stress). Nhờ lưu theo khóa có cấu trúc và gộp khử trùng lặp thay vì nối đuôi vô hạn mọi câu nói, dung lượng hồ sơ hội tụ ổn định. Tuy nhiên nếu người dùng liên tục thêm hàng trăm sở thích nhỏ lẻ không có cơ chế chọn lọc/decay, `User.md` sẽ làm đội chi phí prompt ở mọi lượt về sau.
  - *Rủi ro lưu nhầm fact sai và mất chi tiết khi nén:* nếu biểu thức trích xuất hiểu nhầm câu phủ định hoặc câu nói về người thứ ba thành thông tin của chính user, lỗi đó sẽ bị "đóng băng" lâu dài trong `User.md` (memory poisoning). Tương tự, việc nén `summary` theo cửa sổ lược giản tuy giữ được các fact chính và mốc neo nhưng sẽ làm mất các con số phụ (như độ cao bay chính xác của X-59 hay con số phần trăm riêng lẻ của WMO trong bài Stress) nếu người dùng hỏi lại chi tiết bề mặt.
  - *Giới hạn phép đo offline:* `recall_points` dựa trên so khớp chuỗi con nên một câu trả lời liệt kê cả thông tin cũ lẫn mới (*"Bạn ở Đà Nẵng hoặc Huế"*) vẫn có thể đạt điểm `1.0` nếu không có bài test kiểm tra phủ định (`not in`). Ngoài ra `estimate_tokens` theo độ dài ký tự chỉ là xấp xỉ tương đối so với BPE tokenizer thực tế của từng nhà cung cấp LLM.

### 2. Bộ test cá nhân, ca kiểm thử ngoài dataset và lỗi thực tế đã phát hiện

Tệp [test_agents.py](../../lab/tests/student/test_agents.py) triển khai đầy đủ 4 bài kiểm thử cốt lõi cùng 3 bài kiểm thử mở rộng ngoài dataset (kết quả chạy thật lưu tại [pytest-core.txt](../../lab/results/pytest-core.txt) với `27 passed` và [pytest-student.txt](../../lab/results/pytest-student.txt) với `7 passed`, tổng toàn repo `54 passed`):

1. `test_user_markdown_read_write_edit`: kiểm tra tạo mới, đọc lại, thay thế đúng một lần xuất hiện bằng `edit_text`, trả `False` khi chuỗi không tồn tại, cô lập hai user (`ninh_01`, `khanh_02`) và chặn `../../outside_escape` bằng `ValueError`.
2. `test_compact_trigger`: dùng ngưỡng nhỏ (`threshold_tokens=75`, `keep_messages=2`) để ép compact nhiều lần, kiểm tra giữ nguyên vẹn 2 message cuối, bảo toàn fact ở lượt đầu tiên (*"Bảo Trâm"*, *"data scientist"*) trong `summary`, và cô lập với `thread_beta`.
3. `test_cross_session_recall`: đối chứng trực tiếp `BaselineAgent` (nhớ trong `session_1`, quên ở `session_2`, không sinh tệp `User.md`) với `AdvancedAgent` khởi tạo lại instance mới trên cùng `state_dir` (nhớ đầy đủ tên, nơi ở Cần Thơ, nghề data engineer ở `session_2`).
4. `test_compact_reduces_prompt_load_on_long_thread`: chạy 28 lượt văn bản dài song song trên hai agent, kiểm chứng `compaction_count >= 5` và `0 < adv_prompt < base_prompt`.
5. *Ba test ngoài dataset & bonus:* `test_out_of_dataset_correction_and_noise_filtering` (kiểm tra đính chính `Quy Nhơn → Đà Lạt`, `QA engineer → security engineer`, lọc nơi đi họp `Sài Gòn` và câu đùa `Designer` kèm assertion `not in`), `test_bonus_b1_confidence_threshold_filters_hedged_statements` và `test_bonus_b2_controlled_memory_decay_by_turn_and_frequency`.

**Lỗi thực tế đã phát hiện, cách sửa và bằng chứng kiểm tra lại:**
- **Lỗi 1 (Bắt nhầm danh từ chung `"nghề nghiệp mới"` thành nghề nghiệp ở `conv-10`):** Trong phiên bản đầu của `_extract_profession_from_sentence`, mẫu `\bnghề\s+([A-Za-zÀ-ỹ...]+)$` nhằm bắt cụm liệt kê *"nghề MLOps engineer"* đã khớp nhầm mệnh đề khái quát *"Thông tin ổn định gồm tên, nghề nghiệp mới..."* ở `conv-10`, ghi đè nghề thành `"nghiệp mới"`. Mình phát hiện lỗi này khi kiểm tra nội dung `User.md` sau từng hội thoại, và sửa bằng negative lookahead `\bnghề\s+(?!nghiệp\b|của\b|hiện\b|mới\b|cũ\b|gì\b)`.
- **Lỗi 2 (Câu ghép đồng chủ ngữ kết thúc bằng dấu chấm ở test cá nhân ngoài dataset):** Khi chạy `test_cross_session_recall` với câu ngoài dataset *"Mình đang sống ở Cần Thơ và làm data engineer."*, test báo fail vì biểu thức `([A-Za-z...]+?)(?:\s+cho\s+|...|$)` không cho phép dấu chấm `.` đứng ngay trước cuối chuỗi `$` (trong dataset mẫu câu tương tự có cụm *"cho startup AI."* đứng trước dấu chấm nên không lộ lỗi). Mình bổ sung nhánh `[.!?]+$` vào điểm dừng của biểu thức nghề nghiệp và đồ uống, chạy lại toàn bộ suite đạt `54 passed`.

---

## Bonus và tự đánh giá

### 1. Phần mở rộng đã thực hiện (`B1` và `B2`)

Log chạy đối chứng thực tế được xuất tự động tại [bonus-verification.txt](../../lab/results/bonus-verification.txt) bằng lệnh `python lab/src/benchmark.py --bonus`:

- **Bonus B1 — Confidence threshold có tác dụng thực tế:**
  - `extract_profile_updates_with_confidence` gán độ tin cậy `0.92` cho câu khẳng định trực tiếp và hạ xuống `0.45` cho các câu rào đón/chưa chắc chắn chứa dấu hiệu `có lẽ`, `hình như`, `chưa chắc`, `đang phân vân`. `AdvancedAgent` truyền `min_confidence=self.config.confidence_threshold` khi trích xuất.
  - *Đối chứng trước/sau:* Với đầu vào gồm câu chắc chắn (*"Mình tên là Quốc Bảo. Nghề của mình là data analyst."*) và hai câu phỏng đoán (*"Có lẽ sang năm mình ở Vũng Tàu."*, *"Hình như mình thích uống matcha latte."*): khi `confidence_threshold = 0.30`, cả 4 trường đều bị ghi vào `User.md` (`218 bytes`); khi nâng lên ngưỡng mặc định `0.70`, chỉ `name` và `profession` được lưu (`113 bytes`), ngăn nhiễu suy đoán làm bẩn hồ sơ dài hạn.
- **Bonus B2 — Memory decay có kiểm soát theo lượt và tần suất nhắc:**
  - Phương thức `AdvancedAgent.enable_memory_decay(ttl_turns)` theo dõi bộ đôi `(last_seen_turn, mention_count)` cho từng trường của từng người dùng. Thời gian sống hiệu dụng của mỗi fact tỷ lệ thuận với số lần được củng cố: $\text{TTL}_{\text{eff}} = \text{ttl\_turns} \times \max(1, \text{mention\_count})$. Mặc định tắt (`None`) trong benchmark chuẩn để bảo toàn tính tương thích hợp đồng.
  - *Đối chứng & phân tích rủi ro:* Trong kịch bản kiểm chứng (`ttl_turns = 2`), `name=Tuấn Minh` được nhắc 2 lần ($\text{TTL}_{\text{eff}} = 4$) còn `favorite_drink=trà đào` chỉ nhắc 1 lần ($\text{TTL}_{\text{eff}} = 2$). Sau 2 lượt hội thoại trung tính tiếp theo, `favorite_drink` tự động được dọn khỏi `User.md` (giảm từ `110 bytes` xuống `54 bytes`) trong khi `name` vẫn được giữ lại. *Tác động và nguy cơ:* Cơ chế này giúp kiểm soát kích thước `User.md` trước các sở thích thoáng qua, nhưng mang rủi ro quên mất các fact nền tảng ít được nhắc lại (như quê quán, dị ứng hoặc tên thú cưng) nếu đặt `ttl_turns` quá ngắn mà không phân tầng độ ưu tiên trường bất biến.
- **Bonus B3 — Live mode:** Đã nối sẵn hàm khởi tạo lazy `build_chat_model` và luồng `_reply_live` trong hai agent mà không làm ảnh hưởng chế độ offline; tuy nhiên mình **không chạy thử nghiệm với API key thật** nên không tính điểm thực nghiệm ở mục B3.

### 2. Bảng tự đánh giá điểm

- **Điểm bắt buộc tự đánh giá:** `100 / 100`
  - `C1` (5/5): `estimate_tokens` dùng chung, trả `0` cho chuỗi rỗng, nguyên dương ổn định cho chuỗi khác rỗng.
  - `C2` (10/10): `UserProfileStore` đủ CRUD, `edit_text` thay một lần, cô lập user trên cả NTFS, chặn path traversal.
  - `C3` (15/15): `CompactMemoryManager` nén khi vượt ngưỡng, giữ đúng `keep_messages` gần nhất, kế thừa fact cũ qua nhiều lần compact, giảm mạnh prompt load ở luồng dài.
  - `C4` (10/10): `BaselineAgent` nhớ trong cùng thread, quên ở thread mới, không tạo `User.md`, đếm đủ hai loại token.
  - `C5` (15/15): `AdvancedAgent` đọc lại `User.md` sau khi tạo instance mới, kết hợp cả 3 lớp nhớ vào prompt và câu trả lời.
  - `C6` (10/10): Xử lý chính xác đính chính nơi ở/nghề nghiệp, lọc câu hỏi, nơi đi họp và câu đùa, tách biệt hoàn toàn giữa các user.
  - `C7` (10/10): Định nghĩa đúng `recall_points` (0/0.5/1 sau NFC + casefold) và công thức `heuristic_quality` trong `[0, 5]`, đủ 6 cột.
  - `C8` (10/10): Đúng giao thức benchmark (recall ngay sau từng conversation trên thread mới, tính token cả recall, `TemporaryDirectory` sạch cho từng suite, lặp lại 100%).
  - `C9` (5/5): Hoàn thiện đầy đủ 4 test cá nhân bắt buộc và thêm 3 test ngoài dataset có assertion chặt chẽ.
  - `C10` (10/10): Báo cáo đổi tên đúng quy ước `2A202603774_NguyenNgocNinh.md`, đủ hai bảng, công thức, phân tích trade-off và log thực thi thật trong `lab/results/`.
- **Điểm bonus tự đánh giá:** `+6 / 10` (`B1`: +3/3, `B2`: +3/3, `B3`: 0/4 do không chạy live API key thật).

---

## AI, tài liệu tham khảo và khó khăn

- **Khai báo sử dụng công cụ AI:** Sử dụng trợ lý **Google Antigravity** để hỗ trợ rà soát yêu cầu hợp đồng (`docs/contracts.md`), gợi ý biểu thức chính quy tách mệnh đề tiếng Việt, cấu trúc hóa bộ test cá nhân và rà soát trình bày báo cáo. Toàn bộ mã nguồn, kết quả test và bảng số liệu trong `lab/results/` đều được chạy thực tế bằng trình thông dịch Python local và đối chiếu trực tiếp với từng ca kiểm thử.
- **Tài liệu tham khảo:**
  1. Tài liệu nội bộ của bài lab: `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/student_guide.md`, và các ví dụ kiến trúc tham khảo trong `docs/references/examples/` (`langgraph_memory_demo.py`, `mem0_demo.py`).
  2. Tài liệu chuẩn Python `unicodedata` (chuẩn hóa NFC/NFD tiếng Việt), `pathlib.Path.is_relative_to` và `pytest`.
- **Khó khăn gặp phải và quyết định thiết kế tự giải thích được:**
  - *Khó khăn 1:* Câu tiếng Việt thường ghép mệnh đề phủ định/nhiễu và mệnh đề khẳng định trong cùng một câu (ví dụ *"Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer"* hoặc *"Lúc đầu mình nói hiện ở Huế, nhưng thực ra... ở Đà Nẵng"*). Nếu lọc nhiễu ở mức toàn câu thì sẽ bỏ sót luôn fact đúng ở vế sau; nếu không lọc thì sẽ bắt nhầm vế đùa ở đầu câu. *Quyết định giải quyết:* Tách câu thành các mệnh đề con theo dấu phẩy và liên từ đối lập (`nhưng`, `chứ`, `còn`), xét dấu hiệu nhiễu/phủ định độc lập trên từng mệnh đề trước khi rút trích.
  - *Khó khăn 2:* Bảo toàn thông tin đầu luồng khi `CompactMemoryManager` nén lặp lại hơn 20 lần mà không để `summary` phình to vô hạn. *Quyết định giải quyết:* Tách `summary` thành hai phần có kích thước chặn trên — phần danh mục fact ổn định của phiên (luôn được kế thừa và cập nhật đè) và phần cửa sổ 6 lượt tóm tắt tiêu biểu gần nhất kèm mốc neo đầu tiên.

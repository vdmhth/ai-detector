# Hình EDA dùng cho report

Ngày xuất: 07/11/2026. Mỗi hình có PNG 300 dpi. Các liên kết CSV trỏ tới bảng nguồn đầy đủ trong data/eda; riêng hình 08 có bảng tổng hợp thành phần split.

Chọn nhanh: hình 02 (tín hiệu đặc trưng), 04 (mất cân bằng đề bài), 05 (chỉ báo lệch đề) cho phần EDA chính; hình 08 cho phần thiết kế thí nghiệm. Các hình còn lại có thể dùng trong phần dữ liệu hoặc phụ lục.

Phạm vi: các CSV EDA s1_* chứa năm generator chính, chưa có DeepSeek; hình 08 đọc các split hiện tại và có DeepSeek. Không dùng old_vs_new.csv vì bảng đó là snapshot cũ chỉ có hai generator mới. AUROC trong hình 02–03 là mô tả trên quần thể EDA đầy đủ, không phải kết quả Test A/B đã chia hoặc chứng cứ để điều chỉnh model/ngưỡng.

Dịch chuyển DAIGT → AI mới còn bao gồm khác biệt quy trình sinh dữ liệu; các hình không tách riêng tác động của thế hệ model. Chưa có kiểm định ý nghĩa thống kê hay CI trên các hình mô tả này.

## Hình 01. Median writing characteristics

![Median writing characteristics](../data/eda/report_figures/s1_features_by_group__style_medians.png)

**Caption tiếng Việt:** Trung vị bảy đặc trưng văn phong trên các nhóm EDA sau làm sạch. Số trong ô là giá trị gốc; màu biểu thị tỷ số so với trung vị PERSUADE human. Các generator mới có TTR cao hơn human, trong khi mức độ chênh lệch về độ dài từ và mật độ dấu phẩy khác nhau theo generator. Đây là mô tả phân phối, không phải kết quả phát hiện AI.

**English caption:** Median writing characteristics in the cleaned EDA populations. Cell annotations are raw medians; colors encode ratios to the PERSUADE human median. Higher lexical diversity is common among the new generators, while word-length and comma differences vary by generator. These are descriptive statistics, not detector performance.

**Nguồn:** `data/eda/s1_features_by_group.csv`.

[PNG](../data/eda/report_figures/s1_features_by_group__style_medians.png) · [CSV: s1_features_by_group.csv](../data/eda/s1_features_by_group.csv)

## Hình 02. Single-feature signal shift

![Single-feature signal shift](../data/eda/report_figures/s1_shortcut_auroc__signal_shift.png)

**Caption tiếng Việt:** AUROC của từng đặc trưng khi phân biệt DAIGT AI hoặc AI mới với cùng nhóm PERSUADE human trong EDA. Điểm được giữ theo chiều gốc, nên AUROC dưới 0,5 vẫn có thể mang tín hiệu theo chiều ngược. Prompt prior giảm từ 0,712 xuống 0,490; TTR tăng từ 0,591 lên 0,896. Các tập này là quần thể EDA đầy đủ, không phải Test A/B đã chia; không dùng để chọn model hay ngưỡng.

**English caption:** Single-feature AUROC for DAIGT AI or new AI against the same PERSUADE human population. Raw feature direction is retained; AUROC below 0.5 indicates inverse ranking. Prompt-prior AUROC falls from 0.712 to 0.490, while TTR rises from 0.591 to 0.896. These full EDA populations are not the held-out S1 Test A/B sets and are not used for model or threshold selection.

**Nguồn:** `data/eda/s1_shortcut_auroc.csv`.

[PNG](../data/eda/report_figures/s1_shortcut_auroc__signal_shift.png) · [CSV: s1_shortcut_auroc.csv](../data/eda/s1_shortcut_auroc.csv)

## Hình 03. Feature AUROC by generator

![Feature AUROC by generator](../data/eda/report_figures/s1_shortcut_auroc__by_generator.png)

**Caption tiếng Việt:** AUROC từng đặc trưng theo generator, luôn đối chiếu với PERSUADE human. TTR đạt 0,976 với Qwen nhưng chỉ 0,682 với Llama; vì vậy giá trị gộp có thể che khuất khác biệt giữa các generator. Màu trung tâm tương ứng AUROC 0,5; giá trị thấp hơn 0,5 biểu thị xếp hạng ngược, không phải không có tín hiệu. Không có khoảng tin cậy và không kiểm định ý nghĩa thống kê trong hình này.

**English caption:** Single-feature AUROC by generator, each against PERSUADE human. TTR reaches 0.976 for Qwen but 0.682 for Llama, showing that pooled summaries can hide generator differences. The color midpoint is 0.5; lower values indicate inverse ranking. No confidence intervals or significance tests are shown.

**Nguồn:** `data/eda/s1_shortcut_auroc.csv`.

[PNG](../data/eda/report_figures/s1_shortcut_auroc__by_generator.png) · [CSV: s1_shortcut_auroc.csv](../data/eda/s1_shortcut_auroc.csv)

## Hình 04. Prompt composition

![Prompt composition](../data/eda/report_figures/s1_composition_by_prompt__imbalance.png)

**Caption tiếng Việt:** Tỷ lệ AI theo đề trong DAIGT sau làm sạch dao động từ 14,4% đến 69,4%; tập AI mới có 196–200 bài mỗi đề trên năm generator chính sau làm sạch. Hai panel dùng đơn vị khác nhau: tỷ lệ nhãn của DAIGT và số bài AI mới. Sự mất cân bằng cho thấy prompt có thể là một tín hiệu gây nhiễu, nhưng hình không chứng minh detector cụ thể đã học tín hiệu này.

**English caption:** DAIGT's AI share varies from 14.4% to 69.4% across prompts; the five main new generators contribute 196–200 cleaned essays per prompt. The panels use different units: DAIGT label share and new-AI counts. This imbalance identifies a possible confound, not proof that a particular detector uses it.

**Nguồn:** `data/eda/s1_composition_by_prompt.csv`.

[PNG](../data/eda/report_figures/s1_composition_by_prompt__imbalance.png) · [CSV: s1_composition_by_prompt.csv](../data/eda/s1_composition_by_prompt.csv)

## Hình 05. Nearest-prompt mismatch by source

![Nearest-prompt mismatch by source](../data/eda/report_figures/s1_off_topic_by_daigt_source__prompt_mismatch.png)

**Caption tiếng Việt:** Tỷ lệ đề gần nhất theo centroid TF-IDF khác nhãn đề đã cho, phân theo nguồn DAIGT AI. Trung bình có trọng số theo số bài là 28.1%; PERSUADE human trong DAIGT có tỷ lệ 0.26%. Đây là chỉ báo heuristic về lệch đề, không phải nhãn được con người xác nhận; không diễn giải tỷ lệ này như sai số chính xác của dataset.

**English caption:** Share of essays whose nearest TF-IDF prompt centroid differs from the provided prompt, by DAIGT AI source. The essay-weighted AI mean is 28.1%; the PERSUADE human reference rate is 0.26%. This is a mismatch heuristic, not human-validated off-topic annotation or an exact dataset error rate.

**Nguồn:** `data/eda/s1_off_topic_by_daigt_source.csv`.

[PNG](../data/eda/report_figures/s1_off_topic_by_daigt_source__prompt_mismatch.png) · [CSV: s1_off_topic_by_daigt_source.csv](../data/eda/s1_off_topic_by_daigt_source.csv)

## Hình 06. Preprocessing intervention rates

![Preprocessing intervention rates](../data/eda/report_figures/s1_features_by_group__preprocessing_rates.png)

**Caption tiếng Việt:** Tỷ lệ bài được giữ lại có từng cờ tiền xử lý, theo nhóm EDA. Cùng một quy tắc được áp dụng cho mọi lớp, nhưng tần suất greeting, sign-off, markdown và placeholder khác nhau giữa human và các generator. Một bài có thể có nhiều cờ nên các tỷ lệ không cộng thành 100%; đây không phải tỷ lệ bài bị loại hoặc mức độ lỗi còn sót sau làm sạch.

**English caption:** Percentage of retained essays carrying each preprocessing flag. The same rules apply to all classes, but intervention frequencies vary across human and generated text. Flags can co-occur, so percentages do not sum to 100%; they are neither drop rates nor rates of residual errors after cleaning.

**Nguồn:** `data/eda/s1_features_by_group.csv`.

[PNG](../data/eda/report_figures/s1_features_by_group__preprocessing_rates.png) · [CSV: s1_features_by_group.csv](../data/eda/s1_features_by_group.csv)

## Hình 07. Exact human overlap

![Exact human overlap](../data/eda/report_figures/s1_daigt_persuade_overlap__exact_human_overlap.png)

**Caption tiếng Việt:** Cả 25.996 bài thuộc nguồn persuade_corpus trong DAIGT đều là bản sao PERSUADE theo chuỗi từ đã chuẩn hóa. Nguồn train_essays có 13/1.375 bản sao chính xác; phần không khớp chính xác vẫn có thể chứa near-copy. Hình minh họa nhu cầu kiểm tra overlap trước khi dùng PERSUADE làm tập validation/test; không phải số bài thực tế đã loại khi tạo split.

**English caption:** All 25,996 DAIGT persuade_corpus rows exactly match PERSUADE under normalized word sequences. The train_essays source has 13/1,375 exact matches; non-exact rows may still contain near-copies. This motivates overlap checks before using PERSUADE for validation/test. Counts are not the number removed when constructing the final splits.

**Nguồn:** `data/eda/s1_daigt_persuade_overlap.csv`.

[PNG](../data/eda/report_figures/s1_daigt_persuade_overlap__exact_human_overlap.png) · [CSV: s1_daigt_persuade_overlap.csv](../data/eda/s1_daigt_persuade_overlap.csv)

## Hình 08. Actual S1 split composition

![Actual S1 split composition](../data/eda/report_figures/s1_splits__composition.png)

**Caption tiếng Việt:** Thành phần các split S1 thực tế: train 36.801 bài, validation 3.226, Test A 3.226 và Test B 4.636. Test A dùng DAIGT AI, Test B dùng 3.136 bài AI mới, gồm 2.987 bài từ năm generator chính và 149 bài DeepSeek. Hai tập test dùng chung 1.500 bài human; validation dùng 1.500 bài human khác. Chiều dài thanh biểu thị tỷ lệ trong mỗi split, không biểu thị số lượng tuyệt đối.

**English caption:** Actual S1 split composition: 36,801 training, 3,226 validation, 3,226 Test A and 4,636 Test B essays. Test A contains DAIGT AI; Test B contains 2,987 essays from five main generators plus 149 DeepSeek essays. Both tests share the same 1,500 humans; validation uses a disjoint set of 1,500 humans. Bar lengths encode within-split proportions, not absolute sizes.

**Nguồn:** `data/processed/s1/train.parquet`, `data/processed/s1/val.parquet`, `data/processed/s1/test_A.parquet`, `data/processed/s1/test_B.parquet`.

[PNG](../data/eda/report_figures/s1_splits__composition.png) · [CSV: s1_split_composition.csv](../data/eda/s1_split_composition.csv)

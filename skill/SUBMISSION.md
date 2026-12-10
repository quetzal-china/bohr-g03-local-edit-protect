# G03｜局部修改与连续版本保护 — 提交说明

## 好任务

本 Skill 面向科研插图迭代过程中的**局部精准修改与连续多轮版本保护**任务（G03）：
- **适用对象与场景**：科研示意图、机理图、实验装置图与组合图中的单轮局部修改（替换目标对象的颜色、材质、形状或局部图例/参考素材）以及跨多轮连续迭代修改（每轮须锁定指定历史版本底图，并完整继承前几轮已确认的修改结果）。
- **典型输入与期望产出**：
  - 输入：`/input/case.json`、`/input/task.md`、`/input/versions.json`（历史版本清单与指定底图）、`/input/capability_scope.json`、底图与历史版本图像（如 `current.png`、`v1.png`/`v2.png`）、可选替换素材（如 `reference.png`）及 `environment/resources.yaml`。
  - 产出：`/app/output/figure.png`（修改后成图）、`/app/output/before_after.png`（修改前后与差异高亮三联对照图）、`/app/output/changes.md`（含底图版本/SHA-256/继承修改/保护区定量指标的修改记录）及严格满足 `output_contract` 的 `/app/output/result.json`。
- **能力边界（明确不处理）**：不处理成组文字排版或中英双语标注切换（归属 G04）；不凭空捏造或恢复原图与参考素材中不存在的实验数据或细节。
- **任务价值**：直接使用生图模型修改科研插图时，极易出现全局色调漂移、非目标对象被连带改写，或在多轮迭代中误选旧底图导致已确认修改丢失。通过显式版本锁定、继承约束和确定性像素级保护回贴，可显著提升科研插图迭代的可控性与可复现性。

## 好作品

Skill 包采用精炼入口 + 5 个零 `cv2` 确定性 Python 脚本 + 规则参考文档的分层架构（全部纯 `stdlib + PIL + numpy + scipy`，无二进制、无硬编码凭证）：
- `SKILL.md`：总控入口（121 行），强制第 0 步读取全部输入清单与 `environment/resources.yaml`，串联 5 步闭环流程，并规定只要非目标保护区出现 `protected_drift_ratio > 0.005` 或 `protected_mae > 1.5`，立即触发羽化回贴修复与复检。
- `scripts/inspect_g03.py`：兼容多种 `versions.json` schema（`versions`/`history`/`rounds`/`chain` 列表、版本链 `parent`/`parent_version`、显式 `selected_version`/`base_version`/`target_base`/`active_version`/`base_image` 指针、平铺映射等）并与 `task.md` 中显式点名的版本号/文件名交叉校验（同时避免误将 `reference.png` 等替换素材当作底图），锁定唯一底图路径与 `sha256`、汇总前轮已确认的 `inherited_edits` 并解析运行环境生图/VLM 工具。
- `scripts/build_edit_plan.py`：输出 `edit_plan.json` 与高精度 `local_edit_prompt.txt`，自动识别场景（`color_material_edit` / `shape_structure_edit` / `asset_legend_replace` / `multi_round_continuation`），在提示词中显式锁定底图、列出必须保留的前轮修改清单与保护区不变量。
- `scripts/compose_masked_edit.py`：提供双模式——`feather_composite`（支持 `--edit-plan` 自动读取锁定底图与目标框、使用 `scipy.ndimage.gaussian_filter` 羽化遮罩与 `--protect-bbox` 排除框，将仅目标区域无缝合成回锁定底图，确保保护区像素 100% 比特一致）；以及 `pil_local_edit`（无生图工具时的局部重着色/参考图例精准替换兜底）。
- `scripts/verify_and_compare.py`：零 `cv2` 定量审计（底图 `SHA-256` 强一致性校验、多目标框逐一独立改动确认、保护区全局 `MAE <= 1.5` / `drift_ratio <= 0.005` / `16×16` 局部峰值 `MAE <= 12.0` / `SSIM-like` 结构相似度、无 `--target-bbox` 时拦截 >35% 全局改写或过度离散改动、纵横比与 2px 边缘裁切检查），并自动渲染高分辨率（单面板最高 1200px 不压缩模糊）三联对照图 `/app/output/before_after.png`（`Before (<base_version>)` / `After (Modified)` / `Diff Highlight`，红色虚线框标注修改区、绿色框标注保护区）。
- `scripts/write_g03_outputs.py`：生成结构化 `/app/output/changes.md`（必含底图版本与 `sha256`、继承修改逐条清单、本轮修改、保护区定量指标与 VLM 复核记录），并按 `/input/case.json` 的 `output_contract` 严格校验所有必需文件存在且非空，写入 `allow_nan=False` 的 `/app/output/result.json`。
- `references/VERSION_AND_MASK_RULES.md`：沉淀版本选择决策树、四类场景提示词模板与羽化遮罩参数规范。

## 好效果

我们在本地基于公开 `G03-R02/case.json` 契约与合成科研示意图样例执行了完整自动化验证（`pytest -v` 与 `pack_check.py`，运行前设置 `PYTHONDONTWRITEBYTECODE=1`）：
- **测试覆盖与实测结果**：11 项自动化测试全部通过（`11 passed`）：
  1. 单轮局部改色全链路：正确锁定 `v1` 底图与 `sha256`，目标区改动率 >20%，保护区 `MAE = 0.0`、漂移率 `0.0`，生成合规 `figure.png`、`before_after.png`、`changes.md`、`result.json`。
  2. 指定历史版本局部图例替换（对齐公开 `G03-R02` schema）：准确锁定 `v2_confirmed`（`current.png`）并识别 `reference.png`，继承前轮修改说明，完成右下角图例替换且保护区 `MAE = 0.0`。
  3. 多轮连续修改继承（`v1 -> v2 -> v3` 且含 `rejected` 分支 `v2_bad`）：正确跳过 `v1` 与 `v2_bad`，锁定 `v2` 并完整继承第 1 轮已确认修改。
  4. 保护区漂移拦截与羽化回贴修复：模拟生图模型产生全局底色偏移与保护对象漂移，`verify_and_compare.py` 准确拦截并返回 `FAIL`（`protected_region_drift_detected`）；经 `compose_masked_edit.py` 羽化合成修复后复检 `PASS`，保护区 `MAE` 降至 `0.0`、`SSIM-like = 1.0`。
  5. 缺失交付物拦截：`figure.png` / `before_after.png` 缺失时 `write_g03_outputs.py` 抛出 `FileNotFoundError` 并拒绝生成伪造的 `result.json`。
  6. 零 `cv2` 回归测试：在 `sys.modules["cv2"] = None` 环境下 5 个脚本全部无错误导入。
  7. `versions.json` 多变体与 `task.md` 显式点名测试：验证 `rounds` + `active_version`、`history` + `task.md` 反引号版本点名，准确区分底图与 `reference.png` 替换素材并完整继承前轮修改。
  8. 自动保护区零漂移闭环测试（800×500 高分辨率）：模拟轻微全局漂移（`MAE > 1.5`）触发 `FAIL`，经 `compose_masked_edit.py` 羽化回贴与 `--protect-bbox` 锁死后复检 `PASS`（`MAE = 0.0`、`drift_ratio = 0.0`、`SSIM-like = 1.0`），输出高分辨率三联 `before_after.png`（宽 ≥ 2400px，含红虚线目标框与绿保护框）及含 `sha256`/继承清单/VLM 复核记录的 `changes.md`。
  9. 底图 `SHA-256` 错配拦截：传入与 `edit_plan.locked_base.sha256` 不一致的底图时，`verify_and_compare.py` 直接 `FAIL`（`base_sha256_mismatch`）。
  10. 双目标框漏改、局部峰值漂移与无框全图重绘拦截：准确拦截第 2 个目标框未改动（`target_bbox_missed`）、全局 `MAE < 1.5` 但 `16×16` 局部窗口被篡改（`protected_local_peak_drift_detected`）以及无 `--target-bbox` 时 >35% 全图改动（`excessive_global_change_without_target_bbox`）。
  11. Harbor 打包合规检查：`pack_check.py` 校验通过（9 个纯 UTF-8 文本文件，无 `__pycache__`/`.pyc`/二进制/符号链接/凭证泄露）。
- **已知限制**：当目标对象存在大范围几何重塑（如跨越原边界的新增投影或与保护对象强遮挡重叠）时，矩形/多边形羽化遮罩需要结合模型直接输出与 VLM 人工复核；在无外部生图模型时，`pil_local_edit` 兜底仅适用于局部重着色与参考素材贴图替换，不支持复杂 3D 材质或自由形变重绘。

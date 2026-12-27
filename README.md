# GeoEqui-LD

产时超声三关键点（PSR、PSL、FH）定位与产程进展角（AoP）研究。

## 当前研究

### 12 月 7 日至 27 日的三点定位与进展角研究

固定 55 张开发图上，Geo 两次训练的三点均距从 13.176、13.652 降至 **12.281、12.432 像素**，均低于 Noisy Student 的 12.543 像素。左耻骨误差仍高 1.17 和 1.33 像素。全部 100 张上，Geo 的右耻骨和进展角误差最低，校正 UCD_Med 的左耻骨、胎头和三点均距误差最低。

按领先至少 0.10 像素或度计算，20 项中领先 Noisy Student 的从 10 项增至 15 项，领先所有同图对照的从 4 项增至 10 项。指定 14 项中有 7 项经逐组删除仍达标，主实验尚未完成。

12 月 27 日新增的是训练集五折留组验证。多视野融合与二维校正在三种内部参照下有 18/20 项领先，指定 14 项有 12 项达标。重抽时，胎头定位和进展角难以同时保持优势。该方案尚未在开发集验证。

[四页报告 PDF](reports/progress_20261227/REPORT.pdf) · [在线正文](reports/progress_20261227/REPORT.md) · [同图核算与资料出处](reports/progress_20261227/COMPARISONS.md) · [12 月 26 日版本](reports/progress_20261226/REPORT.md)

### 11 月 23 日至 12 月 6 日研究进展

原生 Geo 每幅图独立预测三个点。在预定的 55 张医生标注原图上，两次独立训练的 Geo 的五项平均误差均低于两次 STLD 和两次 PIPNet-GSSL。Noisy Student 官方双学生在左耻骨、胎头、三点平均和进展角四项上均低于两个 Geo，Geo 的右耻骨误差较低。100 图和 55 图的[同图方法对照](reports/progress_20261206/COMPARISONS.md)列齐项目已完成的 11 种方法、15 个模型配置，包括 TinyUSFM、TransUNet + USFM、MoCo、热图 U-Net、Mean Teacher 和 FixMatch。

在同一批 100 张医生图上，单改沿原射线估计胎头距离的方法，两次训练的胎头误差平均减少 **5.76 像素**，进展角保持不变。32 段开发视频上未观察到同样改善。仅对两次 STLD 训练的比较，100 图和 55 图合计原图 **40/40 项**均值有利于 Geo，右移一个像素后为 **39/40 项**。PIPNet-GSSL 和 Noisy Student 的右移结果仍待补充。

另从医学训练前的两份初始权重出发，在 34 张留出图上比较增加胎头监督前后的误差。两次训练的进展角误差均降低 1.23° 至 1.64°，胎头误差则一次下降、一次升高。两次 Geo 独立训练的原始种子分别为 2026110101、2026110102，STLD 和 PIPNet-GSSL 分别为 2026101801、2026101901。Geo 的完整训练历史及计算条件也有差别，现有结果不能把两次训练的差异全部归于随机种子。[研究报告 PDF](reports/progress_20261206/REPORT.pdf) · [在线正文](reports/progress_20261206/REPORT.md)

### 12 月 1 日分割教师辅助训练记录

[分割教师辅助训练报告（PDF）](reports/progress_20261201/REPORT.pdf) · [在线正文](reports/progress_20261201/REPORT.md) · [同组五项对照与方法来源](reports/progress_20261201/COMPARISONS.md)

训练时，UCD_Med 从部分无标注训练图像中提供胎头轮廓，用于修正 Geo 的训练目标。第 14,000 步的 Geo 再用 IUGC 2024 的 16 段视频、32 帧随附三点微调 64 步。新图的三个点和进展角均由 Geo 独立预测。[模型的训练与取点](reports/progress_20261201/COMPARISONS.md#当前单-geo-的训练过程)

单个 Geo 每帧推理一次，在旧医生标注的 100 帧上，五项平均误差均低于两版既有 STLD。STLD 在相同 Med 监督和同批三点微调下的结果尚缺，因此这个比较不能分离模型设计与训练资料的作用。与校正 UCD_Med 相比，Geo 的进展角误差较低（4.499° 对 5.151°），胎头误差仍较高（23.920 对 17.214 像素）。在公开训练集的 32 段开发视频上，扩大训练视频覆盖使胎头误差比同起点原方案低 3.045 像素，在旧医生组上则高 2.688 像素。独立患者上的表现尚待验证。

### 11 月 22 日阶段记录

[11 月 22 日三日进展](reports/progress_20261122/REPORT.md) · [两页 PDF](reports/progress_20261122/REPORT.pdf) · [全部 11 个参照配置](reports/progress_20261122/COMPARISONS.md)

在 100 张开发原图上，Geo 两份定位网络独立推理，胎头平均误差为 **26.48 像素**，介于两份原生 STLD（24.18、27.11）之间，进展角平均误差 **4.63°** 低于两者。外部 UCD_Med 分割器经相同位置校正后，胎头误差已为 **17.21 像素**。加入 Geo 后胎头逐图相同，角度误差由 5.15° 降至 **4.71°**。给各方法配上同一分割器后，胎头点逐图相同，角度差距缩小。另 50 张图上，使用相同的三视图取点方法时，Geo 的角度误差比双 STLD 高 **0.138°**。旧 STLD 训练时用过这 50 张图的标注，同等训练条件下的复验仍待完成。

### 11 月 19 日阶段记录

[11 月 19 日研究进展](reports/progress_20261119/REPORT.md) · [两页 PDF](reports/progress_20261119/REPORT.pdf) · [当前进展](docs/CURRENT_PROGRESS.md) · [阶段查阅导航](docs/ADVISOR_REVIEW_INDEX.md)

从两套新预热权重出发，各自对照是否开启教师伪监督。在几何一致性已开启时，加入伪监督使 AoP 平均误差分别降低 **0.604° 和 0.236°**。固定追加训练也在两套初态上降低了 FH、ALL、AoP 的平均误差。加入锚角监督后，两套初态的 FH 平均误差分别降低 **0.409 和 0.185 px**，FH 的 p95 都升高。FH 增强块的结果随初态改变，与 STLD 的匹配条件比较仍待完成。

## 2026-11-05 阶段结果

[阶段报告 PDF](reports/progress_20261105_reviewed/REPORT.pdf) · [报告正文](reports/progress_20261105_reviewed/REPORT.md) · [主实验与消融证据对应表](reports/progress_20261105_reviewed/EVIDENCE_MAP.md)

## 2026-11-05 专项结果快照

<details>
<summary>展开 FH 推理组合与过夜覆盖的早版记录</summary>

[一页报告 PDF](reports/progress_20261105/REPORT.pdf) · [报告正文](reports/progress_20261105/REPORT.md) · [比较表与完整口径](reports/progress_20261105/KEY_COMPARISONS.md) · [方法与限制](reports/progress_20261105/METHODS_AND_LIMITS.md) · [证据状态](reports/progress_20261105/EVIDENCE_STATUS.json)

原生 Geo 两训练来源在 Validation100 开发图像上的 ALL 误差均值为 **17.350 px**；匹配的 SGP−S 对照分别降低 **6.918 / 9.795 px**。S 保留无标签前向与教师流程，仅关闭辅助反传。一个来源的 FULL/NO_FH 训练对照出现指标取舍，尚不支持删除 FH 增强模块。

使用两份 Geo 与两份 STLD 输出的 B 对称半径组合达到 **ALL 15.758 px、FH 25.287 px、AoP 4.938°**。这是依赖 STLD 的组合输出，原生 Geo 的结果仍单列。其清洁 FH 相对 STLD 坐标集成高 **0.068 px**，相对两 STLD 单模型误差均值低 **0.359 px**；两种对照不可互换。

A/B 主实验各完成五条件；扩展按预算以 **partial** 关闭。A 完整覆盖离散 ±11 方格，B 完整覆盖离散 ±8 方格并有额外条件，均未完成预定 ±16。B 对 STLD1901 的 341 个实交条件五项均值均较低；对较强坐标集成、STLD1801 以及逐图检验仍有不利项。完整 ±8 的逐图五指标全部不退步条件为 **0/289**。这些是同一批100开发图像上的重复扰动，独立患者数未知，不构成临床或外部验证。

</details>

## 如何阅读与复核

- [阶段查阅导航](docs/ADVISOR_REVIEW_INDEX.md)：按研究问题查看证据与限制。
- [11 月 5 日专项数值表](reports/progress_20261105/KEY_COMPARISONS.md)与[CSV](reports/progress_20261105/KEY_COMPARISONS.csv)按模型身份列出误差平均、坐标集成及两种 p95 比较。
- [源码导航](docs/CODE_MAP.md)：公开 strict 核心、历史实现与当前可复核部分。
- [B组合函数](src/geoequi_ld/fh_radius_postprocess.py)及[合成测试](tests/test_fh_radius_postprocess.py)：精确提取封存组合逻辑；不包含四端点推理或完整生产训练入口。
- [来源与发布范围](docs/ATTRIBUTION_AND_RELEASE_SCOPE.md)、[方法引用](reports/progress_20261105/REFERENCES.md)与[MIT LICENSE](LICENSE)。

本仓包含聚合结果、可读报告及部分合法源码。完整 V2、当前结构消融与外部适配的生产训练入口未全部公开，**不能一键复现当前全部实验数字**。

## 历史结果保持原样

[2026-10 阶段报告](reports/progress_20261021/REPORT.pdf)与[完整五指标](reports/progress_20261021/RESULTS.md)保留当时口径。历史 [2026-10-06 Testing501 主表](reports/model_comparison_20261006/RESULTS.md)及[原报告](reports/model_comparison_20261006/REPORT.pdf)保持原样；旧 Testing501 的15.390 px与Validation100的19.978 px及本轮组合开发结果分属不同对象，不直接相减作提升结论。两个训练来源不是两份独立临床测试队列。

医学图像、逐例标签与预测、病例标识、权重、真实采样计划、私有执行记录和通信材料不在本次公开范围。更完整历史见[HISTORY](docs/HISTORY.md)。

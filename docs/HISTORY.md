# 历史导航

最新研究见 [12 月 7 日至 27 日进展](../reports/progress_20261227/REPORT.md)及[研究报告 PDF](../reports/progress_20261227/REPORT.pdf)。[12 月 6 日报告](../reports/progress_20261206/REPORT.md)、[12 月 1 日的分割教师辅助训练报告](../reports/progress_20261201/REPORT.md)和[10 月 6 日模型主表](../reports/model_comparison_20261006/RESULTS.md)保留各自的模型、数据划分和评价口径。

## 2026-12-27 复核三点定位和进展角的稳定性

12 月 27 日新增的是训练集五折留组验证。多视野融合与二维校正在三种内部参照下有 18/20 项领先，指定 14 项有 12 项达标。重抽时，胎头定位和进展角难以同时保持优势。该方案尚未在开发集验证。 [比较附表](../reports/progress_20261227/COMPARISONS.md) · [12 月 26 日版本](../reports/progress_20261226/REPORT.md)

## 2026-12-26 更新三点定位研究和稳定性核算

在相同开发图上补充重新拟合校正后的完整方案与跨视野单网的结果。固定 55 张与另外 45 张分别核算，保留训练图重合排查、训练侧改善未迁移的结果以及 [13 个外部配置的比较口径](../reports/progress_20261226/COMPARISONS.md)。未更改正式测试成绩。

## 2026-12-06 补齐同图方法比较

原报告未列齐已有基线在预定 55 图上的同图结果。本次按既有冻结坐标重新计算，补齐 11 种方法、15 个模型配置，未新增模型推理或训练。55 张原图上两个 Geo 的五项均值均优于两次 STLD、两次 PIPNet-GSSL，以及 TinyUSFM、TransUNet + USFM、MoCo、热图 U-Net、Mean Teacher 和 FixMatch。Noisy Student 官方双学生在左耻骨、胎头、三点平均和进展角四项上优于两个 Geo，Geo 的右耻骨误差较低。此前的 40/40 和 39/40 项分别是原位与右移图上对 STLD 的比较。[修订后的同图表](../reports/progress_20261206/COMPARISONS.md) · [更正前的固定版本](https://github.com/heixuan-vsmenghu/GeoEqui-LD/tree/64b49c3710f7373dd6067f260735e28bd3c64cae/reports/progress_20261206)

本期保留单改胎头距离读出在医生 100 图上平均减少 5.76 像素、在视频组未重现的结果。34 图训练对照的角度误差两次都下降，胎头误差一降一升。表中使用“独立训练”说明各次训练，Geo 的原始种子为 2026110101、2026110102，STLD 和 PIPNet-GSSL 为 2026101801、2026101901。Geo 的完整训练历史和计算条件有差别，现有比较尚不能将结果差异全部归于随机种子。

| 内容 | 保留入口 |
|---|---|
| 更新前README全文 | [固定版本](https://github.com/heixuan-vsmenghu/GeoEqui-LD/blob/435907190fd22ca4a8161bbaaeed62d8913c8db1/README.md) |
| 更新前CURRENT_PROGRESS全文 | [固定版本](https://github.com/heixuan-vsmenghu/GeoEqui-LD/blob/435907190fd22ca4a8161bbaaeed62d8913c8db1/docs/CURRENT_PROGRESS.md) |
| 更新前ADVISOR_REVIEW_INDEX全文 | [固定版本](https://github.com/heixuan-vsmenghu/GeoEqui-LD/blob/435907190fd22ca4a8161bbaaeed62d8913c8db1/docs/ADVISOR_REVIEW_INDEX.md) |
| 9月22日阶段摘要 | [PROGRESS.md](../reports/progress_20260922/PROGRESS.md) |
| 9月8日检查 | [监督](../reports/review_20260908/SUPERVISED_RESULTS.md) · [读出](../reports/review_20260908/HEATMAP_DSNT_CHECK.md) |
| 更早探索 | [研究索引](history/RESEARCH_INDEX.md) |
| 初版七行 | [HISTORY_V1](../reports/model_comparison_20261006/HISTORY_V1.md) |

旧文件与提交历史不删除、不强推；不同阶段的MSE/概率监督、GN/SAM等不可混称相同设置或跨表计算净收益。后续补证另存原记录，不在当前首页混排。


## 2026-10-21 结构与训练阶段记录

新增[Geo主线修订报告](../reports/progress_20261021/REPORT.md)及[问题落实情况](../reports/progress_20261021/REQUEST_ALIGNMENT.md)，结果截至2026-10-20。本文上方“当前”表述保留为历史时点；最新阶段入口见[当前进展](CURRENT_PROGRESS.md)。旧Testing501主表和旧报告原字节保留，不改写历史或拼接不同评价口径。

## 2026-10-22 发送版报告与源码导航

[两页报告](../reports/progress_20261021/REPORT.pdf)补充可点击GitHub入口，整理日期更新为10月22日，结果截止仍为10月20日。新增[源码阅读导航](CODE_MAP.md)，修正原strict及历史配置说明的过时指向；科学数值、代码计算和旧Testing主表保持原样。

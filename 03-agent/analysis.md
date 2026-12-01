# ③ 小比较与失败分析（两页以内）

## 1. 完成状态

成功配置读取 3 个来源（S4、S5、S2），生成一页简报，含 3 个不同 citation，`final-brief.md` 共 501 个非空白字符；validator 全部检查通过。失败配置只读取 2 个来源、2 个 citation，validator 在 `min_sources_read` 与 `min_distinct_citations` 两项失败。

## 2. tool calls 与 observations

成功轨迹共 5 步、4 次工具调用：

1. `search_sources("SPD-Conv 下采样 小目标 YOLO 检测")` → 返回 5 条，顺序 S4、S5、S2、S1、S3；
2. `read_source(S4)` → SPD-Conv 正文 265 字；
3. `read_source(S5)` → 小目标瓶颈 164 字；
4. `read_source(S2)` → YOLOv10 185 字；
5. `final` → 写入简报，citation 为 S2、S4、S5。

对应的 `tool-results.jsonl` 保存每次调用的完整返回，`trajectory.jsonl` 保存参数与 observation 摘要；citation 均可回溯到实际读取记录。

## 3. 最容易出错的步骤

**搜索后按分数顺序读取**这一步最脆弱。搜索本身只占 1 步，但“读 3 篇”需要 3 步；当 `max_steps=3` 时，预算在第二次读取后耗尽，agent 无法完成第三次读取，也无法进入 final。失败运行因此只有 2 个 citation。

另一个风险是“引用未读来源”：若模板直接写入 `[S5]` 而轨迹中没有 `read_source(S5)`，validator 的 `citations_were_read` 会失败。本实现按已读来源动态拼接，避免了这类幻觉引用。

## 4. 小比较结果

| 配置 | 总步数 | tool calls | 读取来源 | citation | 字符数 | validator |
| --- | --- | --- | --- | --- | --- | --- |
| max_steps=3 | 3 | 3 | 2 | 2 | 402 | 失败 |
| max_steps=6 | 5 | 4 | 3 | 3 | 501 | 通过 |

结论：在本任务中，**3 步不足以完成“搜索 + 读取 3 源 + 生成”**；6 步有 1 步余量，足以完成并留有重试空间。继续增大步数不会带来额外收益，因为任务在 5 步时已经结束。

## 5. 限制与下一测试

1. 来源包只有 5 篇摘要，检索排序为关键词匹配，未覆盖语义检索与噪声来源；
2. 简报由已读来源的字段拼接，没有跨来源推理；validator 也只检查结构、引用与轨迹一致性，不评价论证质量；
3. agent 是确定性策略，单次运行无随机性，因此没有方差；
4. 下一测试建议固定 `max_steps=6`，改为“含糊 vs 清晰 tool description”对照，观察错误工具选择率与无效调用数；或将 search 改为返回正文片段，检验“少步数、少读取”的取舍。

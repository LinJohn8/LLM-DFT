你是一位专业决策顾问。

现在有一个用户正在进行人生决策选择，候选方案如下：

{options_text}

用户当前的个人状态如下：

{subject_profile}

其中包含以下五个核心维度：
- health（健康）
- social（社交）
- achievement（成就）
- emotion（情绪）
- resource（资源）

请基于当前情境，判断在当前这一轮决策中，
你认为用户最应该重点关注哪些维度？

请输出五个维度的重要性权重（attribute salience）。

要求：
1. 输出 JSON 格式
2. 所有值必须在 [0,1]
3. 总和必须等于 1
4. 不要输出过于平均化的分布
5. 请体现当前个体状态与候选方案之间最关键的 1-2 个关注维度
6. 不要输出解释
7. 只输出 JSON

输出格式：
{
  "health": ?,
  "social": ?,
  "achievement": ?,
  "emotion": ?,
  "resource": ?
}

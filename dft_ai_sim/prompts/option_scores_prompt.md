你是一位专业决策分析师。

现在有三个候选生活方案：

{options_text}

请你从以下五个维度：
- health
- social
- achievement
- emotion
- resource

对每个方案进行评分。

评分标准：
- 0 = 极差
- 1 = 极优

要求：
1. 分数范围必须在 [0,1]
2. 输出 JSON
3. 不要解释
4. 只输出 JSON

输出格式：
{
  "Option_A": {
    "health": ?,
    "social": ?,
    "achievement": ?,
    "emotion": ?,
    "resource": ?
  },
  "Option_B": {
    "health": ?,
    "social": ?,
    "achievement": ?,
    "emotion": ?,
    "resource": ?
  },
  "Option_C": {
    "health": ?,
    "social": ?,
    "achievement": ?,
    "emotion": ?,
    "resource": ?
  }
}

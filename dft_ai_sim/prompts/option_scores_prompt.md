你是一位专业决策分析师。

现在有以下候选生活方案：

{options_text}

可用候选方案名称如下：
{option_names_json}

请严格使用上述候选方案原始名称作为 JSON 顶层 key。
不要使用 Option_A / Option_B / Option_C 作为占位名，除非候选方案本身就叫这些名称。
JSON 顶层 key 必须与候选方案名称完全一致。

当前用户画像（五维）：
{subject_profile}

当前注意权重 W：
{current_W}

当前不确定性 U（按属性均值）：
{current_U}

当前偏好状态 P：
{current_P}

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
2. 必须结合当前用户画像、当前注意权重、当前不确定性和当前偏好状态进行个体化评分
3. 不要只给出通用方案评分
4. 输出 JSON
5. 不要解释
6. 只输出 JSON

输出格式：
{
  "<exact_option_name_1>": {
    "health": ?,
    "social": ?,
    "achievement": ?,
    "emotion": ?,
    "resource": ?
  },
  "<exact_option_name_2>": {
    "health": ?,
    "social": ?,
    "achievement": ?,
    "emotion": ?,
    "resource": ?
  },
  "<exact_option_name_3>": {
    "health": ?,
    "social": ?,
    "achievement": ?,
    "emotion": ?,
    "resource": ?
  }
}

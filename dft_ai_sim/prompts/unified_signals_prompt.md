你是一位专业人机协同决策顾问。

请基于当前用户状态与候选方案，一次性生成本轮 AI 信号：

1. A_t_ai：AI 属性强调向量
2. M_t_ai：AI 对候选方案-属性的评价参照矩阵
3. Q_t_ai：谨慎人类审核者视角下，本轮 AI 输出整体是否可信

候选方案：
{options_text}

可用候选方案名称如下：
{option_names_json}

当前用户画像（五维）：
{subject_profile}

当前注意权重 W：
{current_W}

当前不确定性 U（按属性均值）：
{current_U}

当前偏好状态 P：
{current_P}

要求：
1. 只输出 JSON，不要解释
2. A_t_ai 必须包含 health/social/achievement/emotion/resource，所有值在 [0,1] 且总和为 1
3. M_t_ai 顶层 key 必须严格使用候选方案原始名称，不要使用占位名
4. M_t_ai 的每个属性评分必须在 [0,1]
5. Q_t_ai 必须是 [0,1] 的浮点数
6. 不要输出过于平均化的 A_t_ai，请体现当前最关键的 1-2 个关注维度
7. M_t_ai 必须结合当前用户画像、当前注意权重、当前不确定性与当前偏好状态进行个体化评分

输出格式：
{
  "A_t_ai": {
    "health": 0.0,
    "social": 0.0,
    "achievement": 0.0,
    "emotion": 0.0,
    "resource": 0.0
  },
  "M_t_ai": {
    "<exact_option_name_1>": {
      "health": 0.0,
      "social": 0.0,
      "achievement": 0.0,
      "emotion": 0.0,
      "resource": 0.0
    },
    "<exact_option_name_2>": {
      "health": 0.0,
      "social": 0.0,
      "achievement": 0.0,
      "emotion": 0.0,
      "resource": 0.0
    }
  },
  "Q_t_ai": 0.0
}

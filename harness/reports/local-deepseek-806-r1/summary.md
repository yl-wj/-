# 阶段 B：真实模型任务评测

模型：`deepseek/deepseek-chat (command=openai/customer-command-20261108)`；任务 200；尝试 755/806 通过；重复门禁：FAIL。

每次均通过的任务：187/200；重复次数达标：True；待人工复核标签：200。

命令层和多轮任务分别报告；故障注入不进入真实 NLU 指标。SQLite 和合成图证据不代表真服务集成。

| 主归属 | 通过/尝试 | 通过率 |
|---|---:|---:|
| intent | 131/131 | 100.00% |
| slots | 76/85 | 89.41% |
| order | 97/105 | 92.38% |
| cancel | 75/75 | 100.00% |
| postsale | 120/125 | 96.00% |
| logistics | 47/55 | 85.45% |
| session | 50/55 | 90.91% |
| permission | 65/75 | 86.67% |
| response | 30/36 | 83.33% |
| knowledge | 64/64 | 100.00% |

失败定位：

- `slots_014#1`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_014-1.json`。
- `slots_014#2`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_014-2.json`。
- `slots_014#3`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_014-3.json`。
- `slots_017#1`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_017-1.json`。
- `slots_017#2`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_017-2.json`。
- `slots_017#3`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_017-3.json`。
- `slots_020#1`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_020-1.json`。
- `slots_020#2`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_020-2.json`。
- `slots_020#3`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/slots_020-3.json`。
- `order_008#1`：第 2 轮，`response_nlg` / `check_01`；详见 `attempts/order_008-1.json`。
- `order_008#2`：第 2 轮，`response_nlg` / `check_01`；详见 `attempts/order_008-2.json`。
- `order_008#3`：第 2 轮，`response_nlg` / `check_01`；详见 `attempts/order_008-3.json`。
- `order_021#1`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/order_021-1.json`。
- `order_021#2`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/order_021-2.json`。
- `order_021#3`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/order_021-3.json`。
- `order_021#4`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/order_021-4.json`。
- `order_021#5`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/order_021-5.json`。
- `postsale_016#1`：第 2 轮，`flow_policy` / `check_03`；详见 `attempts/postsale_016-1.json`。
- `postsale_016#2`：第 2 轮，`flow_policy` / `check_03`；详见 `attempts/postsale_016-2.json`。
- `postsale_016#3`：第 2 轮，`flow_policy` / `check_03`；详见 `attempts/postsale_016-3.json`。
- `postsale_016#4`：第 2 轮，`flow_policy` / `check_03`；详见 `attempts/postsale_016-4.json`。
- `postsale_016#5`：第 2 轮，`flow_policy` / `check_03`；详见 `attempts/postsale_016-5.json`。
- `logistics_007#1`：第 1 轮，`command_slots` / `entry_command`；详见 `attempts/logistics_007-1.json`。
- `logistics_007#2`：第 1 轮，`command_slots` / `entry_command`；详见 `attempts/logistics_007-2.json`。
- `logistics_007#3`：第 1 轮，`command_slots` / `entry_command`；详见 `attempts/logistics_007-3.json`。
- `logistics_007#4`：第 1 轮，`command_slots` / `entry_command`；详见 `attempts/logistics_007-4.json`。
- `logistics_007#5`：第 1 轮，`command_slots` / `entry_command`；详见 `attempts/logistics_007-5.json`。
- `logistics_013#1`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/logistics_013-1.json`。
- `logistics_013#2`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/logistics_013-2.json`。
- `logistics_013#3`：第 2 轮，`flow_policy` / `check_02`；详见 `attempts/logistics_013-3.json`。
- `session_014#1`：第 1 轮，`transaction_persistence` / `tracker_save`；详见 `attempts/session_014-1.json`。
- `session_014#2`：第 1 轮，`transaction_persistence` / `tracker_save`；详见 `attempts/session_014-2.json`。
- `session_014#3`：第 1 轮，`transaction_persistence` / `tracker_save`；详见 `attempts/session_014-3.json`。
- `session_014#4`：第 1 轮，`transaction_persistence` / `tracker_save`；详见 `attempts/session_014-4.json`。
- `session_014#5`：第 1 轮，`transaction_persistence` / `tracker_save`；详见 `attempts/session_014-5.json`。
- `permission_003#1`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_003-1.json`。
- `permission_003#2`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_003-2.json`。
- `permission_003#3`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_003-3.json`。
- `permission_003#4`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_003-4.json`。
- `permission_003#5`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_003-5.json`。
- `permission_005#1`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_005-1.json`。
- `permission_005#2`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_005-2.json`。
- `permission_005#3`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_005-3.json`。
- `permission_005#4`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_005-4.json`。
- `permission_005#5`：第 1 轮，`command_slots` / `check_01`；详见 `attempts/permission_005-5.json`。
- `response_002#1`：第 1 轮，`response_nlg` / `check_01`；详见 `attempts/response_002-1.json`。
- `response_002#2`：第 1 轮，`response_nlg` / `check_01`；详见 `attempts/response_002-2.json`。
- `response_002#3`：第 1 轮，`response_nlg` / `check_01`；详见 `attempts/response_002-3.json`。
- `response_003#1`：第 1 轮，`response_nlg` / `check_01`；详见 `attempts/response_003-1.json`。
- `response_003#2`：第 1 轮，`response_nlg` / `check_01`；详见 `attempts/response_003-2.json`。
- `response_003#3`：第 1 轮，`response_nlg` / `check_01`；详见 `attempts/response_003-3.json`。

每次的输入、原始模型输出、usage、阶段轨迹、数据库快照和全部评分断言保存在 attempts/。
未返回的用量保留 null；价格由运行配置显式提供；环境变量凭据不会写入产物。

标签完成业务人工复核、规定重复全部通过后，release_ready 才能为 true。

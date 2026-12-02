# 登录与业务用户关联

重启服务后访问 `/login`，也可以继续访问 `/inspect`，未登录时会自动跳转到登录页。

| 用户 | 账号 | 初始密码 |
| --- | --- | --- |
| 管理员 | `root` | `root` |
| 已有业务用户 | 原 `user_id`，例如 `1001` | 原 `user_id`，例如 `1001` |
| 新用户 | 注册时自行填写 | 注册时自行填写 |

所有密码按项目要求明文保存在 MySQL `user_account.password` 中。
普通用户可以在工作台修改自己的密码。管理员的账号密码固定为 `root/root`，
可以通过“账号管理”修改其他用户的账号和密码。

## 数据表关系

```text
user_account.user_id → user_info.user_id
                         ├─ order_info.user_id → 订单明细、物流、售后
                         ├─ receive_info.user_id → 收货地址
                         └─ logistics_complaints_record.user_id → 物流投诉
```

`user_account` 保存 `account_id`、`username`、`password`、`role`、`user_id` 和创建时间。
用户名唯一，每个业务用户最多绑定一个账号。原有业务用户和交易记录会被保留。

`user_login_session` 保存登录会话、账号、当前业务用户和过期时间。
浏览器通过 HttpOnly Cookie 维持登录，默认有效期为 7 天；退出后会话立即失效。

管理员本身关联 `user_info.user_id = '0'`，登录后默认查看业务用户 `1001`。
管理员可在输入区选择其他已有业务用户，切换后聊天记录也按业务用户隔离。
普通用户固定使用自己的身份，对话内容、按钮和客户端参数都不能修改登录身份。

新用户注册会在同一事务中创建账号和用户资料，生成数字业务 ID，随后自动登录。
新用户的订单、地址、物流及售后记录按实际业务操作建立，不会继承演示用户的数据。

## 初始化与运行

首次登录时会自动补建登录表，为缺少账号的已有用户分配账号。
`init_db.py` 和 `gen_data.py` 也会同步补齐账号；重复执行不会重置已有密码。

如需手动补齐账号，在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -c "from wj_ai.api.auth import AuthService; print(AuthService.from_demo().initialize())"
```

启动服务：

```powershell
cd ecs_demo
..\.venv\Scripts\python.exe -m wj_ai inspect --model .
```

如果修改了 `actions/` 且使用已有运行包，先更新运行包，再重启：

```powershell
..\.venv\Scripts\python.exe -m wj_ai train --domain domain --data data --config config.yml --output models
```

这里的 `train` 是校验并打包配置和业务代码，不涉及模型权重训练。

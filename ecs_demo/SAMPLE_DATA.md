# 电商客服模拟数据

`gen_data.py` 为现有 17 张业务表生成关联完整的模拟数据，可在 `/inspect` 中直接查询订单、查看物流、修改收货信息、取消订单和申请售后。

本次在本地 `ecs` 库的 10 个原有用户基础上新增了 **100 个用户（1011～1110）**，并补全原有用户资料。默认用户 `1001` 同样具有完整的订单场景。

## 当前数据量

| 表 | 条数 |
| --- | ---: |
| user_info | 110 |
| receive_info | 195 |
| order_info | 1100 |
| order_detail | 1660 |
| logistics | 902 |
| order_logistics | 770 |
| postsale | 330 |
| postsale_logistics | 132 |
| logistics_complaints_record | 127 |
| sku_info | 100 |
| product_category | 7 |
| region | 3338 |
| order_status | 7 |
| postsale_status | 12 |
| postsale_reason | 48 |
| logistics_company | 6 |
| logistics_complaint | 17 |

用户资料包含姓名、手机号、邮箱、性别、注册时间、最近登录时间、会员等级和账号状态。姓名、联系方式均为模拟数据，邮箱使用 `example.com`。旧库仅有 `user_id` 时，脚本会添加可空资料列。

每个用户有 1～3 个收货地址、10 个订单，涵盖待支付、待发货、在途、已签收、近期完成、历史完成、取消、处理中售后和完成的售后。订单有 1～3 个不同商品，金额使用 Decimal 并保留两位小数。

售后覆盖退款、退货、换货、审核、驳回、处理中及完成场景。换货退款金额为 NULL；退换货物流与原始订单物流分别通过关联表连接，轨迹包含快递公司、运单号、时间和地点。已有商品、库存、地区等字典数据保留，缺少的售后申请状态和投诉选项会补齐。

## 执行与校验

在项目目录的 PowerShell 中运行：

```powershell
cd D:\Python-Project\llm_customer_service\ecs_demo

# 本次执行的命令；重复执行相同命令不会继续新增用户或订单。
..\.venv\Scripts\python.exe gen_data.py --start-user-id 1011 --users 100 --include-existing-users

# 只读检查：外键、金额、时间、状态、用户归属及售后物流。
..\.venv\Scripts\python.exe gen_data.py --validate-only

# 业务逻辑及退款 NULL 持久化回归检查，不连接 MySQL。
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

连接配置读取 `ecs_demo/.env` 和进程环境变量中的 `MYSQL_HOST`、`MYSQL_PORT`、`MYSQL_DB`、`MYSQL_USER`、`MYSQL_PASSWORD`。默认本地地址为 `localhost:3306`，数据库为 `ecs`；连接 Docker 中的 MySQL 时填写实际映射端口。

每次生成前，全部表结构和原始数据备份至 `.sample-data/backups/`；最新统计、校验结果和示例订单写入 `.sample-data/latest-report.json`。这些文件已加入 Git 忽略规则。交易数据在同一事务内提交，校验失败会回滚。

模拟地址和订单使用固定 ID，例如 `rec_demo_1001_01`、`ord_demo_1001_03`。重复执行会复用现有记录，保留联调时对订单和资料的修改，不会重置订单状态或刷新已有订单时间。扩大用户范围时显式指定新的 ID 区间。

## 联调示例

打开 `http://127.0.0.1:5005/inspect`，点击“新建对话”，用户填 `1001` 并点击“切换”，可以分别测试：

- “帮我查询订单信息”：选择订单并查看商品、实付金额和收货信息。
- “查询物流”：选择已发货订单，查看快递公司、运单和轨迹。
- “修改收货地址”：选择待发货等允许修改的订单。
- “取消订单”：选择待支付或待发货订单。
- “申请售后”：选择符合条件的已收货订单。

`1001` 的示例订单：`ord_demo_1001_01` 待支付，`ord_demo_1001_02` 待发货，`ord_demo_1001_03` 已发货，`ord_demo_1001_04` 已签收。页面的 `user_id` 是业务用户 ID，与对话 `session_id` 分开。

数据库工具中刷新表结构后可执行：

```sql
SELECT user_id, user_name, phone, email, member_level, register_time
FROM user_info ORDER BY CAST(user_id AS UNSIGNED);

SELECT order_id, order_status, create_time, payment_time, delivered_time, complete_time
FROM order_info WHERE user_id = '1001' ORDER BY create_time DESC;

SELECT order_status, COUNT(*) AS total FROM order_info GROUP BY order_status;
SELECT postsale_type, postsale_status, COUNT(*) AS total
FROM postsale GROUP BY postsale_type, postsale_status;
```

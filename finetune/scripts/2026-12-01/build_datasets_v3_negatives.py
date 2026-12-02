"""在 `seeds_v2_2500` 基础上增量补充 150 条高质量槽位负样本，构建 `seeds_v3_2724`。

设计原则：
1. 保持 `seeds_v2_2500` 与 `datasets_v2_2500` 一字不动，所有 v3 种子独立输出至
   `finetune/data/seeds_v3_2724/`；原始 `validation (85)` 与 `test (85)` 保持 100% 不变。
2. 新增 150 条 `split="train"`、`priority="P0"`、`output="clarify"` 负样本，精准补齐 v2 训练盲区：
   - A. 错槽位抢答拒填 (`wrong_slot_reject`, 90 条)：系统问槽位 A，用户答槽位 B/无关联信息，必须 `clarify`
   - B. 重复催促当前活跃流 (`repeat_flow_reject`, 45 条)：已在某流程收集槽位，用户重复提该业务，必须 `clarify`
   - C. 历史旧值干扰忘记当前值 (`history_stale_no_reuse`, 15 条)：历史有旧单号/旧电话/旧姓名/旧地址，用户说忘了/别用旧的，必须 `clarify`
3. 严苛防泄漏门禁：
   - 对 150 条新增样本执行原始 + 归一化 0 重合校验，确保与以下全部评测集 0 重合：
     `seeds_v2_2500 (val+test)`、`datasets_hard_test_v1 (300)`、`datasets_hard_test_v2 (500)`、
     `harness/datasets/v1 (200)`、`harness/datasets/v2 (500)`；
   - 通过 `privacy_errors`、`semantic_errors`、`strict_commands` 全部门禁检查。
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finetune.core import (  # noqa: E402
    Renderer,
    json_text,
    privacy_errors,
    semantic_errors,
    sha,
    strict_commands,
    write_jsonl,
)

V2_SEEDS_DIR = ROOT / "finetune/data/seeds_v2_2500"
V3_SEEDS_DIR = ROOT / "finetune/data/seeds_v3_2724"
HARD_V1_PATH = ROOT / "finetune/artifacts/datasets_hard_test_v1/command_test.manifest.jsonl"
HARD_V2_PATH = ROOT / "finetune/artifacts/datasets_hard_test_v2/command_test.manifest.jsonl"
HARNESS_V1_PATH = ROOT / "harness/datasets/v1/tasks.jsonl"
HARNESS_V2_PATH = ROOT / "harness/datasets/v2/tasks.jsonl"


def norm_text(text: str) -> str:
    return re.sub(r"""[\s，。！？、,.!?;；:："'“”‘’（）()【】\[\]~～\-—]+""", "", text).lower()


def ctx_collect(
    flow: str,
    slot: str,
    slots: dict | None = None,
    history: list[dict] | None = None,
) -> dict:
    c: dict = {
        "active_flow": flow,
        "requested_slot": slot,
        "slots": slots or {},
    }
    if history:
        c["history"] = history
    return c


def row(idx: int, label: str, user_input: str, context: dict) -> dict:
    return {
        "id": f"command.v3_neg.{label}.{idx:03d}",
        "group_id": f"command.v3_neg.{label}_{idx:03d}",
        "task": "command",
        "split": "train",
        "label": label,
        "priority": "P0",
        "input": user_input,
        "output": "clarify",
        "context": context,
        "source": "curated_v3_negatives_2026_12_01",
        "human_reviewed": True,
        "required_terms": [],
        "forbidden_terms": [],
    }


def build_v3_negatives() -> list[dict]:
    items: list[dict] = []

    # =========================================================================
    # A. wrong_slot_reject (90): 问槽位 A 却答槽位 B 或其他无关字段 -> clarify
    # =========================================================================
    wrong_slots: list[tuple[str, dict]] = [
        # A1. apply_postsale collecting order_id (12)
        ("商品外盒摔裂而且主机有划痕，所以要退掉", ctx_collect("apply_postsale", "order_id")),
        ("我想走仅退款不寄回商品", ctx_collect("apply_postsale", "order_id")),
        ("麻烦帮我更换成大一码的白色款", ctx_collect("apply_postsale", "order_id")),
        ("我是留的手机号 13800000001 下单的", ctx_collect("apply_postsale", "order_id")),
        ("寄件收货地址在杭州余杭区梦想小镇", ctx_collect("apply_postsale", "order_id")),
        ("收件人写的林嘉木，你直接按姓名找吧", ctx_collect("apply_postsale", "order_id")),
        ("东西开机三分钟就黑屏重启，质量不行", ctx_collect("apply_postsale", "order_id")),
        ("选第2项退货退款就行了", ctx_collect("apply_postsale", "order_id")),
        ("我确认要办换货，直接给我提交吧", ctx_collect("apply_postsale", "order_id")),
        ("因为发过来的口味跟拍的不一样", ctx_collect("apply_postsale", "order_id")),
        ("联系手机是 13900000002，你可以打给我", ctx_collect("apply_postsale", "order_id")),
        ("买的是那款静音落地扇，花了我三百多块", ctx_collect("apply_postsale", "order_id")),
        # A2. apply_postsale collecting postsale_type (10)
        ("单号 ord_ft_6101 我再发一遍给你", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6101"})),
        ("我收货电话是 13700000003", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6102"})),
        ("寄到北京海淀区中关村大街18号", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6103"})),
        ("收件人姓名叫宋知远", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6104"})),
        ("里面少放了说明书和保修卡", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6105"})),
        ("快递箱子淋雨泡烂了，商品受潮发霉", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6106"})),
        ("订单编号 ord_ft_6107，昨晚刚签收的", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6107"})),
        ("收件人手机号 13800000001 记一下", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6108"})),
        ("颜色发得太暗沉，跟页面照片差挺多", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6109"})),
        ("我买的两件商品总价五百八十元", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6110"})),
        # A3. apply_postsale collecting postsale_type_confirmed (8)
        ("我的单号是 ord_ft_6111", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6111", "postsale_type": "退货"})),
        ("原因是电源线接口松动充不了电", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6112", "postsale_type": "换货"})),
        ("我的手机号码 13900000002", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6113", "postsale_type": "退款"})),
        ("收货人写的是周明轩", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6114", "postsale_type": "退货"})),
        ("寄回仓库的地址发成上海市徐汇区", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6115", "postsale_type": "退货"})),
        ("因为外箱挤压导致玻璃杯碎了一只", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6116", "postsale_type": "退款"})),
        ("订单号 ord_ft_6117，昨天下午收到的", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6117", "postsale_type": "换货"})),
        ("联系电话填 13700000003 就行", ctx_collect("apply_postsale", "postsale_type_confirmed", {"order_id": "ord_ft_6118", "postsale_type": "退款"})),
        # A4. modify_order_receive_info collecting order_id (10)
        ("新手机号改成 13800000001 就行", ctx_collect("modify_order_receive_info", "order_id")),
        ("收件人姓名换成方思明", ctx_collect("modify_order_receive_info", "order_id")),
        ("帮我改寄到广州市越秀区东风中路50号", ctx_collect("modify_order_receive_info", "order_id")),
        ("我确认保存所有修改，不用再问了", ctx_collect("modify_order_receive_info", "order_id")),
        ("省市区填浙江省宁波市鄞州区", ctx_collect("modify_order_receive_info", "order_id")),
        ("我要修改收货人电话这一项", ctx_collect("modify_order_receive_info", "order_id")),
        ("其余收货项全都没问题，不改别的了", ctx_collect("modify_order_receive_info", "order_id")),
        ("收件人改成沈念安，电话 13900000002", ctx_collect("modify_order_receive_info", "order_id")),
        ("地址编号用 rec_ft_6120 那一条", ctx_collect("modify_order_receive_info", "order_id")),
        ("街道写人民东路99号银泰中心B座", ctx_collect("modify_order_receive_info", "order_id")),
        # A5. modify_order_receive_info collecting receive_id (6)
        ("把收货人名字改成陆明哲", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6121"})),
        ("手机号换成 13700000003 即可", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6122"})),
        ("我同意直接保存修改", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6123"})),
        ("省份填江苏省，城市填无锡市", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6124"})),
        ("不用继续改其他内容了", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6125"})),
        ("订单号就是 ord_ft_6126 啊", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6126"})),
        # A6. modify_order_receive_info collecting receiver_phone (10)
        ("新收件人叫郑嘉豪", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6127"})),
        ("改到福建省厦门市思明区鹭江道12号", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6128"})),
        ("我的单号是 ord_ft_6129", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6129"})),
        ("收货人写韩清扬", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6130"})),
        ("确认保存这份收货信息", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6131"})),
        ("省份改成山东省青岛市", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6132"})),
        ("地址编号是 rec_ft_6133", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6133"})),
        ("门牌号写科技中二路18号软件园", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6134"})),
        ("收件姓名改成许若初", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6135"})),
        ("不需要再继续改别的字段", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6136"})),
        # A7. modify_order_receive_info collecting receiver_name (10)
        ("新手机号码 13800000001", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6137"})),
        ("联系电话改成 13900000002 吧", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6138"})),
        ("街道地址写解放大道688号广场A栋", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6139"})),
        ("省份改成湖南省长沙市", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6140"})),
        ("订单编号 ord_ft_6141", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6141"})),
        ("收货ID是 rec_ft_6142", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6142"})),
        ("确认提交保存不用再核对了", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6143"})),
        ("区县填岳麓区梅溪湖街道", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6144"})),
        ("我电话是 13700000003，记下来", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6145"})),
        ("改成寄到合肥市蜀山区长江西路200号", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6146"})),
        # A8. modify_order_receive_info collecting province/city/district/street (12)
        ("联系电话 13800000001", ctx_collect("modify_order_receive_info", "receive_province", {"order_id": "ord_ft_6147"})),
        ("收件人名字写魏子昂", ctx_collect("modify_order_receive_info", "receive_province", {"order_id": "ord_ft_6148"})),
        ("详细门牌号是星海湾9号楼802室", ctx_collect("modify_order_receive_info", "receive_province", {"order_id": "ord_ft_6149"})),
        ("我的电话改成 13900000002", ctx_collect("modify_order_receive_info", "receive_city", {"order_id": "ord_ft_6150", "receive_province": "浙江省"})),
        ("收货人写顾清风", ctx_collect("modify_order_receive_info", "receive_city", {"order_id": "ord_ft_6151", "receive_province": "广东省"})),
        ("订单号 ord_ft_6152", ctx_collect("modify_order_receive_info", "receive_city", {"order_id": "ord_ft_6152", "receive_province": "江苏省"})),
        ("手机号 13700000003 帮我记下", ctx_collect("modify_order_receive_info", "receive_district", {"order_id": "ord_ft_6153", "receive_province": "浙江省", "receive_city": "杭州市"})),
        ("收件人改成严景明", ctx_collect("modify_order_receive_info", "receive_district", {"order_id": "ord_ft_6154", "receive_province": "广东省", "receive_city": "深圳市"})),
        ("订单编号是 ord_ft_6155", ctx_collect("modify_order_receive_info", "receive_district", {"order_id": "ord_ft_6155", "receive_province": "江苏省", "receive_city": "南京市"})),
        ("电话是 13800000001，你先填一下", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6156"})),
        ("收件人姓名是唐若溪", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6157"})),
        ("单号 ord_ft_6158，你核对下", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6158"})),
        # A9. modify_order_receive_info collecting set_receive_info / if_modify_continue (4)
        ("收货人姓名叫梁子墨", ctx_collect("modify_order_receive_info", "set_receive_info", {"order_id": "ord_ft_6159"})),
        ("手机号是 13900000002", ctx_collect("modify_order_receive_info", "set_receive_info", {"order_id": "ord_ft_6160"})),
        ("订单号 ord_ft_6161", ctx_collect("modify_order_receive_info", "if_modify_continue", {"order_id": "ord_ft_6161"})),
        ("收货人写程知节", ctx_collect("modify_order_receive_info", "if_modify_continue", {"order_id": "ord_ft_6162"})),
        # A10. cancel_order collecting order_id / if_cancel_order (4)
        ("我确定要取消，直接帮我退单", ctx_collect("cancel_order", "order_id")),
        ("收件电话是 13800000001，地址在苏州", ctx_collect("cancel_order", "order_id")),
        ("订单编号 ord_ft_6163", ctx_collect("cancel_order", "if_cancel_order", {"order_id": "ord_ft_6163"})),
        ("收货人是高明宇，手机 13700000003", ctx_collect("cancel_order", "if_cancel_order", {"order_id": "ord_ft_6164"})),
        # A11. query_order_detail / query_shipping_order_logistics collecting order_id (4)
        ("寄到重庆市渝中区解放碑步行街88号", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("收货人叫何志远，电话 13800000001", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("买的是那台扫地机器人，付了一千六百元", ctx_collect("query_order_detail", "order_id")),
        ("联系电话 13900000002，收件人在长沙", ctx_collect("query_order_detail", "order_id")),
    ]
    assert len(wrong_slots) == 90, len(wrong_slots)
    for i, (inp, ctx) in enumerate(wrong_slots, 1):
        items.append(row(i, "wrong_slot_reject", inp, ctx))

    # =========================================================================
    # B. repeat_flow_reject (45): 正在收集槽位时用户重复提当前业务，必须 clarify (绝不重开流/乱填null)
    # =========================================================================
    repeat_flows: list[tuple[str, dict]] = [
        # B1. query_order_detail (8)
        ("帮我把订单详情调出来看看呀", ctx_collect("query_order_detail", "order_id")),
        ("快查一下我的订单明细吧", ctx_collect("query_order_detail", "order_id")),
        ("说了我要看订单记录，怎么还不给我看", ctx_collect("query_order_detail", "order_id")),
        ("我想核对一下自己买过的订单详情", ctx_collect("query_order_detail", "order_id")),
        ("赶紧查下我的订单状态和金额啊", ctx_collect("query_order_detail", "order_id")),
        ("我要查询我的订单详情信息", ctx_collect("query_order_detail", "order_id")),
        ("麻烦给我翻一下订单明细列表", ctx_collect("query_order_detail", "order_id", {}, [{"role": "user", "content": "查订单"}, {"role": "assistant", "content": "请提供您要查询的订单号。"}])),
        ("就帮我查订单啊，听不懂吗", ctx_collect("query_order_detail", "order_id")),
        # B2. query_shipping_order_logistics (9)
        ("赶紧帮我查查快递走到哪儿了", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("我想看我的包裹物流派送进度呀", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("说了帮我追踪一下运单动态，快点", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("查一下我那个件发到哪个中转站了", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("怎么还不告诉我快递到哪里了", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("我要查快递物流轨迹啊", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("快帮我看看包裹今天能不能送到", ctx_collect("query_shipping_order_logistics", "order_id", {}, [{"role": "user", "content": "看物流"}, {"role": "assistant", "content": "请告诉我您的订单号。"}])),
        ("帮我查下发货后的物流信息呗", ctx_collect("query_shipping_order_logistics", "order_id")),
        ("我就是要查快递进度，快查呀", ctx_collect("query_shipping_order_logistics", "order_id")),
        # B3. cancel_order (8)
        ("赶紧帮我把这单取消掉吧", ctx_collect("cancel_order", "order_id")),
        ("说了我要撤单不买了，快给我取消", ctx_collect("cancel_order", "order_id")),
        ("帮我把刚下的订单作废掉啊", ctx_collect("cancel_order", "order_id")),
        ("我要退订取消订单，赶快处理", ctx_collect("cancel_order", "order_id")),
        ("怎么还没帮我取消订单呢", ctx_collect("cancel_order", "order_id", {}, [{"role": "user", "content": "取消订单"}, {"role": "assistant", "content": "请提供您要取消的订单号。"}])),
        ("快点把我拍的那笔单子取消了吧", ctx_collect("cancel_order", "order_id")),
        ("这笔单子我要取消订单，帮我操作", ctx_collect("cancel_order", "order_id")),
        ("请马上协助我撤销订单", ctx_collect("cancel_order", "order_id")),
        # B4. apply_postsale (10)
        ("快给我办理售后申请吧", ctx_collect("apply_postsale", "order_id")),
        ("说了东西坏了我要走售后流程", ctx_collect("apply_postsale", "order_id")),
        ("怎么这么慢，我要申请售后啊", ctx_collect("apply_postsale", "order_id")),
        ("赶紧帮我把售后退换货办一下", ctx_collect("apply_postsale", "order_id")),
        ("我要发起售后，快点给我弄", ctx_collect("apply_postsale", "order_id", {}, [{"role": "user", "content": "办售后"}, {"role": "assistant", "content": "请先提供订单号。"}])),
        ("我就是想申请售后啊，赶紧帮我办", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6201"})),
        ("快点给我把这单售后走完吧", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6202"})),
        ("帮我办一下这笔单子的售后手续", ctx_collect("apply_postsale", "postsale_type", {"order_id": "ord_ft_6203"})),
        ("赶紧帮我处理这笔售后申请啊", ctx_collect("apply_postsale", "postsale_reason", {"order_id": "ord_ft_6204", "postsale_type": "退货"})),
        ("说了要申请售后，怎么还在磨蹭", ctx_collect("apply_postsale", "postsale_reason", {"order_id": "ord_ft_6205", "postsale_type": "换货"})),
        # B5. modify_order_receive_info (10)
        ("快帮我修改一下订单的收货信息", ctx_collect("modify_order_receive_info", "order_id")),
        ("说了我要换收货地址，赶紧给我改", ctx_collect("modify_order_receive_info", "order_id")),
        ("帮我更改一下这单的收件信息吧", ctx_collect("modify_order_receive_info", "order_id", {}, [{"role": "user", "content": "改地址"}, {"role": "assistant", "content": "请先提供需要修改的订单号。"}])),
        ("我就是要改收货手机号，快点操作", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6206"})),
        ("帮我把收件电话修改一下嘛", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6207"})),
        ("我要把收货人名字改一下，快帮我改", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6208"})),
        ("帮我更换一下订单的收件人姓名吧", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6209"})),
        ("赶紧帮我把收货街道地址修改掉", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6210"})),
        ("我想把寄件地址换个新的，快点办", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6211"})),
        ("帮我把收货信息改好就行，别墨迹", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6212"})),
    ]
    assert len(repeat_flows) == 45, len(repeat_flows)
    for i, (inp, ctx) in enumerate(repeat_flows, 1):
        items.append(row(i, "repeat_flow_reject", inp, ctx))

    # =========================================================================
    # C. history_stale_no_reuse (15): 历史里有旧值，用户说忘了/别用旧的/待查 -> clarify
    # =========================================================================
    h_oid = lambda oid: [
        {"role": "user", "content": f"上回那笔单子 {oid} 已经处理完了"},
        {"role": "assistant", "content": f"明白，订单 {oid} 的信息我已记录。"},
    ]
    h_phone = [
        {"role": "user", "content": "我以前绑的旧号码是 13800000001"},
        {"role": "assistant", "content": "好的，请问新的收货人手机号是多少？"},
    ]
    h_name = [
        {"role": "user", "content": "上次填的收件人名字叫陈浩"},
        {"role": "assistant", "content": "请问本次要改成哪位收货人？"},
    ]
    h_addr = [
        {"role": "user", "content": "之前一直寄到南京市玄武区珠江路68号"},
        {"role": "assistant", "content": "好的，请提供新的详细街道地址。"},
    ]
    stale_cases: list[tuple[str, dict]] = [
        ("新订单号我一时半会儿想不起来了，别抄前面那个", ctx_collect("query_order_detail", "order_id", {}, h_oid("ord_ft_6301"))),
        ("哎呀单号没记在手边，你先别随便替我填旧的", ctx_collect("cancel_order", "order_id", {}, h_oid("ord_ft_6302"))),
        ("让我去订单列表翻一下编号，先别拿上回那个顶上", ctx_collect("apply_postsale", "order_id", {}, h_oid("ord_ft_6303"))),
        ("这单号我忘了是多少，你先等等别瞎猜", ctx_collect("query_shipping_order_logistics", "order_id", {}, h_oid("ord_ft_6304"))),
        ("具体要改哪一单的编号我还没找到，稍等两分钟", ctx_collect("modify_order_receive_info", "order_id", {}, h_oid("ord_ft_6305"))),
        ("单号太长了我背不下来，等我翻下聊天记录再发你", ctx_collect("query_order_detail", "order_id", {}, h_oid("ord_ft_6306"))),
        ("我手机里好几个单号搞混了，先别填旧的容我核对下", ctx_collect("apply_postsale", "order_id", {}, h_oid("ord_ft_6307"))),
        ("新换的手机号码我还没背熟，先等我查一下通讯录", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6311"}, h_phone)),
        ("家里人的新电话还没发到微信里，千万别沿用旧号", ctx_collect("modify_order_receive_info", "receiver_phone", {"order_id": "ord_ft_6312"}, h_phone)),
        ("具体要改成谁签收我还在问，先别填刚才那个陈浩", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6313"}, h_name)),
        ("收件人全名我一时记不清怎么写了，稍等我确认下", ctx_collect("modify_order_receive_info", "receiver_name", {"order_id": "ord_ft_6314"}, h_name)),
        ("新搬去的楼栋门牌我还没记住，先别用之前珠江路那条", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6315"}, h_addr)),
        ("详细门牌号朋友还没发给我，等会再填别抄旧地址", ctx_collect("modify_order_receive_info", "receive_street_address", {"order_id": "ord_ft_6316"}, h_addr)),
        ("要选哪个地址编号我还没看清，别直接用上次那个", ctx_collect("modify_order_receive_info", "receive_id", {"order_id": "ord_ft_6317"}, [
            {"role": "user", "content": "之前用的是 rec_ft_6301"},
            {"role": "assistant", "content": "请提供本次要使用的收货地址编号。"},
        ])),
        ("我现在手头找不到订单编号，你别自己胡乱填一个", ctx_collect("cancel_order", "order_id", {}, h_oid("ord_ft_6308"))),
    ]
    assert len(stale_cases) == 15, len(stale_cases)
    for i, (inp, ctx) in enumerate(stale_cases, 1):
        items.append(row(i, "history_stale_no_reuse", inp, ctx))

    assert len(items) == 150, len(items)
    return items


def load_all_eval_utterances() -> tuple[set[str], set[str]]:
    raw_set: set[str] = set()
    norm_set: set[str] = set()

    # 1. val & test from seeds_v2_2500
    for line in (V2_SEEDS_DIR / "command.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") != "train":
            t = r["input"].strip()
            raw_set.add(t)
            norm_set.add(norm_text(t))

    # 2. hard_test_v1 (300) and hard_test_v2 (500)
    for p in (HARD_V1_PATH, HARD_V2_PATH):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["input"].strip()
            raw_set.add(t)
            norm_set.add(norm_text(t))

    # 3. harness v1 (200) and v2 (500)
    for p in (HARNESS_V1_PATH, HARNESS_V2_PATH):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t_obj = json.loads(line)
            for turn in t_obj.get("inputs", {}).get("turns", []):
                t = (turn.get("text") or "").strip() if isinstance(turn, dict) else ""
                if t:
                    raw_set.add(t)
                    norm_set.add(norm_text(t))

    return raw_set, norm_set


def main() -> None:
    new_rows = build_v3_negatives()
    eval_raw, eval_norm = load_all_eval_utterances()
    renderer = Renderer()

    # Check internal uniqueness, contract compliance, and 0 overlap against all eval sets
    seen_ids: set[str] = set()
    seen_inputs: set[str] = set()
    seen_prompt_sigs: set[str] = set()
    leaks: list[tuple[str, str]] = []

    for r in new_rows:
        assert r["id"] not in seen_ids, f"Duplicate id: {r['id']}"
        seen_ids.add(r["id"])

        u = r["input"].strip()
        nu = norm_text(u)
        assert nu not in seen_inputs, f"Duplicate new input: {r['id']} -> {u}"
        seen_inputs.add(nu)

        if u in eval_raw or nu in eval_norm:
            leaks.append((r["id"], u))

        p_errs = privacy_errors(r)
        assert not p_errs, f"Privacy error in {r['id']}: {p_errs}"

        s_errs = semantic_errors(r, r["output"], renderer)
        assert not s_errs, f"Semantic error in {r['id']}: {s_errs}"

        strict_commands(r["output"], flow_ids=renderer.flow_ids, domain=renderer.domain, context=r.get("context", {}))

        prompt = renderer.render(r)
        sig = sha(json_text(prompt))
        assert sig not in seen_prompt_sigs, f"Duplicate rendered prompt: {r['id']}"
        seen_prompt_sigs.add(sig)

    if leaks:
        raise ValueError(f"Leakage against eval sets detected ({len(leaks)}): {leaks[:10]}")

    # Copy all 8 task seed files from seeds_v2_2500 into seeds_v3_2724
    V3_SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    for src in V2_SEEDS_DIR.glob("*.jsonl"):
        if src.name != "command.jsonl":
            shutil.copy2(src, V3_SEEDS_DIR / src.name)

    v2_cmd_rows = [
        json.loads(line)
        for line in (V2_SEEDS_DIR / "command.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v2_train_norm = {norm_text(r["input"]) for r in v2_cmd_rows if r["split"] == "train"}
    dup_train = [(r["id"], r["input"]) for r in new_rows if norm_text(r["input"]) in v2_train_norm]
    if dup_train:
        raise ValueError(f"Duplicate with existing v2 train ({len(dup_train)}): {dup_train[:10]}")

    merged = v2_cmd_rows + new_rows
    write_jsonl(V3_SEEDS_DIR / "command.jsonl", merged)

    split_counts = dict(Counter(r["split"] for r in merged))
    new_label_counts = dict(Counter(r["label"] for r in new_rows))
    print(
        json.dumps(
            {
                "status": "OK",
                "seeds_dir": str(V3_SEEDS_DIR),
                "v2_command_total": len(v2_cmd_rows),
                "added_negatives": len(new_rows),
                "v3_command_total": len(merged),
                "v3_split_counts": split_counts,
                "added_labels": new_label_counts,
                "eval_leakage_hits": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

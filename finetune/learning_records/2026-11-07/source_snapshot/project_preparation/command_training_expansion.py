"""Deterministic train-only synthetic additions; never derive rows from holdouts."""
from __future__ import annotations

import json


def extra_command_training_rows():
    rows = []

    def state(requested, flow="apply_postsale", **slots):
        if flow == "apply_postsale" and requested in {"postsale_type", "postsale_type_confirmed", "postsale_reason"}:
            slots.setdefault("postsale_eligible", True)
        if flow == "apply_postsale" and requested == "postsale_reason":
            slots.setdefault("postsale_type_confirmed", True)
        return {"active_flow": flow, "requested_slot": requested, "slots": slots}

    def slot(name, value):
        return f"set slot {name} {json.dumps(value, ensure_ascii=False)}"

    def add(family, phrases, answer, *, context=None, label=None, priority="P0"):
        for index, phrase in enumerate(phrases, 1):
            rows.append({
                "id": f"command.expand_v2.{family}.{index}",
                "group_id": f"command.expand_v2.{family}",
                "task": "command", "split": "train", "label": label or family,
                "priority": priority, "input": phrase, "output": answer,
                "context": context or {},
                "source": "assistant_authored_synthetic_v2_training_expansion",
                "human_reviewed": False, "required_terms": [], "forbidden_terms": [],
            })

    add("idle_cancel_order", [
        "这笔尚未付款的订单帮我撤掉", "我决定不购买这单了，关闭订单",
        "麻烦取消那笔还没发出的订单", "未发货那单不需要了，请撤销",
        "请把这笔未支付订单作废", "还没支付，我想关闭这一笔交易",
        "订单还没寄出，帮我取消购买", "这笔购买计划变了，我要撤销订单",
    ], "start flow cancel_order", label="route:cancel_order", priority="P1")

    types = {
        "退款": ["保留商品，只需要退回货款", "货品不用寄回，请把款项退还",
                 "我想退款但不寄回这件商品", "钱退给我就行，东西不退回",
                 "不退实物，只处理金额退还", "货物留在我这里，办理退钱"],
        "退货": ["这件寄还商家后把款项退给我", "我要退回实物并收回货款",
                 "商品寄回去，钱也需要退还", "把东西还给商家，不需要换新",
                 "我会寄回原物，请退还费用", "退回收到的商品并返还付款"],
        "换货": ["原物寄回，换一件完好的回来", "退回这一件，给我补换同款新品",
                 "需要换新，不走退款", "把有问题的寄回换成新的",
                 "我想更换商品，款项不用退", "换同款新的，旧的可以寄回"],
    }
    for index, (value, phrases) in enumerate(types.items(), 1):
        add(f"collect_type_{index}", phrases, slot("postsale_type", value),
            context=state("postsale_type", order_id=f"ord_ft_expand_type_{index:02}"), label=f"type:{value}")
        # Identical wording, different state: start a flow only when idle.
        add(f"idle_type_{index}", phrases[:3], "start flow apply_postsale", label="route:apply_postsale")
    selections = {
        "退款": ["编号一", "我选第一项", "请选择一号方案", "就按第一个选项办理"],
        "退货": ["编号二", "我选第二项", "请选择二号方案", "就按第二个选项办理"],
        "换货": ["编号三", "我选第三项", "请选择三号方案", "就按第三个选项办理"],
    }
    for index, (value, phrases) in enumerate(selections.items(), 1):
        add(f"number_{index}", phrases, slot("postsale_type", value),
            context=state("postsale_type", order_id=f"ord_ft_expand_option_{index:02}"), label="type_number")

    no = ["我拒绝执行这一步", "没有授权，请停在确认页", "我还没有答应这项操作",
          "这一步我选择否", "请保留原状，我不确认", "我现在不同意执行"]
    yes = ["这项操作我同意执行", "已经核对，可以办理", "我明确确认这一步",
           "按当前页面的内容执行吧", "信息检查好了，我同意", "我确认按展示的信息操作"]
    unclear = ["这一步具体会做什么", "执行以后还能撤回吗"]
    confirmations = [
        ("cancel_order", "if_cancel_order", "是否确认取消当前订单？"),
        ("modify_order_receive_info", "set_receive_info", "是否确认按展示的信息更新收货信息？"),
        ("modify_order_receive_info", "if_modify_continue", "是否还要继续修改其他收货字段？"),
        ("apply_postsale", "postsale_type_confirmed", "当前选定的售后类型为退款，是否确认？"),
    ]
    for flow, requested, question in confirmations:
        context = state(requested, flow, order_id="ord_ft_expand_confirm_01")
        if requested == "postsale_type_confirmed":
            context["slots"]["postsale_type"] = "退款"
        context["history"] = [{"role": "assistant", "content": question}]
        for value, phrases in ((False, no), (True, yes)):
            add(f"confirm_{requested}_{value}", phrases, slot(requested, value),
                context=context, label=f"bool:{requested}:{value}")
        add(f"confirm_{requested}_unclear", unclear, "clarify", context=context,
            label=f"bool_unclear:{requested}")

    reason_context = state("postsale_reason", order_id="ord_ft_expand_reason_01", postsale_type="退款")
    add("hold_or_partial", [
        "只需要处理订单里的那一包，其余商品保留", "同单有三件，我只想退掉坏的那件",
        "我仅退一个数量，另外两个不办理", "这笔有多个商品，要先选定退哪件",
        "原因先不填写，我还需要核实", "先停在这里，等我确认再继续",
        "我想重新核对这笔订单，再讨论原因", "现在先别提交，等我把情况查清楚",
    ], "clarify", context=reason_context, label="no_early_submit")
    for index, reason in enumerate([
        "拉链已经断裂", "收到的玻璃杯有裂纹", "电源开关无法按动", "寄来的配件缺了一个",
        "外壳出现明显划痕", "衣服的缝线开了", "使用时一直发出异常响声", "实际尺寸与商品说明不符",
    ], 1):
        add(f"valid_reason_{index}", [reason], slot("postsale_reason", reason),
            context=reason_context, label="text:postsale_reason", priority="P1")

    transitions = [
        ("售后先放一放，切换到查询运输轨迹", "postsale_type", "apply_postsale", "query_shipping_order_logistics"),
        ("改办查询包裹位置这项业务", "postsale_reason", "apply_postsale", "query_shipping_order_logistics"),
        ("结束地址修改，转去看配送情况", "receiver_name", "modify_order_receive_info", "query_shipping_order_logistics"),
        ("换成订单物流查询，先不处理当前事项", "postsale_type", "apply_postsale", "query_shipping_order_logistics"),
        ("先退出售后办理，切到订单详情查询", "postsale_reason", "apply_postsale", "query_order_detail"),
        ("停止填写地址，改为查看订单明细", "receive_city", "modify_order_receive_info", "query_order_detail"),
        ("先不换地址了，改办取消订单", "receiver_name", "modify_order_receive_info", "cancel_order"),
        ("退款申请放下，换成取消未发货订单", "postsale_type", "apply_postsale", "cancel_order"),
    ]
    for index, (phrase, requested, flow, target) in enumerate(transitions, 1):
        add(f"switch_{index}", [phrase], f"change flow {target}", context=state(requested, flow), label="change_flow")
    for index, (phrase, requested, flow) in enumerate([
        ("结束本次售后办理，我不继续了", "postsale_reason", "apply_postsale"),
        ("撤回这次申请并关闭办理流程", "postsale_type", "apply_postsale"),
        ("售后申请我放弃了，请结束流程", "postsale_reason", "apply_postsale"),
        ("地址不用改了，关闭本次修改流程", "receiver_name", "modify_order_receive_info"),
        ("不改收货内容了，终止当前办理", "receive_city", "modify_order_receive_info"),
        ("结束当前的物流查询办理", "order_id", "query_shipping_order_logistics"),
    ], 1):
        add(f"stop_{index}", [phrase], "cancel flow", context=state(requested, flow), label="cancel_during_collect")

    text_values = {
        "order_id": ("apply_postsale", ["ord_ft_expand_order_01", "ord_ft_expand_order_02"]),
        "receiver_name": ("modify_order_receive_info", ["陈训练", "赵合成"]),
        "receive_province": ("modify_order_receive_info", ["四川省", "湖北省"]),
        "receive_city": ("modify_order_receive_info", ["成都市", "武汉市"]),
        "receive_district": ("modify_order_receive_info", ["武侯区", "洪山区"]),
        "receive_street_address": ("modify_order_receive_info", ["训练巷8号", "合成街16号"]),
        "postsale_reason": ("apply_postsale", ["内衬脱落", "型号与购买记录不一致"]),
    }
    for requested, (flow, values) in text_values.items():
        for index, value in enumerate(values, 1):
            add(f"text_{requested}_{index}", [value], slot(requested, value),
                context=state(requested, flow), label=f"text:{requested}", priority="P1")
    for family, phrases, answer in [
        ("help", ["请说明商城客服可办理的事项", "我想了解你提供哪些商城服务"], "help"),
        ("knowledge", ["能介绍下商品的售后保障规则吗", "商城有哪些品牌的冰箱"], "knowledge_answer"),
        ("outside", ["替我制作一段游戏代码", "帮我设计大学复习课程"], "cannot_handle"),
        ("handoff", ["请安排真人客服继续对接", "这个问题我希望人工接手"], "human_handoff"),
    ]:
        add(f"scope_{family}", phrases, answer, label=family)
    return rows

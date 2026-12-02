# -*- coding: utf-8 -*-
"""
订单相关Action

实现订单查询、修改收货信息、取消订单等功能。
适配wj_ai框架Action接口。
使用 order_query_scope 槽统一订单查询范围。
"""

import logging
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Dict, List, Optional

from wj_ai.agent.actions import Action, ActionResult

logger = logging.getLogger(__name__)


class ActionAskOrderId(Action):
    """
    统一的订单查询Action。
    根据 order_query_scope 槽的值决定查询范围：
    - before_completed_3_days: 进行中或3日内已完成的订单
    - before_delivered: 已签收之前的订单（可修改收货信息）
    - before_shipped: 待发货之前的订单（可取消）
    - shipped: 已发货的订单（查物流）
    - shipped_delivered: 已发货和已签收的订单（投诉物流）
    - after_delivered: 已签收后的订单（售后）
    """
    
    @property
    def name(self) -> str:
        return "action_ask_order_id"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import OrderInfo, OrderStatus
        from sqlalchemy.orm import joinedload
        from sqlalchemy import and_, or_
        
        result = ActionResult()
        user_id = tracker.get_slot("user_id") or "1001"
        query_scope = tracker.get_slot("order_query_scope")
        # 兼容升级前的模型和已持久化会话，新配置优先。
        if query_scope is None:
            legacy_scope = tracker.get_slot("goto")
            if isinstance(legacy_scope, str):
                query_scope = legacy_scope.removeprefix("action_ask_order_id_")
        
        try:
            with SessionLocal() as session:
                query_condition = self._get_query_condition(user_id, query_scope)
                
                order_infos = (
                    session.query(OrderInfo)
                    .join(OrderInfo.order_status_)
                    .options(
                        joinedload(OrderInfo.order_detail),
                        joinedload(OrderInfo.order_status_),
                    )
                    .filter(query_condition)
                    .order_by(OrderInfo.create_time.desc())
                    .all()
                )
                
                order_nums = len(order_infos)
                
                # 没有订单
                if order_nums == 0:
                    result.add_response("暂无订单")
                    tracker.set_slot("order_id", "false")
                    # 设置 action_listen_rejected 标记，打断流程
                    result.reject_action_listen = True
                    return result

                if query_scope == "after_delivered":
                    from .action_postsale import _postsale_rejection_reason

                    buttons = []
                    for order_info in order_infos:
                        title_parts = [f"[{order_info.order_status}]订单ID：{order_info.order_id}"]
                        title_parts.extend(
                            f"- {detail.sku_name} × {detail.sku_count}"
                            for detail in order_info.order_detail
                        )
                        reason = _postsale_rejection_reason(order_info)
                        buttons.append({
                            "title": "\n".join(title_parts),
                            "payload": f"/SetSlots(order_id={order_info.order_id})",
                            "disabled": reason is not None,
                            "description": reason or "",
                        })
                    has_available_order = any(not button["disabled"] for button in buttons)
                    message = (
                        "请选择要申请售后的订单："
                        if has_available_order else
                        "当前没有可申请售后的订单，原因见下方。您可以返回或查询已有售后进度。"
                    )
                    buttons.append({"title": "返回", "payload": "/SetSlots(order_id=false)"})
                    result.add_response(message, buttons=buttons)
                    return result
                
                # 只有一个订单
                if order_nums == 1:
                    order_info = order_infos[0]
                    message = [
                        "查找到一个订单",
                        f"[{order_info.order_status}]**订单ID**：{order_info.order_id}",
                    ]
                    for order_detail in order_info.order_detail:
                        message.append(f"- {order_detail.sku_name} × {order_detail.sku_count}")
                    
                    buttons = [
                        {
                            "title": "确认",
                            "payload": f"/SetSlots(order_id={order_info.order_id})",
                        },
                        {"title": "返回", "payload": "/SetSlots(order_id=false)"},
                    ]
                    result.add_response("\n".join(message), buttons=buttons)
                
                # 多个订单
                else:
                    buttons = []
                    for order_info in order_infos:
                        title_parts = [
                            f"[{order_info.order_status}]订单ID：{order_info.order_id}",
                        ]
                        for order_detail in order_info.order_detail:
                            title_parts.append(f"- {order_detail.sku_name} × {order_detail.sku_count}")
                        
                        buttons.append({
                            "title": "\n".join(title_parts),
                            "payload": f"/SetSlots(order_id={order_info.order_id})",
                        })
                    
                    buttons.append({"title": "返回", "payload": "/SetSlots(order_id=false)"})
                    result.add_response("请选择订单", buttons=buttons)
                    
        except Exception as e:
            logger.error(f"查询订单失败: {e}")
            result.add_response("查询订单时出错，请稍后重试。")
        
        return result
    
    def _get_query_condition(self, user_id: str, query_scope: Optional[str]):
        """根据订单查询范围构建筛选条件。"""
        from actions.db_table_class import OrderInfo, OrderStatus
        from sqlalchemy import and_, or_
        
        match query_scope:
            case "shipped":
                # 查询已发货的订单
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status == "已发货",
                )
            case "shipped_delivered":
                # 查询已发货和已签收的订单
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status.in_(["已发货", "已签收"]),
                )
            case "before_completed_3_days":
                # 查询进行中，或3日内已完成的订单
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status != "已取消",
                    or_(
                        OrderInfo.order_status != "已完成",
                        OrderInfo.complete_time > datetime.now() - timedelta(days=3),
                    ),
                )
            case "before_delivered":
                # 查询已签收之前状态的订单（可修改收货信息）
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status != "已取消",
                    OrderStatus.status_code <= 320,
                )
            case "before_shipped":
                # 查询已发货之前状态的订单（可取消）
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status != "已取消",
                    OrderStatus.status_code <= 310,
                )
            case "after_delivered":
                # 查询已签收、售后中、已完成的订单（售后）
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status != "已取消",
                    OrderStatus.status_code >= 330,
                )
            case _:
                # 默认：查询所有非取消订单
                return and_(
                    OrderInfo.user_id == user_id,
                    OrderInfo.order_status != "已取消",
                )


class ActionGetOrderDetail(Action):
    """获取订单详情"""
    
    @property
    def name(self) -> str:
        return "action_get_order_detail"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import OrderInfo, Postsale
        from sqlalchemy.orm import joinedload
        from sqlalchemy import and_, func
        
        result = ActionResult()
        order_id = tracker.get_slot("order_id")
        
        if not order_id or order_id == "false":
            result.add_response("未找到该订单，请检查订单号是否正确。")
            return result
        
        try:
            with SessionLocal() as session:
                order_info = (
                    session.query(OrderInfo)
                    .options(joinedload(OrderInfo.order_detail))
                    .options(joinedload(OrderInfo.logistics))
                    .options(joinedload(OrderInfo.receive))
                    .options(joinedload(OrderInfo.order_status_))
                    .filter_by(order_id=order_id, user_id=tracker.get_slot("user_id") or "1001")
                    .first()
                )
                
                if not order_info:
                    result.add_response("未找到该订单，请检查订单号是否正确。")
                    return result
                
                # 拼接订单信息
                message = [f"- [{order_info.order_status}]**订单ID**：{order_info.order_id}"]
                
                # 时间信息
                for k, v in {
                    "创建时间": order_info.create_time,
                    "支付时间": order_info.payment_time,
                    "签收时间": order_info.delivered_time,
                    "完成时间": order_info.complete_time,
                }.items():
                    if v:
                        message.append(f"  - {k}：{v}")
                
                # 订单明细
                message.append("- **订单明细**：")
                total_total_amount = Decimal("0.00")
                total_discount_amount = Decimal("0.00")
                total_final_amount = Decimal("0.00")
                items = []
                for order_detail in order_info.order_detail:
                    message.append(
                        f"  - {order_detail.sku_name} × {order_detail.sku_count} | "
                        f"{order_detail.total_amount}-{order_detail.discount_amount}={order_detail.final_amount}"
                    )
                    total_total_amount += order_detail.total_amount
                    total_discount_amount += order_detail.discount_amount or Decimal("0.00")
                    total_final_amount += order_detail.final_amount
                    items.append({
                        "name": order_detail.sku_name,
                        "quantity": order_detail.sku_count,
                        "total_amount": str(order_detail.total_amount),
                        "discount_amount": str(order_detail.discount_amount or Decimal("0.00")),
                        "paid_amount": str(order_detail.final_amount),
                    })
                message.append(
                    f"  - **合计**：{total_total_amount}-{total_discount_amount}={total_final_amount}"
                )
                
                # 收货信息
                message.extend([
                    "- **收货信息**：",
                    f"  - 收货人：{order_info.receive.receiver_name}",
                    f"  - 联系电话：{order_info.receive.receiver_phone}",
                    f"  - 收货地址：{order_info.receive.receive_province}"
                    f"{order_info.receive.receive_city}"
                    f"{order_info.receive.receive_district}"
                    f"{order_info.receive.receive_street_address}",
                ])
                
                # 最近物流信息
                logistics = order_info.logistics
                latest_tracking = ""
                if logistics:
                    latest = max(logistics, key=lambda item: item.create_time or datetime.min)
                    tracking_lines = (latest.logistics_tracking or "").splitlines()
                    latest_tracking = tracking_lines[-1] if tracking_lines else ""
                    if latest_tracking:
                        message.append("- **最近物流信息**：")
                        message.append(f"  - {latest_tracking}")
                
                # 保留文字供其它渠道使用；网页直接使用结构化字段，不依赖 NLG 文案解析。
                receive = order_info.receive
                order_card = {
                    "id": order_info.order_id,
                    "status": order_info.order_status,
                    "items": items,
                    "total_amount": str(total_total_amount),
                    "discount_amount": str(total_discount_amount),
                    "paid_amount": str(total_final_amount),
                    "recipient": {
                        "name": receive.receiver_name,
                        "phone": receive.receiver_phone,
                        "address": "".join(part or "" for part in (
                            receive.receive_province, receive.receive_city,
                            receive.receive_district, receive.receive_street_address,
                        )),
                    },
                    "times": {
                        key: value.isoformat(sep=" ") for key, value in {
                            "created": order_info.create_time,
                            "paid": order_info.payment_time,
                            "delivered": order_info.delivered_time,
                            "completed": order_info.complete_time,
                        }.items() if value
                    },
                    "logistics": latest_tracking,
                }
                result.add_response(
                    "\n".join(message), custom={"type": "order_detail", "order": order_card},
                    metadata={"rephrase": False},
                )
                
                # 检查是否有售后信息（status_code >= 400）
                if order_info.order_status_.status_code >= 400:
                    # 查询售后信息
                    order_detail_ids = [
                        order_detail.order_detail_id for order_detail in order_info.order_detail
                    ]
                    
                    # 子查询：每个订单详情的最新售后
                    subquery = (
                        session.query(
                            Postsale.order_detail_id,
                            func.max(Postsale.create_time).label("max_time"),
                        )
                        .filter(Postsale.order_detail_id.in_(order_detail_ids))
                        .group_by(Postsale.order_detail_id)
                        .subquery()
                    )
                    
                    postsales = (
                        session.query(Postsale)
                        .join(
                            subquery,
                            and_(
                                Postsale.order_detail_id == subquery.c.order_detail_id,
                                Postsale.create_time == subquery.c.max_time,
                            ),
                        )
                        .options(joinedload(Postsale.order_detail))
                        .options(joinedload(Postsale.logistics))
                        .all()
                    )
                    
                    if postsales:
                        for postsale in postsales:
                            ps_message = [
                                f"- [{postsale.postsale_status}]**售后ID**：{postsale.postsale_id}"
                            ]
                            ps_message.append("- **订单明细**：")
                            ps_message.append(
                                f"  -{postsale.order_detail.sku_name} × {postsale.order_detail.sku_count}"
                            )
                            ps_message.append(f"- **退款金额**：{postsale.refund_amount}")
                            
                            if postsale.logistics:
                                postsale.logistics = sorted(
                                    postsale.logistics, key=lambda x: x.create_time, reverse=True
                                )
                                ps_message.append("- **最近物流信息**：")
                                ps_message.append(
                                    f"  - {postsale.logistics[0].logistics_tracking.splitlines()[-1]}"
                                )
                            
                            result.add_response("\n".join(ps_message))
                
        except Exception as e:
            logger.error(f"获取订单详情失败: {e}")
            result.add_response("获取订单详情时出错，请稍后重试。")
        
        return result


class ActionAskReceiveId(Action):
    """
    展示收货地址列表，供选择操作。
    选项包括：现有收货地址、修改并新建收货信息、取消
    """
    
    @property
    def name(self) -> str:
        return "action_ask_receive_id"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import ReceiveInfo, OrderInfo
        
        result = ActionResult()
        user_id = tracker.get_slot("user_id") or "1001"
        order_id = tracker.get_slot("order_id")
        
        slots_to_set = []
        
        try:
            with SessionLocal() as session:
                # 获取用户所有收货信息
                receive_infos = session.query(ReceiveInfo).filter_by(user_id=user_id).all()
                
                # 获取当前订单的收货信息
                current_receive_info = None
                if order_id:
                    order_info = session.query(OrderInfo).filter_by(order_id=order_id, user_id=tracker.get_slot("user_id") or "1001").first()
                    if order_info:
                        current_receive_info = order_info.receive
                
                buttons = []
                
                # 遍历收货信息，生成按钮
                for receive_info in receive_infos:
                    buttons.append({
                        "title": f"收货人姓名：{receive_info.receiver_name} - "
                                 f"联系电话：{receive_info.receiver_phone} - "
                                 f"收货地址：{receive_info.receive_province}"
                                 f"{receive_info.receive_city}"
                                 f"{receive_info.receive_district}"
                                 f"{receive_info.receive_street_address}",
                        "payload": f"/SetSlots(receive_id={receive_info.receive_id})",
                    })
                
                # 添加"修改并新建收货信息"和"取消"按钮
                buttons.extend([
                    {
                        "title": "修改并新建收货信息",
                        "payload": "/SetSlots(receive_id=modify)",
                    },
                    {"title": "取消", "payload": "/SetSlots(receive_id=false)"},
                ])
                
                result.add_response("请选择现有的收货信息，或修改并新建收货信息", buttons=buttons)
                
                # 将当前订单的收货信息更新到对应的槽中
                if current_receive_info:
                    tracker.set_slot("receiver_name", current_receive_info.receiver_name)
                    tracker.set_slot("receiver_phone", current_receive_info.receiver_phone)
                    tracker.set_slot("receive_province", current_receive_info.receive_province)
                    tracker.set_slot("receive_city", current_receive_info.receive_city)
                    tracker.set_slot("receive_district", current_receive_info.receive_district)
                    tracker.set_slot("receive_street_address", current_receive_info.receive_street_address)
                    
        except Exception as e:
            logger.error(f"查询地址失败: {e}")
            result.add_response("查询地址时出错，请稍后重试。")
        
        return result


class ActionAskReceiveProvince(Action):
    """询问收货省份"""
    
    @property
    def name(self) -> str:
        return "action_ask_receive_province"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import Region
        
        result = ActionResult()
        
        try:
            with SessionLocal() as session:
                provinces = session.query(Region.province).distinct().all()
            
            buttons = [
                {
                    "title": province[0],
                    "payload": f"/SetSlots(receive_province={province[0]})",
                }
                for province in provinces
            ]
            
            result.add_response("请选择省份", buttons=buttons)
        except Exception as e:
            logger.error(f"查询省份失败: {e}")
            result.add_response("查询省份时出错，请稍后重试。")
        
        return result


class ActionAskReceiveCity(Action):
    """询问收货城市"""
    
    @property
    def name(self) -> str:
        return "action_ask_receive_city"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import Region
        
        result = ActionResult()
        receive_province = tracker.get_slot("receive_province")
        
        try:
            with SessionLocal() as session:
                cities = (
                    session.query(Region.city)
                    .filter(Region.province == receive_province)
                    .distinct()
                    .all()
                )
            
            buttons = [
                {"title": city[0], "payload": f"/SetSlots(receive_city={city[0]})"}
                for city in cities
            ]
            
            result.add_response("请选择城市", buttons=buttons)
        except Exception as e:
            logger.error(f"查询城市失败: {e}")
            result.add_response("查询城市时出错，请稍后重试。")
        
        return result


class ActionAskReceiveDistrict(Action):
    """询问收货区县"""
    
    @property
    def name(self) -> str:
        return "action_ask_receive_district"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import Region
        
        result = ActionResult()
        receive_city = tracker.get_slot("receive_city")
        
        try:
            with SessionLocal() as session:
                districts = (
                    session.query(Region.district)
                    .filter(Region.city == receive_city)
                    .distinct()
                    .all()
                )
            
            buttons = [
                {
                    "title": district[0],
                    "payload": f"/SetSlots(receive_district={district[0]})",
                }
                for district in districts
            ]
            
            result.add_response("请选择城区", buttons=buttons)
        except Exception as e:
            logger.error(f"查询区县失败: {e}")
            result.add_response("查询区县时出错，请稍后重试。")
        
        return result


class ActionAskSetReceiveInfo(Action):
    """
    设置收货信息。
    - 首次调用时展示收货信息并询问确认
    - 确认后执行修改入库
    """
    
    @property
    def name(self) -> str:
        return "action_ask_set_receive_info"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import OrderInfo, ReceiveInfo
        from uuid import uuid4
        
        result = ActionResult()
        receive_id = tracker.get_slot("receive_id")
        set_receive_info = tracker.get_slot("set_receive_info")
        
        # 根据收货id，获取收货信息
        #分支一:receive_id 是 "modify"/"modified" → "用户要新建/更新收货信息"
        if receive_id in ("modify", "modified"):
            # 从槽中获取收货信息
            receive_info = ReceiveInfo(
                receive_id="rec" + uuid4().hex[:16],
                user_id=tracker.get_slot("user_id") or "1001",
                receiver_name=tracker.get_slot("receiver_name"),
                receiver_phone=tracker.get_slot("receiver_phone"),
                receive_province=tracker.get_slot("receive_province"),
                receive_city=tracker.get_slot("receive_city"),
                receive_district=tracker.get_slot("receive_district"),
                receive_street_address=tracker.get_slot("receive_street_address"),
            )
        else:
            # 从数据库中查询对应收货信息
            try:
                with SessionLocal() as session:
                    receive_info = (
                        session.query(ReceiveInfo).filter_by(receive_id=receive_id, user_id=tracker.get_slot("user_id") or "1001").first()
                    )
                    if not receive_info:
                        result.add_response("未找到收货信息，请重新选择。")
                        return result
            except Exception as e:
                logger.error(f"查询收货信息失败: {e}")
                result.add_response("查询收货信息时出错，请稍后重试。")
                return result
        
        # 如果确认修改，执行修改
        if set_receive_info:
            order_id = tracker.get_slot("order_id")
            try:
                with SessionLocal() as session:
                    order_info = (
                        session.query(OrderInfo).filter_by(order_id=order_id, user_id=tracker.get_slot("user_id") or "1001").first()
                    )
                    
                    if not order_info:
                        result.add_response("未找到订单，请重新操作。")
                        return result
                    
                    # 如果是新建收货信息
                    if receive_id in ("modify", "modified"):
                        # 检查收货信息是否已存在
                        old_receive_info = (
                            session.query(ReceiveInfo)
                            .filter(
                                ReceiveInfo.user_id == receive_info.user_id,
                                ReceiveInfo.receiver_name == receive_info.receiver_name,
                                ReceiveInfo.receiver_phone == receive_info.receiver_phone,
                                ReceiveInfo.receive_province == receive_info.receive_province,
                                ReceiveInfo.receive_city == receive_info.receive_city,
                                ReceiveInfo.receive_district == receive_info.receive_district,
                                ReceiveInfo.receive_street_address == receive_info.receive_street_address,
                            )
                            .first()
                        )
                        
                        if old_receive_info:
                            receive_info = old_receive_info
                            result.add_response("此收货信息已存在，将不再重复添加")
                        else:
                            session.add(receive_info)
                            session.flush()
                    
                    # 提交后 ORM 对象会过期；先保存会话外需要使用的普通值。
                    updated_receive_id = receive_info.receive_id
                    order_info.receive_id = updated_receive_id
                    session.commit()

            except Exception as e:
                logger.error(f"修改收货信息失败: {e}")
                result.add_response("修改失败，请稍后重试。")
                return result

            logger.info("订单 %s 收货信息更新为: %s", order_id, updated_receive_id)
            result.add_response("订单收货信息已修改")
        else:
            # 初次执行，展示收货信息，询问是否确认修改
            message = [
                f"- 收货人姓名：{receive_info.receiver_name}",
                f"- 联系电话：{receive_info.receiver_phone}",
                f"- 收货省份：{receive_info.receive_province}",
                f"- 收货城市：{receive_info.receive_city}",
                f"- 收货城区：{receive_info.receive_district}",
                f"- 收货地址：{receive_info.receive_street_address}",
            ]
            result.add_response("\n".join(message))
            
            # 发送确认按钮
            result.add_response(
                "是否确认修改？",
                buttons=[
                    {"title": "确认", "payload": "/SetSlots(set_receive_info=true)"},
                    {"title": "取消", "payload": "/SetSlots(set_receive_info=false)"},
                ],
            )
        
        return result


class ActionCancelOrder(Action):
    """取消订单"""
    
    @property
    def name(self) -> str:
        return "action_cancel_order"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import OrderInfo
        
        result = ActionResult()
        order_id = tracker.get_slot("order_id")
        
        if not order_id:
            result.add_response("订单信息丢失，请重新操作。")
            return result
        
        try:
            with SessionLocal() as session:
                order_query = session.query(OrderInfo).filter_by(
                    order_id=order_id,
                    user_id=tracker.get_slot("user_id") or "1001",
                )
                order_info = order_query.first()
                
                if not order_info:
                    result.add_response("未找到该订单，请检查订单号是否正确。")
                    return result
                
                # 确认时重新核验状态，选单后订单可能已经发货。
                old_order_status = order_info.order_status
                if old_order_status not in ("待支付", "待发货"):
                    result.add_response(f"订单当前状态为{old_order_status}，无法取消。")
                    return result
                
                # 将状态校验放入更新条件，防止读取后、写入前状态再次变化。
                updated_count = order_query.filter(
                    OrderInfo.order_status == old_order_status,
                ).update({
                    OrderInfo.order_status: "已取消",
                    OrderInfo.complete_time: datetime.now(),
                }, synchronize_session=False)
                if updated_count != 1:
                    session.rollback()
                    result.add_response("订单状态已变化，无法取消，请重新查询订单。")
                    return result
                session.commit()
            
            # 生成回复消息
            message = "订单已取消"
            # 如果订单状态为待发货，则添加退款金额提示
            if old_order_status == "待发货":
                message += "，退款金额将在24小时内返还您的账户"
            
            result.add_response(message)
            logger.info(f"订单 {order_id} 已取消，原状态: {old_order_status}")
            
        except Exception as e:
            logger.error(f"取消订单失败: {e}")
            result.add_response("取消失败，请稍后重试。")
        
        return result

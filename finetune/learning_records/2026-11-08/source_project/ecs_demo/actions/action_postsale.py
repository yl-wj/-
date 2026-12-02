# -*- coding: utf-8 -*-
"""
售后相关Action

实现退换货申请功能。
适配wj_ai框架Action接口。
"""

import logging
from typing import Any, Optional
from datetime import datetime
from uuid import uuid4

from wj_ai.agent.actions import Action, ActionResult

logger = logging.getLogger(__name__)


def _is_explicit_postsale_type_choice(text: str, postsale_type: str) -> bool:
    """按钮、编号和明确类型名称可直接选择；口语推断需再次确认。"""
    choices = {
        "退款": ("1", "退款", "仅退款"),
        "退货": ("2", "退货", "退货退款", "退货并退款"),
        "换货": ("3", "换货"),
    }
    text = text.strip().rstrip("。.!！")
    if text == f"/SetSlots(postsale_type={postsale_type})":
        return True
    for prefix in ("我想申请", "我要申请", "我选择", "我要", "我想", "申请", "选择", "选"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text in choices.get(postsale_type, ())


class ActionCheckPostsaleTypeConfirmation(Action):
    """仅对用户直接选择的类型跳过确认，语义推断的类型先等待确认。"""

    @property
    def name(self) -> str:
        return "action_check_postsale_type_confirmation"

    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        message = tracker.latest_message
        explicit = _is_explicit_postsale_type_choice(
            message.text if message else "", tracker.get_slot("postsale_type"),
        )
        tracker.set_slot("postsale_type_confirmed", True if explicit else None)
        return ActionResult()


class ActionAskPostsaleTypeConfirmed(Action):
    """说明推断出的售后类型及其含义，再由用户确认。"""

    @property
    def name(self) -> str:
        return "action_ask_postsale_type_confirmed"

    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        postsale_type = tracker.get_slot("postsale_type")
        descriptions = {
            "退款": "仅退款，不退回商品",
            "退货": "退货退款，退回商品后退款",
            "换货": "退回原商品并更换商品",
        }
        result = ActionResult()
        result.add_response(
            f"根据您的描述，我理解您想申请“{postsale_type}”，即{descriptions[postsale_type]}。"
            f"请确认是否选择“{postsale_type}”？",
            buttons=[
                {"title": f"确认，选择{postsale_type}",
                 "payload": "/SetSlots(postsale_type_confirmed=true)"},
                {"title": "不是，重新选择",
                 "payload": "/SetSlots(postsale_type_confirmed=false)"},
            ],
            metadata={"rephrase": False},
        )
        return result


def _postsale_rejection_reason(order_info: Any) -> Optional[str]:
    """资格检查和最终提交使用相同的状态、期限规则。"""
    if order_info.order_status == "售后中":
        return "该订单已有进行中的售后申请，请勿重复申请，可查询售后进度。"

    if order_info.order_status_.status_code < 330:
        return "抱歉，该订单当前状态不支持售后申请。需要订单已签收后才能申请售后。"

    check_time = order_info.delivered_time or order_info.create_time
    if check_time and (datetime.now() - check_time).days > 7:
        return "抱歉，该订单已超过7天售后期限。"

    return None


class ActionAskOrderIdAfterDelivered(Action):
    """查询已签收的订单，用于售后申请"""
    
    @property
    def name(self) -> str:
        return "action_ask_order_id_after_delivered"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import OrderInfo, OrderStatus
        from sqlalchemy.orm import joinedload
        
        result = ActionResult()
        user_id = tracker.get_slot("user_id") or "1001"
        
        try:
            with SessionLocal() as session:
                # 查询已签收、售后中、已完成的订单
                order_infos = (
                    session.query(OrderInfo)
                    .join(OrderInfo.order_status_)
                    .options(joinedload(OrderInfo.order_detail))
                    .filter(
                        OrderInfo.user_id == user_id,
                        OrderInfo.order_status != "已取消",
                        OrderStatus.status_code >= 330  # 已签收及之后
                    )
                    .order_by(OrderInfo.create_time.desc())
                    .all()
                )
                
                if not order_infos:
                    result.add_response("您没有可申请售后的订单。")
                    tracker.set_slot("order_id", "NO_ORDER")
                    return result
                
                msg = "请选择要申请售后的订单："
                buttons = []
                
                for i, order in enumerate(order_infos, 1):
                    sku_info = []
                    for detail in order.order_detail:
                        sku_info.append(f"{detail.sku_name}×{detail.sku_count}")
                    sku_str = ", ".join(sku_info[:2])
                    
                    # 添加按钮
                    buttons.append({
                        "title": f"{order.order_id[:12]}... ({sku_str[:15]})",
                        "payload": f"/SetSlots(order_id={order.order_id})"
                    })
                
                result.add_response(msg, buttons=buttons)
        except Exception as e:
            logger.error(f"查询订单失败: {e}")
            result.add_response("查询订单时出错，请稍后重试。")
        
        return result


class ActionCheckPostsaleEligible(Action):
    """检查订单是否支持售后"""
    
    @property
    def name(self) -> str:
        return "action_check_postsale_eligible"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import OrderInfo, OrderStatus
        from sqlalchemy.orm import joinedload
        
        result = ActionResult()
        # 默认不通过，只有全部检查成功才允许 Flow 收集类型和原因。
        tracker.set_slot("postsale_eligible", False)
        order_id = tracker.get_slot("order_id")
        
        if not order_id or order_id == "false":
            result.add_response("请先选择要申请售后的订单。")
            return result
        
        try:
            with SessionLocal() as session:
                order_info = (
                    session.query(OrderInfo)
                    .join(OrderInfo.order_status_)
                    .options(joinedload(OrderInfo.order_detail))
                    # join 之后 filter_by 会解析到 OrderStatus 上，
                    # 这里必须显式写 OrderInfo.order_id（SQLAlchemy 2.x）
                    .filter(OrderInfo.order_id == order_id, OrderInfo.user_id == (tracker.get_slot("user_id") or "1001"))
                    .first()
                )
                
                if not order_info:
                    result.add_response("未找到该订单。")
                    tracker.set_slot("order_id", "NO_ORDER")
                    return result
                
                rejection_reason = _postsale_rejection_reason(order_info)
                if rejection_reason:
                    result.add_response(rejection_reason)
                    return result
                
                # 售后类型由后续 collect_type 步骤统一询问。
                tracker.set_slot("postsale_eligible", True)
                result.add_response(f"订单 {order_id} 符合售后条件。")
        except Exception as e:
            logger.error(f"检查售后资格失败: {e}")
            result.add_response("检查售后资格时出错，请稍后重试。")
        
        return result

#根据orderid查询商品信息，信息里面包含商品的类别，再根据商品类别查询适用的售后原因
class ActionAskPostsaleReason(Action):
    """询问售后原因"""
    
    @property
    def name(self) -> str:
        return "action_ask_postsale_reason"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import PostsaleReason, OrderInfo, OrderDetail, SkuInfo
        from sqlalchemy import or_
        from sqlalchemy.orm import joinedload
        
        result = ActionResult()
        order_id = tracker.get_slot("order_id")
        
        try:
            with SessionLocal() as session:
                # 获取订单中商品的类别
                order_info = (
                    session.query(OrderInfo)
                    .options(joinedload(OrderInfo.order_detail))
                    .filter_by(order_id=order_id, user_id=tracker.get_slot("user_id") or "1001")
                    .first()
                )
                
                if not order_info or not order_info.order_detail:
                    result.add_response("请输入售后原因：")
                    return result
                
                # 获取商品类别
                sku_ids = [detail.sku_id for detail in order_info.order_detail]
                sku_infos = session.query(SkuInfo).filter(SkuInfo.sku_id.in_(sku_ids)).all()
                categories = list(set(sku.sku_category for sku in sku_infos))
                
                # 查询适用的售后原因
                reasons = (
                    session.query(PostsaleReason)
                    .filter(
                        or_(
                            PostsaleReason.product_category.in_(categories),
                            PostsaleReason.product_category.is_(None)
                        )
                    )
                    .all()
                )
                
                if reasons:
                    msg = "请选择售后原因：\n"
                    for i, reason in enumerate(reasons, 1):
                        msg += f"{i}. {reason.postsale_reason}\n"
                    msg += f"{len(reasons)+1}. 其他原因\n"
                    result.add_response(msg)
                else:
                    result.add_response("请输入售后原因：")
                    
        except Exception as e:
            logger.error(f"获取售后原因失败: {e}")
            result.add_response("请输入售后原因：")
        
        return result


class ActionApplyPostsale(Action):
    """提交售后申请"""
    
    @property
    def name(self) -> str:
        return "action_apply_postsale"
    
    async def run(
        self,
        tracker: Any,
        domain: Optional[Any] = None,
        **kwargs: Any,
    ) -> ActionResult:
        from actions.db import SessionLocal
        from actions.db_table_class import Postsale, OrderInfo, PostsaleStatus
        from sqlalchemy.orm import joinedload
        
        result = ActionResult()
        order_id = tracker.get_slot("order_id")
        postsale_type = tracker.get_slot("postsale_type")  # 退款/退货/换货
        postsale_reason = tracker.get_slot("postsale_reason")
        user_id = tracker.get_slot("user_id") or "1001"
        
        if not all([order_id, postsale_type, postsale_reason]):
            result.add_response("售后信息不完整，请重新申请。")
            return result

        # 旧会话中的原始编号或其他非法值，不能默认作为退款提交。
        status_map = {
            "退款": "退款待审核",
            "退货": "退货待审核",
            "换货": "换货待审核",
        }
        if not isinstance(postsale_type, str) or postsale_type not in status_map:
            result.add_response("售后类型无效，请重新选择退款、退货或换货。")
            return result
        
        try:
            with SessionLocal() as session:
                # 获取订单信息
                order_info = (
                    session.query(OrderInfo)
                    .options(
                        joinedload(OrderInfo.order_detail),
                        joinedload(OrderInfo.order_status_),
                    )
                    .filter_by(order_id=order_id, user_id=tracker.get_slot("user_id") or "1001")
                    .first()
                )
                
                if not order_info:
                    result.add_response("未找到该订单。")
                    return result

                # 旧会话、过期按钮以及填写过程中变化的条件不能绕过校验。
                rejection_reason = _postsale_rejection_reason(order_info)
                if rejection_reason:
                    tracker.set_slot("postsale_eligible", False)
                    result.add_response(rejection_reason)
                    return result
                
                # 确定初始售后状态
                initial_status = status_map[postsale_type]
                
                # 为每个订单明细创建售后记录
                created_postsales = []
                for detail in order_info.order_detail:
                    postsale = Postsale(
                        postsale_id="pts" + uuid4().hex[:16],
                        create_time=datetime.now(),
                        order_detail_id=detail.order_detail_id,
                        postsale_reason=postsale_reason,
                        postsale_status=initial_status,
                        receive_id=order_info.receive_id,
                        refund_amount=detail.final_amount if postsale_type != "换货" else None,
                        postsale_type=postsale_type,
                    )
                    session.add(postsale)
                    created_postsales.append(postsale)
                
                # 更新订单状态为售后中
                order_info.order_status = "售后中"
                
                session.commit()
                
                logger.info(f"售后申请已创建: 订单{order_id}, 类型{postsale_type}, 数量{len(created_postsales)}")
            
            type_text = {"退款": "退款", "退货": "退货退款", "换货": "换货"}[postsale_type]
            result.add_response(
                f"您的{type_text}申请已提交！\n\n"
                f"- 订单号: {order_id}\n"
                f"- 申请类型: {postsale_type}\n"
                f"- 申请原因: {postsale_reason}\n\n"
                f"我们会在1-3个工作日内处理，请耐心等待。"
            )
        except Exception as e:
            logger.error(f"提交售后申请失败: {e}")
            result.add_response("提交申请时出错，请稍后重试。")
        
        return result

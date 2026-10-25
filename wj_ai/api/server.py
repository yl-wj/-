# -*- coding: utf-8 -*-
"""
FastAPI应用服务器

提供对话系统的Web服务接口，包括：
- REST API端点
- WebSocket实时通信
- 健康检查
- CORS支持
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from wj_ai.api.auth import AuthService, COOKIE_NAME, create_auth_router

from wj_ai.shared.constants import (
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
)
from wj_ai.channels.base_channel import UserMessage

if TYPE_CHECKING:
    from wj_ai.agent.agent import Agent

logger = logging.getLogger(__name__)


# Pydantic模型定义
class MessageRequest(BaseModel):
    """消息请求模型。"""
    sender: str = "user"
    message: str
    metadata: Optional[Dict[str, Any]] = None


class MessageResponse(BaseModel):
    """消息响应模型。"""
    recipient_id: str
    text: Optional[str] = None
    buttons: Optional[List[Dict[str, Any]]] = None
    image: Optional[str] = None
    custom: Optional[Dict[str, Any]] = None


class SessionInfo(BaseModel):
    """会话信息模型。"""
    session_id: str
    slots: Dict[str, Any]
    latest_message: Optional[Dict[str, Any]] = None
    events_count: int


class HealthResponse(BaseModel):
    """健康检查响应。"""
    status: str
    version: str
    agent_ready: bool


class WJServer:
    """FastAPI应用服务器。
    
    管理Agent实例和Web服务。
    """
    
    def __init__(
        self,
        agent: Optional[Agent] = None,
        cors_origins: Optional[List[str]] = None,
        enable_inspect: bool = True,
        auth_service: Optional[AuthService] = None,
    ):
        """初始化服务器。
        
        Args:
            agent: Agent实例
            cors_origins: CORS允许的源列表
            enable_inspect: 是否启用调试页面
        """
        self.agent = agent
        self.cors_origins = cors_origins or ["*"]
        self.enable_inspect = enable_inspect
        self.auth_service = auth_service or AuthService.from_demo()
        
        # WebSocket连接管理
        self._ws_connections: Dict[str, List[WebSocket]] = {}
        
        # 创建FastAPI应用
        self.app = self._create_app()
    
    def _create_app(self) -> FastAPI:
        """创建FastAPI应用。"""
        app = FastAPI(
            title="WJ AI",
            description="教学版对话系统API",
            version="0.1.0",
            docs_url="/docs",
            redoc_url="/redoc",
        )
        
        # 添加CORS中间件
        app.add_middleware(
            CORSMiddleware,
            allow_origins=self.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        @app.middleware('http')
        async def authenticate(request: Request, call_next):
            if request.method == 'OPTIONS':
                return await call_next(request)
            protected = request.url.path.startswith('/api/') and request.url.path not in {
                '/api/auth/login', '/api/auth/register',
            }
            if protected or request.url.path == '/inspect':
                try:
                    request.state.identity = await run_in_threadpool(
                        self.auth_service.identity, request.cookies.get(COOKIE_NAME),
                    )
                except HTTPException as exc:
                    if request.url.path == '/inspect' and exc.status_code == 401:
                        return RedirectResponse('/login', status_code=303)
                    return JSONResponse({'detail': exc.detail}, status_code=exc.status_code)
            response = await call_next(request)
            if protected or request.url.path in {'/inspect', '/login', '/api/auth/login', '/api/auth/register'}:
                response.headers['Cache-Control'] = 'no-store'
            return response

        app.include_router(create_auth_router(self.auth_service))

        # 注册路由
        self._register_routes(app)

        @app.on_event("shutdown")
        async def shutdown_event() -> None:
            """服务关闭前刷新待写会话并关闭存储连接。"""
            if self.agent is not None:
                await self.agent.close()
        
        return app
    
    def _register_routes(self, app: FastAPI) -> None:
        """注册API路由。"""
        
        @app.get("/", response_model=HealthResponse)
        async def root():
            """根路径健康检查。"""
            from wj_ai import __version__
            return {
                "status": "ok",
                "version": __version__,
                "agent_ready": self.agent is not None,
            }
        
        @app.get("/health", response_model=HealthResponse)
        async def health_check():
            """健康检查端点。"""
            from wj_ai import __version__
            return {
                "status": "ok",
                "version": __version__,
                "agent_ready": self.agent is not None,
            }
        
        @app.get('/login', response_class=HTMLResponse)
        async def login_page():
            return (Path(__file__).parent / 'templates' / 'login.html').read_text(encoding='utf-8')

        @app.post("/api/messages", response_model=List[MessageResponse])
        async def send_message(request: MessageRequest, http_request: Request):
            """发送消息到对话系统。
            
            Args:
                request: 消息请求
                
            Returns:
                Bot响应列表
            """
            if not self.agent:
                raise HTTPException(status_code=503, detail="Agent not ready")
            
            try:
                identity = http_request.state.identity
                tracker_id = identity.tracker_id(request.sender)
                # 创建用户消息
                user_message = UserMessage(
                    text=request.message,
                    sender_id=tracker_id,
                    input_channel="rest",
                    metadata={**(request.metadata or {}), '_auth': identity.as_dict()},
                )
                
                # 处理消息
                response = await self.agent.handle_message(
                    message=user_message.text,
                    sender_id=user_message.sender_id,
                    metadata=user_message.metadata,
                )
                
                # 转换响应格式 - response 是 MessageResponse 对象
                result = []
                for msg in response.messages:
                    result.append({
                        "recipient_id": request.sender,
                        "text": msg.get("text"),
                        "buttons": msg.get("buttons"),
                        "image": msg.get("image"),
                        "custom": msg.get("custom"),
                    })
                
                # 广播到WebSocket连接
                await self._broadcast_to_session(
                    tracker_id,
                    {"type": "bot_response", "data": result},
                )
                
                return result
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error processing message: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.get("/api/sessions/{session_id}", response_model=SessionInfo)
        async def get_session(session_id: str, request: Request):
            """获取会话状态。
            
            Args:
                session_id: 会话ID
                
            Returns:
                会话信息
            """
            if not self.agent:
                raise HTTPException(status_code=503, detail="Agent not ready")
            
            try:
                tracker = await self.agent.get_tracker(request.state.identity.tracker_id(session_id))
                if not tracker:
                    raise HTTPException(status_code=404, detail="Session not found")
                
                return {
                    "session_id": session_id,
                    "slots": tracker.get_all_slots(),
                    "latest_message": tracker.latest_message.to_dict() if tracker.latest_message else None,
                    "events_count": len(tracker.dialogue_turns),
                }
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error getting session: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.post("/api/sessions/{session_id}/reset")
        async def reset_session(session_id: str, request: Request):
            """重置会话。
            
            Args:
                session_id: 会话ID
                
            Returns:
                重置结果
            """
            if not self.agent:
                raise HTTPException(status_code=503, detail="Agent not ready")
            
            try:
                await self.agent.reset_tracker(request.state.identity.tracker_id(session_id), user_id=request.state.identity.effective_user_id)
                return {"status": "ok", "message": f"Session {session_id} reset"}
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error resetting session: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.get("/api/domain")
        async def get_domain():
            """获取domain配置。"""
            if not self.agent:
                raise HTTPException(status_code=503, detail="Agent not ready")
            
            return self.agent.domain.to_dict()
        
        @app.get("/api/flows")
        async def get_flows():
            """获取所有Flow定义。"""
            if not self.agent:
                raise HTTPException(status_code=503, detail="Agent not ready")
            
            flows_data = []
            if self.agent.flows:
                for flow in self.agent.flows.flows:  # flows 是列表
                    steps_data = []
                    for step in flow.steps:
                        step_dict = {
                            "id": step.id,
                            "action": step.action,
                            "next": step.next,
                            "collect": step.collect,
                            "condition": step.condition,
                            "then": step.then,
                            "else": step.else_,
                            "link": step.flow_id,
                            # "set_slots": step.set_slots if hasattr(step, 'set_slots') else None,
                            "set_slots": step.as_dict().get("set_slots"),
                            "step_type": step.step_type.value if hasattr(step.step_type, 'value') else str(step.step_type),
                        }
                        steps_data.append(step_dict)
                    
                    flows_data.append({
                        "id": flow.id,
                        "name": flow.name,
                        "description": flow.description,
                        "steps": steps_data,
                    })
            
            return flows_data
        
        @app.get("/api/tracker/{session_id}/full")
        async def get_full_tracker(session_id: str, request: Request):
            """获取完整的Tracker状态。
            
            包括：slots, events, flow_stack, messages 等。
            """
            if not self.agent:
                raise HTTPException(status_code=503, detail="Agent not ready")
            
            try:
                tracker = await self.agent.get_tracker(request.state.identity.tracker_id(session_id))
                if not tracker:
                    raise HTTPException(status_code=404, detail="Session not found")
                
                # 构建完整的 tracker 状态
                events = []
                for turn in tracker.dialogue_turns:
                    if turn.user_message:
                        events.append({
                            "event": "user",
                            "text": turn.user_message.text,
                            "timestamp": turn.user_message.timestamp,
                        })
                    for bot_msg in turn.bot_messages:
                        events.append({
                            "event": "bot",
                            "text": bot_msg.text,
                            "buttons": bot_msg.data.get("buttons", []),
                            "custom": bot_msg.data.get("custom"),
                            "image": bot_msg.data.get("image"),
                            "timestamp": getattr(bot_msg, 'timestamp', None),
                        })
                
                # Flow 历史
                flow_stack = []
                for frame in tracker.dialogue_stack.frames:
                    from wj_ai.dialogue_understanding.stack.stack_frame import FlowStackFrame
                    if isinstance(frame, FlowStackFrame):
                        flow_stack.append({
                            "flow_id": frame.flow_id,
                            "step_id": frame.step_id,
                            "frame_id": frame.frame_id,
                        })
                
                # Flow 执行历史（包括已完成的）
                flow_history = []
                for hist in tracker.flow_history:
                    flow_history.append({
                        "flow_id": hist.get("flow_name", ""),
                        "started_at": hist.get("started_at", ""),
                        "ended_at": hist.get("ended_at"),
                        "completed": hist.get("completed", False),
                    })
                
                return {
                    "sender_id": session_id,
                    "slots": tracker.get_all_slots(),
                    "events": events,
                    "flow_stack": flow_stack,
                    "flow_history": flow_history,
                    "active_flow": tracker.active_flow,
                    "latest_action": tracker.latest_action_name,
                    "latest_message": {
                        "text": tracker.latest_message.text if tracker.latest_message else None,
                        "timestamp": tracker.latest_message.timestamp if tracker.latest_message else None,
                    } if tracker.latest_message else None,
                }
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error getting full tracker: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.websocket("/api/stream")
        async def websocket_endpoint(websocket: WebSocket):
            """WebSocket实时消息流。
            
            支持的消息类型：
            - connect: 连接并指定session_id
            - message: 发送消息
            - ping: 心跳
            """
            try:
                identity = await run_in_threadpool(self.auth_service.identity, websocket.cookies.get(COOKIE_NAME))
            except HTTPException:
                await websocket.close(code=4401)
                return
            await websocket.accept()
            session_id = None
            tracker_id = None
            connection_identity = (identity.account_id, identity.effective_user_id)
            
            try:
                while True:
                    data = await websocket.receive_json()
                    try:
                        identity = await run_in_threadpool(self.auth_service.identity, websocket.cookies.get(COOKIE_NAME))
                    except HTTPException:
                        await websocket.close(code=4401)
                        break
                    if connection_identity != (identity.account_id, identity.effective_user_id):
                        await websocket.close(code=4401)
                        break
                    msg_type = data.get("type", "message")
                    
                    if msg_type == "connect":
                        if tracker_id:
                            self._remove_ws_connection(tracker_id, websocket)
                        session_id = data.get("session_id", "default")
                        tracker_id = identity.tracker_id(session_id)
                        self._add_ws_connection(tracker_id, websocket)
                        await websocket.send_json({
                            "type": "connected",
                            "session_id": session_id,
                        })
                    
                    elif msg_type == "message":
                        if not self.agent:
                            await websocket.send_json({
                                "type": "error",
                                "message": "Agent not ready",
                            })
                            continue
                        
                        text = data.get("message", data.get("text", ""))
                        if not tracker_id:
                            await websocket.send_json({'type': 'error', 'message': '请先连接会话'})
                            continue
                        
                        try:
                            response = await self.agent.handle_message(
                                message=text,
                                sender_id=tracker_id,
                                metadata={'_auth': identity.as_dict()},
                            )
                            
                            # response 是 MessageResponse 对象，需要取出 messages 列表
                            await websocket.send_json({
                                "type": "bot_response",
                                "data": response.messages,
                            })
                            
                        except Exception as e:
                            await websocket.send_json({
                                "type": "error",
                                "message": str(e),
                            })
                    
                    elif msg_type == "ping":
                        await websocket.send_json({"type": "pong"})
                        
            except WebSocketDisconnect:
                pass
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
            finally:
                if tracker_id:
                    self._remove_ws_connection(tracker_id, websocket)
        
        # 调试页面
        if self.enable_inspect:
            @app.get("/inspect", response_class=HTMLResponse)
            async def inspect_page(request: Request):
                """调试页面。"""
                return self._get_inspect_html(request.state.identity.as_dict())
    
    def _add_ws_connection(self, session_id: str, ws: WebSocket) -> None:
        """添加WebSocket连接。"""
        if session_id not in self._ws_connections:
            self._ws_connections[session_id] = []
        self._ws_connections[session_id].append(ws)
    
    def _remove_ws_connection(self, session_id: str, ws: WebSocket) -> None:
        """移除WebSocket连接。"""
        if session_id in self._ws_connections:
            if ws in self._ws_connections[session_id]:
                self._ws_connections[session_id].remove(ws)
            if not self._ws_connections[session_id]:
                del self._ws_connections[session_id]
    
    async def _broadcast_to_session(
        self,
        session_id: str,
        message: Dict[str, Any],
    ) -> None:
        """广播消息到会话的所有连接。"""
        if session_id not in self._ws_connections:
            return
        
        disconnected = []
        for ws in self._ws_connections[session_id]:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.append(ws)
        
        # 清理断开的连接
        for ws in disconnected:
            self._remove_ws_connection(session_id, ws)
    
    def _get_inspect_html(self, identity: Optional[Dict[str, Any]] = None) -> str:
        """获取调试页面HTML。"""
        import os
        template_path = os.path.join(
            os.path.dirname(__file__), "templates", "inspect.html"
        )
        with open(template_path, "r", encoding="utf-8") as f:
            return f.read().replace('__AUTH_IDENTITY__', json.dumps(identity or {}, ensure_ascii=False).replace('<', '\\u003c'))
    
    def set_agent(self, agent: Agent) -> None:
        """设置Agent实例。"""
        self.agent = agent
    
    def run(
        self,
        host: str = DEFAULT_SERVER_HOST,
        port: int = DEFAULT_SERVER_PORT,
    ) -> None:
        """运行服务器。
        
        Args:
            host: 监听地址
            port: 监听端口
        """
        import uvicorn
        
        logger.info(f"Starting server on {host}:{port}")
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level="info",
        )


def create_app(
    agent: Optional[Agent] = None,
    cors_origins: Optional[List[str]] = None,
    enable_inspect: bool = True,
) -> FastAPI:
    """创建FastAPI应用。
    
    工厂函数，便于在不同场景下创建应用。
    
    Args:
        agent: Agent实例
        cors_origins: CORS允许的源列表
        enable_inspect: 是否启用调试页面
        
    Returns:
        FastAPI应用实例
    """
    server = WJServer(
        agent=agent,
        cors_origins=cors_origins,
        enable_inspect=enable_inspect,
    )
    return server.app


# 导出
__all__ = [
    "WJServer",
    "create_app",
    "MessageRequest",
    "MessageResponse",
    "SessionInfo",
    "HealthResponse",
]

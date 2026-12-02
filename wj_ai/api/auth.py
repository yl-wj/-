"""数据库账号、登录会话和业务用户绑定。密码按本项目要求使用明文。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import re
import secrets
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from starlette.concurrency import run_in_threadpool

try:
    from ecs_demo.actions.db_table_class import UserAccount, UserInfo, UserLoginSession
except ModuleNotFoundError as exc:
    if exc.name != 'ecs_demo':
        raise
    # 从 ecs_demo 目录运行 wj inspect / init_db.py 时使用项目内的 actions 包。
    from actions.db_table_class import UserAccount, UserInfo, UserLoginSession

COOKIE_NAME = 'wj_session'
SESSION_SECONDS = 7 * 24 * 60 * 60


class Credentials(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)

    @field_validator('username')
    @classmethod
    def normalize_username(cls, value: str) -> str:
        value = value.strip().lower()
        if not re.fullmatch(r'[a-z0-9_.-]{1,50}', value):
            raise ValueError('账号只能包含英文字母、数字、下划线、点和短横线')
        return value


class Registration(Credentials):
    user_name: str = Field(default='', max_length=50)
    phone: str = Field(default='', max_length=20)
    email: str = Field(default='', max_length=100)


class AccountUpdate(Credentials):
    # 管理员编辑时，空密码表示保留原密码。
    password: str = Field(default='', max_length=128)


class UserContext(BaseModel):
    model_config = ConfigDict(extra='forbid')
    user_id: str = Field(min_length=1, max_length=50)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra='forbid')
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


@dataclass(frozen=True)
class Identity:
    account_id: int
    username: str
    role: str
    user_id: str
    effective_user_id: str
    user_name: str

    def as_dict(self) -> dict[str, Any]:
        return dict(account_id=self.account_id, username=self.username, role=self.role,
                    user_id=self.user_id, effective_user_id=self.effective_user_id,
                    user_name=self.user_name)

    def tracker_id(self, conversation_id: str) -> str:
        if not isinstance(conversation_id, str) or not conversation_id.strip() or len(conversation_id) > 150:
            raise HTTPException(400, '会话 ID 无效')
        return f'account-{self.account_id}:user-{self.effective_user_id}:{conversation_id}'


class AuthService:
    def __init__(self, sessions: sessionmaker):
        self.sessions = sessions
        self._initialized = False
        self._init_lock = Lock()

    @classmethod
    def from_demo(cls) -> 'AuthService':
        try:
            from ecs_demo.actions.db import SessionLocal
        except ModuleNotFoundError as exc:
            if exc.name != 'ecs_demo':
                raise
            from actions.db import SessionLocal
        return cls(SessionLocal)

    def initialize(self) -> dict[str, int]:
        """只补建账号表和缺少的账号，保留原有密码、资料和业务记录。"""
        with self._init_lock:
            engine = self.sessions.kw['bind']
            for table in (UserInfo.__table__, UserAccount.__table__, UserLoginSession.__table__):
                table.create(engine, checkfirst=True)
            created = 0
            with self.sessions.begin() as session:
                admin = session.scalar(select(UserAccount).where(UserAccount.username == 'root'))
                if admin is None:
                    if session.get(UserInfo, '0') is None:
                        session.add(UserInfo(user_id='0', user_name='管理员', register_time=datetime.now(), user_status='正常'))
                        session.flush()
                    admin = UserAccount(username='root', password='root', role='admin', user_id='0')
                    session.add(admin)
                    created += 1
                elif admin.role != 'admin':
                    raise RuntimeError('root 账号已被非管理员占用，请检查 user_account 表')
                session.flush()
                linked = set(session.scalars(select(UserAccount.user_id)))
                names = set(session.scalars(select(UserAccount.username)))
                for user in session.scalars(select(UserInfo).order_by(UserInfo.user_id)):
                    if user.user_id in linked:
                        continue
                    username = user.user_id.lower()
                    if username in names:
                        username = f'user_{secrets.token_hex(8)}'
                    session.add(UserAccount(username=username, password=user.user_id, role='user', user_id=user.user_id))
                    names.add(username)
                    created += 1
                session.execute(delete(UserLoginSession).where(UserLoginSession.expires_at <= datetime.now()))
            self._initialized = True
            return {'created_accounts': created}

    def _ready(self) -> None:
        if not self._initialized:
            self.initialize()

    @staticmethod
    def _check_user(user: UserInfo | None) -> None:
        if user is None or user.user_status in {'禁用', '冻结', '停用', 'disabled', 'inactive'}:
            raise HTTPException(403, '该用户不可登录，请联系管理员')

    def _new_login(self, session, account: UserAccount) -> tuple[str, Identity]:
        user = session.get(UserInfo, account.user_id)
        self._check_user(user)
        user.last_login_time = datetime.now()
        effective_user_id = account.user_id
        if account.role == 'admin':
            default_user = session.get(UserInfo, '1001')
            if default_user is not None:
                effective_user_id = default_user.user_id
        token = secrets.token_hex(32)
        now = datetime.now()
        session.add(UserLoginSession(token=token, account_id=account.account_id,
                                     effective_user_id=effective_user_id, created_at=now,
                                     expires_at=now + timedelta(seconds=SESSION_SECONDS)))
        return token, Identity(account.account_id, account.username, account.role,
                               account.user_id, effective_user_id, user.user_name or account.username)

    def login(self, payload: Credentials) -> tuple[str, Identity]:
        self._ready()
        with self.sessions.begin() as session:
            account = session.scalar(select(UserAccount).where(UserAccount.username == payload.username))
            if account is None or account.password != payload.password:
                raise HTTPException(401, '账号或密码错误')
            return self._new_login(session, account)

    def register(self, payload: Registration) -> tuple[str, Identity]:
        self._ready()
        try:
            with self.sessions.begin() as session:
                if session.scalar(select(UserAccount.account_id).where(UserAccount.username == payload.username)) is not None:
                    raise HTTPException(409, '账号已存在，请使用其他账号或直接登录')
                # 保持数字 ID，兼容知识图谱中使用整数的 User.user_id。
                user_id = str(secrets.randbelow(9 * 10**14) + 10**14)
                while session.get(UserInfo, user_id) is not None:
                    user_id = str(secrets.randbelow(9 * 10**14) + 10**14)
                session.add(UserInfo(user_id=user_id, user_name=payload.user_name.strip() or payload.username,
                                     phone=payload.phone.strip() or None, email=payload.email.strip() or None,
                                     register_time=datetime.now(), member_level='普通会员', user_status='正常'))
                session.flush()
                account = UserAccount(username=payload.username, password=payload.password, role='user', user_id=user_id)
                session.add(account)
                session.flush()
                return self._new_login(session, account)
        except IntegrityError as exc:
            raise HTTPException(409, '账号已存在，请使用其他账号') from exc

    def identity(self, token: str | None) -> Identity:
        if not token:
            raise HTTPException(401, '请先登录')
        self._ready()
        with self.sessions() as session:
            login = session.get(UserLoginSession, token)
            if login is None or login.expires_at <= datetime.now():
                raise HTTPException(401, '登录已过期，请重新登录')
            account = session.get(UserAccount, login.account_id)
            if account is None:
                raise HTTPException(401, '登录账号不存在')
            user = session.get(UserInfo, account.user_id)
            self._check_user(user)
            effective = session.get(UserInfo, login.effective_user_id)
            if effective is None or (account.role != 'admin' and effective.user_id != account.user_id):
                raise HTTPException(403, '业务用户身份无效')
            return Identity(account.account_id, account.username, account.role, account.user_id,
                            effective.user_id, user.user_name or account.username)

    def logout(self, token: str | None) -> None:
        self._ready()
        with self.sessions.begin() as session:
            session.execute(delete(UserLoginSession).where(UserLoginSession.token == token))

    def switch_user(self, token: str, identity: Identity, user_id: str) -> None:
        if identity.role != 'admin':
            raise HTTPException(403, '仅管理员可以切换业务用户')
        with self.sessions.begin() as session:
            self._check_user(session.get(UserInfo, user_id))
            login = session.get(UserLoginSession, token)
            if login is None:
                raise HTTPException(401, '请重新登录')
            login.effective_user_id = user_id

    def accounts(self, identity: Identity) -> list[dict[str, Any]]:
        if identity.role != 'admin':
            raise HTTPException(403, '仅管理员可以管理账号')
        with self.sessions() as session:
            return [dict(account_id=account.account_id, username=account.username, role=account.role,
                         user_id=user.user_id, user_name=user.user_name, phone=user.phone, email=user.email)
                    for account, user in session.execute(select(UserAccount, UserInfo).join(UserInfo).order_by(UserAccount.account_id))]

    def update_account(self, identity: Identity, account_id: int, payload: AccountUpdate) -> None:
        if identity.role != 'admin':
            raise HTTPException(403, '仅管理员可以管理账号')
        try:
            with self.sessions.begin() as session:
                account = session.get(UserAccount, account_id)
                if account is None:
                    raise HTTPException(404, '账号不存在')
                if account.role == 'admin':
                    raise HTTPException(400, '管理员账号固定为 root/root')
                account.username = payload.username
                if payload.password:
                    account.password = payload.password
                session.execute(delete(UserLoginSession).where(UserLoginSession.account_id == account_id))
        except IntegrityError as exc:
            raise HTTPException(409, '账号已存在') from exc

    def change_password(self, identity: Identity, payload: PasswordChange, token: str) -> None:
        with self.sessions.begin() as session:
            account = session.get(UserAccount, identity.account_id)
            if account.role == 'admin':
                raise HTTPException(400, '管理员账号固定为 root/root')
            if account.password != payload.current_password:
                raise HTTPException(400, '原密码不正确')
            account.password = payload.new_password
            session.execute(delete(UserLoginSession).where(UserLoginSession.account_id == account.account_id,
                                                           UserLoginSession.token != token))


def create_auth_router(service: AuthService) -> APIRouter:
    router = APIRouter()

    def set_login_cookie(response: Response, request: Request, token: str) -> None:
        response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=request.url.scheme == 'https', samesite='lax', path='/')
        response.headers['Cache-Control'] = 'no-store'

    @router.post('/api/auth/login')
    async def login(payload: Credentials, request: Request, response: Response):
        token, identity = await run_in_threadpool(service.login, payload)
        old_token = request.cookies.get(COOKIE_NAME)
        if old_token:
            await run_in_threadpool(service.logout, old_token)
        set_login_cookie(response, request, token)
        return identity.as_dict()

    @router.post('/api/auth/register', status_code=201)
    async def register(payload: Registration, request: Request, response: Response):
        token, identity = await run_in_threadpool(service.register, payload)
        old_token = request.cookies.get(COOKIE_NAME)
        if old_token:
            await run_in_threadpool(service.logout, old_token)
        set_login_cookie(response, request, token)
        return identity.as_dict()

    @router.get('/api/auth/me')
    async def me(request: Request):
        return request.state.identity.as_dict()

    @router.post('/api/auth/logout')
    async def logout(request: Request, response: Response):
        await run_in_threadpool(service.logout, request.cookies.get(COOKIE_NAME))
        response.delete_cookie(COOKIE_NAME, path='/')
        return {'status': 'ok'}

    @router.post('/api/auth/context')
    async def switch_user(payload: UserContext, request: Request):
        token = request.cookies[COOKIE_NAME]
        await run_in_threadpool(service.switch_user, token, request.state.identity, payload.user_id)
        return (await run_in_threadpool(service.identity, token)).as_dict()

    @router.post('/api/auth/password')
    async def password(payload: PasswordChange, request: Request):
        await run_in_threadpool(service.change_password, request.state.identity, payload, request.cookies[COOKIE_NAME])
        return {'status': 'ok'}

    @router.get('/api/admin/accounts')
    async def accounts(request: Request):
        return await run_in_threadpool(service.accounts, request.state.identity)

    @router.patch('/api/admin/accounts/{account_id}')
    async def update_account(account_id: int, payload: AccountUpdate, request: Request):
        await run_in_threadpool(service.update_account, request.state.identity, account_id, payload)
        return {'status': 'ok'}

    return router

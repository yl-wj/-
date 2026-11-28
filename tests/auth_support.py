"""使用隔离数据库建立真实登录态，避免测试依赖本地 MySQL。"""

from contextlib import contextmanager

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ecs_demo.actions.db_table_class import UserInfo
from wj_ai.api.auth import AuthService
from wj_ai.api.server import WJServer


def make_auth_service():
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    UserInfo.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as session:
        session.add_all([UserInfo(user_id='1001', user_name='用户一'), UserInfo(user_id='1002', user_name='用户二')])
    service = AuthService(sessions)
    service.initialize()
    return service, engine


@contextmanager
def authenticated_client(agent):
    service, engine = make_auth_service()
    try:
        with TestClient(WJServer(agent=agent, auth_service=service).app) as client:
            response = client.post('/api/auth/login', json={'username': 'root', 'password': 'root'})
            assert response.status_code == 200, response.text
            yield client
    finally:
        engine.dispose()

"""登录、注册、管理员切换、会话隔离和身份不可伪造的回归测试。"""

from datetime import datetime, timedelta
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from sqlalchemy import select
from starlette.websockets import WebSocketDisconnect

from ecs_demo.actions.db_table_class import OrderInfo, UserAccount, UserInfo, UserLoginSession
from tests.auth_support import make_auth_service
from wj_ai.api.auth import AuthService, COOKIE_NAME
from wj_ai.api.server import WJServer
from wj_ai.agent.agent import Agent
from wj_ai.core.domain import Domain
from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.dialogue_understanding.commands.slot_commands import SetSlotCommand
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.service, self.engine = make_auth_service()
        self.addCleanup(self.engine.dispose)
        self.agent = AsyncMock()
        self.agent.handle_message.return_value = SimpleNamespace(messages=[{'text': 'ok'}])
        self.agent.get_tracker.return_value = None
        self.server = WJServer(agent=self.agent, auth_service=self.service)
        self.client = self.enterContext(TestClient(self.server.app))

    def login(self, username='1001', password=None, client=None):
        client = client or self.client
        response = client.post('/api/auth/login', json={'username': username, 'password': password or username})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_anonymous_users_must_login_including_websockets(self):
        self.assertEqual(self.client.get('/inspect', follow_redirects=False).headers['location'], '/login')
        self.assertEqual(self.client.get('/api/flows').status_code, 401)
        self.assertEqual(self.client.post('/api/messages', json={'message': 'hello'}).status_code, 401)
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.client.get('/login').status_code, 200)
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect('/api/stream'):
                pass

    def test_admin_and_existing_users_have_linked_plaintext_credentials(self):
        with self.service.sessions() as session:
            accounts = list(session.scalars(select(UserAccount)))
            self.assertEqual(len(accounts), 3)
            for account in accounts:
                self.assertIsNotNone(session.get(UserInfo, account.user_id))
                self.assertEqual(account.password, 'root' if account.role == 'admin' else account.user_id)
        identity = self.login('root')
        self.assertEqual(identity['role'], 'admin')
        self.assertEqual(identity['effective_user_id'], '1001')
        self.assertNotIn('password', identity)
        response = self.client.post('/api/auth/login', json={'username': 'root', 'password': 'root'})
        self.assertIn('httponly', response.headers['set-cookie'].lower())

    def test_initialization_is_idempotent_and_preserves_edited_passwords(self):
        with self.service.sessions.begin() as session:
            account = session.scalar(select(UserAccount).where(UserAccount.username == '1001'))
            account.password = 'changed'
        self.assertEqual(self.service.initialize()['created_accounts'], 0)
        self.login('1001', 'changed')
        with self.service.sessions.begin() as session:
            session.add(UserInfo(user_id='1003'))
        self.assertEqual(self.service.initialize()['created_accounts'], 1)
        self.login('1003')

    def test_wrong_password_does_not_create_login_session(self):
        response = self.client.post('/api/auth/login', json={'username': '1001', 'password': 'wrong'})
        self.assertEqual(response.status_code, 401)
        self.assertNotIn(COOKIE_NAME, self.client.cookies)

    def test_registration_creates_profile_and_linked_account_in_one_transaction(self):
        OrderInfo.__table__.create(self.engine)
        response = self.client.post('/api/auth/register', json={
            'username': 'New_User', 'password': 'plain-password',
            'user_name': '新用户', 'phone': '13800000000', 'email': 'new@example.com',
        })
        self.assertEqual(response.status_code, 201, response.text)
        identity = self.client.get('/api/auth/me').json()
        self.assertEqual(identity['role'], 'user')
        self.assertEqual(identity['username'], 'new_user')
        self.assertNotEqual(identity['user_id'], '1001')
        with self.service.sessions() as session:
            account = session.get(UserAccount, identity['account_id'])
            user = session.get(UserInfo, identity['user_id'])
            self.assertEqual(account.user_id, user.user_id)
            self.assertEqual(account.password, 'plain-password')
            self.assertEqual(user.phone, '13800000000')
            self.assertIsNotNone(user.last_login_time)
            self.assertEqual(user.order_info, [])

    def test_duplicate_registration_and_privilege_injection_are_rejected(self):
        for username in ['1001', 'ROOT']:
            self.assertEqual(self.client.post('/api/auth/register', json={'username': username, 'password': 'x'}).status_code, 409)
        for extra in [{'role': 'admin'}, {'user_id': '1001'}]:
            self.assertEqual(self.client.post('/api/auth/register', json={'username': 'attacker', 'password': 'x', **extra}).status_code, 422)

    def test_disabled_business_user_cannot_login(self):
        with self.service.sessions.begin() as session:
            session.get(UserInfo, '1001').user_status = '禁用'
        self.assertEqual(self.client.post('/api/auth/login', json={'username': '1001', 'password': '1001'}).status_code, 403)

    def test_identity_survives_service_restart_and_logout_revokes_it(self):
        self.login()
        token = self.client.cookies.get(COOKIE_NAME)
        self.assertEqual(AuthService(self.service.sessions).identity(token).user_id, '1001')
        self.assertEqual(self.client.post('/api/auth/logout').status_code, 200)
        self.client.cookies.set(COOKIE_NAME, token)
        self.assertEqual(self.client.get('/api/auth/me').status_code, 401)

    def test_expired_session_requires_login(self):
        self.login()
        with self.service.sessions.begin() as session:
            session.get(UserLoginSession, self.client.cookies.get(COOKIE_NAME)).expires_at = datetime.now() - timedelta(seconds=1)
        self.assertEqual(self.client.get('/api/auth/me').status_code, 401)

    def test_regular_user_cannot_switch_user_or_manage_accounts(self):
        self.login()
        self.assertEqual(self.client.post('/api/auth/context', json={'user_id': '1002'}).status_code, 403)
        self.assertEqual(self.client.get('/api/admin/accounts').status_code, 403)
        self.assertEqual(self.client.patch('/api/admin/accounts/1', json={'username': 'other'}).status_code, 403)

    def test_http_messages_override_forged_identity_and_separate_same_conversation_id(self):
        first = self.login()
        response = self.client.post('/api/messages', json={'sender': 'same-tab', 'message': 'hi',
            'metadata': {'_auth': {'effective_user_id': '1002', 'role': 'admin'}}})
        self.assertEqual(response.status_code, 200)
        call = self.agent.handle_message.call_args.kwargs
        self.assertEqual(call['metadata']['_auth']['effective_user_id'], '1001')
        self.assertEqual(call['metadata']['_auth']['role'], 'user')
        first_tracker = call['sender_id']
        self.login('1002')
        self.client.post('/api/messages', json={'sender': 'same-tab', 'message': 'hi'})
        self.assertNotEqual(self.agent.handle_message.call_args.kwargs['sender_id'], first_tracker)
        self.client.get('/api/tracker/same-tab/full')
        self.assertNotEqual(self.agent.get_tracker.call_args.args[0], first_tracker)
        self.assertIn(f"account-{first['account_id']}", first_tracker)

    def test_admin_switch_uses_existing_business_user_and_new_session_namespace(self):
        self.login('root')
        response = self.client.post('/api/auth/context', json={'user_id': '1002'})
        self.assertEqual(response.status_code, 200)
        self.client.post('/api/messages', json={'sender': 'tab', 'message': 'orders'})
        self.assertEqual(self.agent.handle_message.call_args.kwargs['metadata']['_auth']['effective_user_id'], '1002')
        self.assertIn(':user-1002:', self.agent.handle_message.call_args.kwargs['sender_id'])
        self.assertEqual(self.client.post('/api/auth/context', json={'user_id': 'missing'}).status_code, 403)

    def test_admin_can_edit_existing_account_without_changing_business_link(self):
        customer = self.enterContext(TestClient(self.server.app))
        self.login('1002', client=customer)
        self.login('root')
        accounts = self.client.get('/api/admin/accounts').json()
        target = next(account for account in accounts if account['user_id'] == '1002')
        self.assertNotIn('password', target)
        response = self.client.patch(f"/api/admin/accounts/{target['account_id']}", json={'username': 'customer-two', 'password': 'new-pass'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(customer.get('/api/auth/me').status_code, 401)
        identity = self.login('customer-two', 'new-pass')
        self.assertEqual(identity['user_id'], '1002')

    def test_password_edit_revokes_other_sessions_and_root_credentials_are_fixed(self):
        second = self.enterContext(TestClient(self.server.app))
        self.login(client=second)
        self.login()
        response = self.client.post('/api/auth/password', json={'current_password': '1001', 'new_password': 'changed'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get('/api/auth/me').status_code, 200)
        self.assertEqual(second.get('/api/auth/me').status_code, 401)
        root = self.login('root')
        self.assertEqual(self.client.patch(f"/api/admin/accounts/{root['account_id']}", json={'username': 'other', 'password': 'other'}).status_code, 400)

    def test_websocket_ignores_forged_sender_and_closes_after_logout(self):
        self.login()
        with self.client.websocket_connect('/api/stream') as socket:
            socket.send_json({'type': 'connect', 'session_id': 'tab'})
            self.assertEqual(socket.receive_json()['type'], 'connected')
            socket.send_json({'type': 'message', 'message': 'hi', 'sender_id': 'victim'})
            self.assertEqual(socket.receive_json()['type'], 'bot_response')
            call = self.agent.handle_message.call_args.kwargs
            self.assertTrue(call['sender_id'].endswith(':tab'))
            self.assertEqual(call['metadata']['_auth']['effective_user_id'], '1001')
            self.client.post('/api/auth/logout')
            socket.send_json({'type': 'ping'})
            with self.assertRaises(WebSocketDisconnect):
                socket.receive_json()

    def test_workbench_uses_bound_identity_and_keeps_password_out_of_html(self):
        self.login('1002')
        response = self.client.get('/inspect')
        self.assertEqual(response.status_code, 200)
        self.assertIn('"effective_user_id": "1002"', response.text)
        self.assertNotIn('__AUTH_IDENTITY__', response.text)
        self.assertIn('no-store', response.headers['cache-control'])


class BoundBusinessIdentityTests(unittest.TestCase):
    def test_dialogue_commands_and_restart_cannot_replace_logged_in_user(self):
        domain = Domain.from_dict({'slots': {'user_id': {'type': 'text', 'initial_value': '1001'}}})
        tracker = DialogueStateTracker(slots=domain.slots)
        tracker.bind_user('1002')
        self.assertEqual(SetSlotCommand(name='user_id', value='1001').run(tracker), [])
        self.assertEqual(tracker.get_slot('user_id'), '1002')
        tracker.restart()
        self.assertEqual(tracker.get_all_slots()['user_id'], '1002')
        self.assertEqual(json.loads(json.dumps(tracker.to_dict()))['slots']['user_id']['value'], '1002')


class AuthenticatedAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_payload_model_commands_restart_and_storage_keep_authenticated_identity(self):
        domain = Domain.from_dict({'slots': {'user_id': {'type': 'text', 'initial_value': '1001'}}})
        llm = SimpleNamespace(complete=AsyncMock(return_value=SimpleNamespace(
            content='set slot user_id 1001', model='test', usage={}, latency=0,
        )))
        agent = Agent(domain=domain, command_generator=LLMCommandGenerator(llm_client=llm))
        self.addAsyncCleanup(agent.close)
        metadata = {'_auth': {'effective_user_id': '1002'}}
        for message in ['/SetSlots(user_id=1001)', 'switch my user']:
            await agent.handle_message(message, sender_id='logged-in-user', metadata=metadata)
            tracker = await agent.get_tracker('logged-in-user')
            self.assertEqual(tracker.get_slot('user_id'), '1002')
        llm.complete.return_value.content = 'restart'
        await agent.handle_message('restart', sender_id='logged-in-user', metadata=metadata)
        self.assertEqual((await agent.get_tracker('logged-in-user')).get_slot('user_id'), '1002')
        await agent.reset_tracker('logged-in-user', user_id='1002')
        self.assertEqual((await agent.get_tracker('logged-in-user')).get_slot('user_id'), '1002')

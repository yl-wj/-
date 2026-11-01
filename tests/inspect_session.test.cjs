const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');

const html = readFileSync(join(__dirname, '../wj_ai/api/templates/inspect.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const storageKey = 'wj-ai-inspect-session-id:1:1002';

class Element {
    constructor() {
        this.children = [];
        this.text = '';
        this.value = '';
        this.style = {};
        this.attributes = {};
        this.classList = { add() {}, remove() {}, toggle() {} };
    }
    set textContent(value) { this.text = String(value); this.html = ''; this.children = []; }
    get textContent() { return this.text + (this.html || '').replace(/<[^>]+>/g, '') + this.children.map(child => child.textContent).join(''); }
    set innerHTML(value) { this.html = value; this.text = ''; this.children = []; }
    get innerHTML() { return this.html || ''; }
    get childElementCount() { return this.children.length; }
    appendChild(child) { this.children.push(child); }
    setAttribute(name, value) { this.attributes[name] = value; }
    focus() {}
}

function findElement(parent, className) {
    if ((parent.className || '').split(' ').includes(className)) return parent;
    for (const child of parent.children) {
        const found = findElement(child, className);
        if (found) return found;
    }
}

function findElements(parent, className) {
    const found = (parent.className || '').split(' ').includes(className) ? [parent] : [];
    return found.concat(parent.children.flatMap(child => findElements(child, className)));
}

function trackerState(sessionId) {
    return {
        sender_id: sessionId,
        slots: { user_id: '1002', order_id: null },
        events: [
            { event: 'user', text: 'I want a refund' },
            { event: 'bot', text: 'Choose an order', buttons: [
                { title: 'Order 42', payload: '/SetSlots(order_id=42)' },
            ] },
        ],
        flow_history: [], flow_stack: [{flow_id:'apply_postsale',step_id:'collect_order'}], active_flow: 'apply_postsale',
    };
}

function createPage(storage, trackers, trackerFetch) {
    const elements = new Map();
    const sockets = [];
    const fetches = [];
    const element = id => {
        if (!elements.has(id)) elements.set(id, new Element());
        return elements.get(id);
    };
    element('user-id-input').value = '1001';
    element('auth-identity').textContent = JSON.stringify({account_id:1,username:'root',role:'admin',user_name:'管理员',effective_user_id:'1002'});
    class FakeWebSocket {
        static OPEN = 1;
        constructor() { this.readyState = 1; this.sent = []; sockets.push(this); }
        send(message) { this.sent.push(JSON.parse(message)); }
    }
    const context = vm.createContext({
        console, crypto: webcrypto, location: { host: '127.0.0.1:5005' },
        sessionStorage: {
            getItem: key => storage.get(key) ?? null,
            setItem: (key, value) => storage.set(key, String(value)),
        },
        document: {
            getElementById: element, createElement: () => new Element(),
            querySelectorAll: selector => selector === '.message-btn' ? findElements(element('chat-box'), 'message-btn') : [],
        },
        WebSocket: FakeWebSocket,
        setTimeout() {},
        clearTimeout() {},
        fetch: async path => {
            fetches.push(path);
            if (path === '/api/flows') return { ok: true, json: async () => [] };
            const sessionId = decodeURIComponent(path.match(/^\/api\/tracker\/(.+)\/full$/)[1]);
            if (trackerFetch) return trackerFetch(sessionId);
            const state = trackers.get(sessionId);
            return { ok: Boolean(state), json: async () => structuredClone(state) };
        },
    });
    vm.runInContext(script, context);
    return { context, element, socket: sockets[0], fetches };
}

async function open(page) {
    await page.socket.onopen();
    await new Promise(setImmediate);
}

test('reloading a tab reconnects to the same tracker and restores history and buttons', async () => {
    const storage = new Map();
    const trackers = new Map();
    const first = createPage(storage, trackers);
    await open(first);
    const originalId = first.socket.sent[0].session_id;
    assert.equal(storage.get(storageKey), originalId);
    trackers.set(originalId, trackerState(originalId));

    // 新的 JS 上下文模拟刷新页面，仅保留同一个标签页的 sessionStorage。
    const reloaded = createPage(storage, trackers);
    await open(reloaded);
    assert.equal(reloaded.socket.sent[0].session_id, originalId);
    assert.ok(reloaded.fetches.includes(`/api/tracker/${originalId}/full`));
    const messages = reloaded.element('chat-box').children;
    assert.equal(findElement(messages[0], 'message-body').textContent, 'I want a refund');
    assert.ok(findElement(messages[1], 'message-body').textContent.startsWith('Choose an order'));
    assert.equal(reloaded.element('user-id-input').value, '1002');
    const orderButton = findElement(messages[1], 'message-btn');
    orderButton.onclick();
    assert.equal(reloaded.socket.sent.at(-1).message, '/SetSlots(order_id=42)');
});

test('new conversation changes the saved ID and leaves previous database history intact', async () => {
    const storage = new Map([[storageKey, 'inspect-previous']]);
    const trackers = new Map([['inspect-previous', trackerState('inspect-previous')]]);
    const page = createPage(storage, trackers);
    await open(page);
    page.context.newConversation();
    const nextId = page.socket.sent.at(-1).session_id;
    assert.notEqual(nextId, 'inspect-previous');
    assert.equal(storage.get(storageKey), nextId);
    assert.equal(page.element('chat-box').childElementCount, 0);
    assert.equal(trackers.get('inspect-previous').events.length, 2);

    const reloaded = createPage(storage, trackers);
    await open(reloaded);
    assert.equal(reloaded.socket.sent[0].session_id, nextId);
    assert.equal(reloaded.element('chat-box').childElementCount, 0);
});

test('reconnect and state refresh do not duplicate restored chat messages', async () => {
    const storage = new Map([[storageKey, 'inspect-existing']]);
    const trackers = new Map([['inspect-existing', trackerState('inspect-existing')]]);
    const page = createPage(storage, trackers);
    await open(page);
    await open(page);
    await page.context.refreshState();
    assert.equal(page.element('chat-box').childElementCount, 2);
});

test('a late response from the old session cannot populate a new conversation', async () => {
    const storage = new Map([[storageKey, 'inspect-old']]);
    let resolve;
    const pending = new Promise(done => { resolve = done; });
    const page = createPage(storage, new Map(), () => pending);
    const opening = page.socket.onopen();
    page.context.newConversation();
    resolve({ ok: true, json: async () => trackerState('inspect-old') });
    await opening;
    await new Promise(setImmediate);
    assert.equal(page.element('chat-box').childElementCount, 0);
    assert.equal(vm.runInContext('trackerData', page.context), null);
});

test('structured order cards survive history restoration independently of NLG wording', async () => {
    const state = trackerState('inspect-card');
    state.events = [{event: 'bot', text: 'This wording may be rephrased.', custom: {
        type: 'order_detail', order: {
            id: 'DEMO-42', status: '已发货',
            items: [{name: '测试商品', quantity: 2, paid_amount: '0.30'}],
            total_amount: '0.40', discount_amount: '0.10', paid_amount: '0.30',
            recipient: {name: '测试用户', phone: '13000000000', address: '测试地址'},
            times: {created: '2026-10-24 10:00:00'}, logistics: '运输中',
        },
    }}];
    const page = createPage(new Map([[storageKey, 'inspect-card']]), new Map([['inspect-card', state]]));
    await open(page);
    const content = findElement(page.element('chat-box').children[0], 'message-body').innerHTML;
    assert.match(content, /class="order-card"/);
    for (const value of ['DEMO-42', '测试商品', '测试用户', '测试地址', '运输中', '0.30']) assert.ok(content.includes(value));
    assert.ok(!content.includes('This wording may be rephrased.'));
    await open(page);
    assert.equal(page.element('chat-box').childElementCount, 1);
});

test('card fields, button titles and legacy Markdown cannot inject HTML', () => {
    const page = createPage(new Map(), new Map());
    const malicious = '<img src=x onerror="alert(1)">';
    const content = page.context.renderOrderCard({id: malicious, status: malicious,
        items: [{name: malicious, quantity: malicious, paid_amount: '1.23'}],
        recipient: {name: malicious, phone: malicious, address: malicious},
        logistics: malicious, times: {created: malicious}, paid_amount: '1.23',
    });
    assert.ok(!content.includes('<img'));
    assert.ok(content.includes('&lt;img'));
    assert.ok(!page.context.orderButtonContent({title: malicious}).includes('<img'));
    assert.ok(!page.context.renderText('**商品** ' + malicious).includes('<img'));
    assert.match(page.context.renderText('**商品**'), /<strong>商品<\/strong>/);
});

test('offline sends retain the draft without adding a message that was never sent', () => {
    const page = createPage(new Map(), new Map());
    page.socket.readyState = 3;
    page.element('message-input').value = '查询订单';
    page.context.sendMessage();
    assert.equal(page.element('message-input').value, '查询订单');
    assert.equal(page.element('chat-box').childElementCount, 0);
    assert.equal(page.socket.sent.length, 0);
    assert.equal(page.element('toast').hidden, false);
});

test('unavailable orders show their reason and cannot send a selection', () => {
    const page = createPage(new Map(), new Map());
    page.context.addMessage('当前没有可申请售后的订单。', 'bot', [{
        title:'[售后中]订单ID：order-42\n- 测试商品 × 1',
        payload:'/SetSlots(order_id=order-42)', disabled:true,
        description:'该订单已有进行中的售后申请。',
    }]);
    const button = findElement(page.element('chat-box'), 'message-btn');
    assert.equal(button.disabled, true);
    assert.ok(button.innerHTML.includes('已有进行中的售后'));
    if (button.onclick) button.onclick();
    assert.equal(page.socket.sent.length, 0);
});

test('a new order list disables previous lists while the new choices still work', () => {
    const page = createPage(new Map(), new Map());
    const choices = [{title:'Order 42',payload:'/SetSlots(order_id=42)'}];
    page.context.addMessage('选择订单', 'bot', choices);
    const oldButton = findElement(page.element('chat-box'), 'message-btn');
    page.context.addMessage('重新选择订单', 'bot', choices);
    const latestButton = findElements(page.element('chat-box'), 'message-btn').at(-1);
    assert.equal(oldButton.disabled, true);
    oldButton.onclick();
    assert.equal(page.socket.sent.length, 0);
    assert.equal(latestButton.disabled, false);
    latestButton.onclick();
    assert.equal(page.socket.sent.at(-1).message, '/SetSlots(order_id=42)');
});

test('restoring a completed flow keeps its historical buttons disabled', async () => {
    const state = trackerState('inspect-completed');
    state.active_flow = null;
    state.flow_stack = [];
    const page = createPage(new Map([[storageKey, state.sender_id]]), new Map([[state.sender_id, state]]));
    await open(page);
    const button = findElement(page.element('chat-box'), 'message-btn');
    assert.equal(button.disabled, true);
    button.onclick();
    assert.equal(page.socket.sent.filter(message => message.type === 'message').length, 0);
});

test('a late completed state cannot disable a newer order list in the same session', async () => {
    const state = trackerState('inspect-late-completed');
    state.active_flow = null;
    state.flow_stack = [];
    let resolve;
    const pending = new Promise(done => { resolve = done; });
    const page = createPage(new Map([[storageKey, state.sender_id]]), new Map(), () => pending);
    const opening = page.socket.onopen();
    page.context.addMessage('重新选择订单', 'bot', [{title:'Order 42',payload:'/SetSlots(order_id=42)'}]);
    resolve({ok:true,json:async () => state});
    await opening;
    const button = findElement(page.element('chat-box'), 'message-btn');
    assert.equal(button.disabled, false);
    button.onclick();
    assert.equal(page.socket.sent.at(-1).message, '/SetSlots(order_id=42)');
});

test('Mermaid shows both eligibility branches and highlights the active collector', () => {
    const page = createPage(new Map(), new Map());
    const graph = page.context.buildFlowGraph({steps: [
        {id: 'check', condition: 'slots.postsale_eligible', then: 'choose-type', else: 'END'},
        {id: 'choose-type', collect: 'postsale_type', next: 'END'},
    ]}, 'choose-type');
    assert.match(graph, /n0 -->\|"是"\| n1/);
    assert.match(graph, /n0 -->\|"否"\| finish/);
    assert.match(graph, /style n1 .*stroke:#60edcb/);
});

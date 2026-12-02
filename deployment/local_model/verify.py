"""Read-only business smoke tests against the running local deployment."""
from pathlib import Path
import asyncio,json,uuid,httpx
ROOT=Path(__file__).resolve().parents[2]
async def main():
    import websockets
    report={}
    async with httpx.AsyncClient(base_url='http://127.0.0.1:5005',timeout=120) as client:
        before=(await client.get('http://127.0.0.1:8765/health')).json()
        profile=(await client.get('/deployment/health')).json()
        assert profile['model']=='customer-command-20261108' and profile['max_tokens']==128
        assert before['adapter_sha256']==json.loads((ROOT/'finetune/artifacts/models/command-2026-11-08/验收结果.json').read_text(encoding='utf-8'))['adapter_sha256']
        login=await client.post('/api/auth/login',json={'username':'root','password':'root'})
        assert login.status_code==200,'Use an existing authorized project test account if the default administrator password has changed'
        report['application_profile']=profile
        report['login_status']=login.status_code
        page=await client.get('/inspect');assert page.status_code==200;report['inspect_page_status']=page.status_code
        report['business_checks']=[]
        for name,message in [('help','你能帮我做什么'),('order_query','我想查看订单详情'),('logistics_query','我想查询订单的物流进度'),('postsale_start','我要申请售后'),('product_catalog','店里有哪些手机')]:
            response=await client.post('/api/messages',json={'sender':'local-deployment-'+uuid.uuid4().hex,'message':message})
            assert response.status_code==200,(name,response.status_code)
            body=response.json();assert body and any(x.get('text') or x.get('buttons') for x in body),(name,body)
            content=' '.join(x.get('text') or '' for x in body)
            assert not any(x in content for x in ['抱歉，我没有理解','系统繁忙','处理您的请求时出现','模型调用失败']), (name,body)
            if name in {'order_query','logistics_query','postsale_start'}:assert any(x.get('buttons') for x in body),(name,body)
            report['business_checks'].append({'name':name,'status':response.status_code,'response':body})
        cookies='; '.join(f'{k}={v}' for k,v in client.cookies.items())
        async with websockets.connect('ws://127.0.0.1:5005/api/stream',additional_headers={'Cookie':cookies},open_timeout=20) as ws:
            await ws.send(json.dumps({'type':'connect','session_id':'deployment-ws-'+uuid.uuid4().hex}))
            connected=json.loads(await asyncio.wait_for(ws.recv(),20));assert connected['type']=='connected'
            await ws.send(json.dumps({'type':'message','message':'你好，你能办理哪些业务'}))
            events=[]
            while True:
                event=json.loads(await asyncio.wait_for(ws.recv(),120));events.append(event.get('type'))
                assert event.get('type')!='error',event
                if event.get('type')=='bot_response':assert event.get('data');break
            report['websocket']={'connected':True,'received_bot_response':True,'events':events}
        after=(await client.get('http://127.0.0.1:8765/health')).json()
        report['local_model_requests_in_test']=after['completed_requests']-before['completed_requests']
        assert report['local_model_requests_in_test']>=6,report
        report['model_health']=after
    report['passed']=True
    dest=ROOT/'deployment/local_model/deployment-verification.json'
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'business_checks':len(report['business_checks']),'websocket':report['websocket'],'local_model_requests_in_test':report['local_model_requests_in_test'],'report':str(dest)},ensure_ascii=False))
if __name__=='__main__':asyncio.run(main())

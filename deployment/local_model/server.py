"""Loopback-only, serialized OpenAI-compatible command-model inference."""
from pathlib import Path
import os,json,time,uuid,threading,hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[2]
ADAPTER=ROOT/'finetune/artifacts/models/command-4b-v3-20261201/adapter'
MODEL_ID='customer-command-4b-v3-20261201'
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
from unsloth import FastLanguageModel
import torch
if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
model,tokenizer=FastLanguageModel.from_pretrained(model_name=str(ADAPTER),max_seq_length=3072,load_in_4bit=True,dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,device_map={'':0},local_files_only=True)
if not getattr(model,'peft_config',None):raise RuntimeError('Adapter is not loaded')
FastLanguageModel.for_inference(model);model.generation_config.max_length=None
lock=threading.Lock();completed=0
adapter_hash=hashlib.sha256((ADAPTER/'adapter_model.safetensors').read_bytes()).hexdigest()

class Handler(BaseHTTPRequestHandler):
    def send_json(self,status,data):
        payload=json.dumps(data,ensure_ascii=False).encode('utf-8')
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    def do_GET(self):
        if self.path=='/health':self.send_json(200,{'status':'ok','model':MODEL_ID,'adapter_sha256':adapter_hash,'completed_requests':completed});return
        if self.path=='/v1/models':self.send_json(200,{'object':'list','data':[{'id':MODEL_ID,'object':'model','owned_by':'local'}]});return
        self.send_json(404,{'error':{'message':'Not found'}})
    def do_POST(self):
        global completed
        if self.path!='/v1/chat/completions':self.send_json(404,{'error':{'message':'Not found'}});return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size<1 or size>262144:raise ValueError('Request body must be between 1 and 262144 bytes')
            data=json.loads(self.rfile.read(size))
            if data.get('model')!=MODEL_ID:raise ValueError('Unknown model')
            if data.get('stream'):raise ValueError('This command endpoint uses non-streaming requests')
            messages=data.get('messages')
            if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) or m.get('role') not in {'user','system','assistant'} or not isinstance(m.get('content'),str) for m in messages):raise ValueError('Invalid messages')
            limit=data.get('max_completion_tokens') or data.get('max_tokens') or 128
            if not isinstance(limit,int) or not 1<=limit<=128:raise ValueError('Command max_tokens must be between 1 and 128')
            if not lock.acquire(timeout=60):self.send_json(503,{'error':{'message':'Model busy, retry later'}});return
            try:
                inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
                count=inputs['input_ids'].shape[-1]
                if count+limit>3072:raise ValueError('Context exceeds 3072 tokens; shorten history. No input was truncated.')
                inputs={k:v.to('cuda') for k,v in inputs.items()}
                with torch.inference_mode():generated=model.generate(**inputs,max_new_tokens=limit,do_sample=False,use_cache=True,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
                ids=generated[0,count:].tolist();answer=tokenizer.decode(ids,skip_special_tokens=True)
                completed+=1
            finally:lock.release()
            self.send_json(200,{'id':'chatcmpl-'+uuid.uuid4().hex,'object':'chat.completion','created':int(time.time()),'model':MODEL_ID,'choices':[{'index':0,'message':{'role':'assistant','content':answer},'finish_reason':'stop' if ids and ids[-1]==tokenizer.eos_token_id else 'length'}],'usage':{'prompt_tokens':count,'completion_tokens':len(ids),'total_tokens':count+len(ids)}})
        except (ValueError,TypeError,KeyError) as e:self.send_json(400,{'error':{'message':str(e),'type':'invalid_request_error'}})
        except Exception:
            import traceback;traceback.print_exc();self.send_json(500,{'error':{'message':'Local inference failed; inspect the local service log'}})

print('READY '+MODEL_ID+' adapter='+adapter_hash,flush=True)
ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()

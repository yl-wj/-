"""Load the saved base model + dated LoRA adapter; accepts rendered chat messages."""
from pathlib import Path
import argparse, json, os

def main():
    finetune = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, default=finetune/'artifacts/models/command-2026-11-08/adapter')
    parser.add_argument('--messages', type=Path, default=Path(__file__).with_name('input.example.json'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    config = json.loads((args.adapter/'adapter_config.json').read_text(encoding='utf-8'))
    base = Path(config['base_model_name_or_path'])
    if os.name == 'nt' and str(base).replace('\\','/').startswith('/mnt/e/'):
        base = Path('E:/'+str(base).replace('\\','/')[7:])
    if not base.is_dir():
        raise ValueError(f'Base model is missing: {base}')
    if not (args.adapter/'adapter_model.safetensors').is_file():
        raise ValueError('Adapter weights are missing')
    messages = json.loads(args.messages.read_text(encoding='utf-8'))
    if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) or m.get('role') not in {'system','user','assistant'} or not isinstance(m.get('content'),str) for m in messages) or messages[-1]['role']=='assistant':
        raise ValueError('Expected rendered chat messages ending in a user prompt')
    print(json.dumps({'base':str(base),'adapter':str(args.adapter),'messages_file':str(args.messages),'message_count':len(messages),'check_passed':True},ensure_ascii=False),flush=True)
    if args.check_only:return
    if os.name=='nt':
        raise RuntimeError('Run inference in the existing Ubuntu training environment; see the operation guide.')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['HF_DATASETS_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from unsloth import FastLanguageModel
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    model,tokenizer=FastLanguageModel.from_pretrained(model_name=str(args.adapter),max_seq_length=2560,load_in_4bit=True,dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,device_map={'':0},local_files_only=True)
    if not getattr(model,'peft_config',None):raise RuntimeError('Adapter was not loaded')
    FastLanguageModel.for_inference(model)
    model.generation_config.max_length=None
    inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
    if inputs['input_ids'].shape[-1]+128>2560:raise ValueError('Prompt exceeds the checked context budget; no truncation performed')
    inputs={k:v.to('cuda') for k,v in inputs.items()}
    with torch.inference_mode():
        generated=model.generate(**inputs,max_new_tokens=128,do_sample=False,use_cache=True,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    print(tokenizer.decode(generated[0,inputs['input_ids'].shape[-1]:],skip_special_tokens=True))

if __name__=='__main__':main()

"""Local 8B deployment/improvement interface. No API surrogate, no invented proposal fallback."""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
from .learner import write,read,sha


def validate(response):
    assert set(response)=={'deploy','improve'}
    stages=response['deploy']['stages'];assert 2<=len(stages)<=3
    for s in stages:
        assert s['skill'] in ('rule_focus','neural_withdraw_cover','rule_reengage')
        assert s['until'] in ('option_legal','option_end','battle_end')
    specs=response['improve'];assert len(specs)==3
    keys={'withdraw_distance_gain','cover_target_attack_choice','withdraw_health_loss'}
    for s in specs:
        assert isinstance(s['rationale'],str) and s['rationale']
        assert set(s['weights'])==keys
        assert all(type(v) in (int,float) and v in (0,.01,.025,.05) for v in s['weights'].values())
        assert sum(s['weights'].values())<=.1000001
    return specs


def propose(model_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.manual_seed(1801)
    prompt='''You are the upper planner of native SMACv2 protoss_5_vs_5. Return only one JSON object, no markdown.
Two modes in one response: deploy and improve. The lower actor is a trainable shared GRU, taking local observations plus team-visible protected-ally/target/role messages and a goal code. Global state is critic-only. A fixed 8-step option starts once per battle when a living ally has HP+shield fraction <=0.8, >=2 allies survive, an enemy is visible and an attack is available. Lowest-health ally withdraws; others cover. After the option the existing rule controller resumes. Prior short feed-forward experiments did not show reliable withdrawal/cover. This is only a diagnostic, not proof that shaping helps.
In deploy provide a 2-3-stage plan with stages containing only skill and until. Skills: rule_focus, neural_withdraw_cover, rule_reengage. Until: option_legal, option_end, battle_end. Use them in that order; stages are a proposed interface contract, not yet a learned scheduling policy.
In improve provide exactly 3 distinct candidate objects with rationale and weights. Each weights object must contain withdraw_distance_gain, cover_target_attack_choice, withdraw_health_loss. Each weight must be one of 0, 0.01, 0.025, 0.05, sum <=0.1. Distance is a clipped geometry gain; attack is a legal action submission fraction, not damage; health is negative HP fraction loss. Candidates should explore different priorities. Never claim observed gains. Do not output code, modify environment/rewards outside these templates, or use hidden enemies.
Required shape: {"deploy":{"stages":[{"skill":"rule_focus","until":"option_legal"},{"skill":"neural_withdraw_cover","until":"option_end"},{"skill":"rule_reengage","until":"battle_end"}]},"improve":[{"rationale":"...","weights":{"withdraw_distance_gain":0.01,"cover_target_attack_choice":0.025,"withdraw_health_loss":0.025}}, ... exactly 3 objects]}'''
    write(out/'request.json',{'prompt':prompt,'model':str(model_path),'seed':1801,'max_new_tokens':1600,'do_sample':False,'enable_thinking':False})
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa')
    inputs=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to(model.device)
    start=time.monotonic()
    with torch.no_grad():tokens=model.generate(inputs,max_new_tokens=1600,do_sample=False,pad_token_id=tok.eos_token_id)
    raw=tok.decode(tokens[0,len(inputs[0]):],skip_special_tokens=True);(out/'raw.txt').write_text(raw)
    # Reject malformed model output; never substitute hand-authored candidates.
    response=json.loads(raw);specs=validate(response)
    write(out/'response.json',response);write(out/'candidates.json',specs)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],lora_dropout=0.,task_type='CAUSAL_LM'))
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Save an explicitly untrained adapter for later evidence-backed DPO.
    model.save_pretrained(out/'untrained_adapter')
    write(out/'result.json',{'status':'complete','input_tokens':len(inputs[0]),'output_tokens':tokens.shape[1]-inputs.shape[1],'generation_seconds':time.monotonic()-start,'trainable_lora_parameters':trainable,'optimizer_steps':0,'adapter_status':'untrained','model_parameters_updated':False,'plan_execution_status':'proposed_interface_only','candidate_sha256':sha(out/'candidates.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();propose(a.model,a.out)

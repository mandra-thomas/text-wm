"""Regenerate the complete scope-level envelopes with no API or provider credentials."""
import json
from pathlib import Path
try:
    from . import game
except ImportError:
    import game

RATES={'gpt-6-luna':(250,500),'gpt-6.1-terra':(2500,5000),
       'deepseek-flash':(300,1200),'deepseek-v4-pro':(1320,3960)}


def bounds():
    result=dict(source={f:game.sha((game.WORLD/f).read_bytes()) for f in ('dep_env.py','proposer.py')},scopes={})
    for scope in game.SCOPE:
        values=game.envelope(scope)
        values['guard_nd']={}
        for model,(inp,out) in RATES.items():
            body=(dict(model=model,input=[],max_output_tokens=32,reasoning={'effort':'none'},store=False,service_tier='default')
                  if model.startswith('gpt') else
                  dict(model=model,messages=[],max_tokens=32,thinking={'type':'disabled'},stream=False))
            overhead=inp*(len(game.encoded(body))-2+2048)+out*32
            values['guard_nd'][model]=overhead*values['max_calls']+inp*values['max_message_bytes']
        result['scopes'][scope]=values
    return result


if __name__=='__main__':
    print(json.dumps(bounds(),sort_keys=True,indent=2))

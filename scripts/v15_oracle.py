from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
t=MistralTokenizer.from_file('G:/nemochonk_raw/tekken.json')
for e in [None,'low','high','max']:
 for m in [['witaj'],['witaj','OK','kim jesteś?'],['a[INST]b']]:
  r=ChatCompletionRequest(messages=[dict(role=['user','assistant'][i%2],content=s) for i,s in enumerate(m)], reasoning_effort=e)
  a=t.encode_chat_completion(r)
  print(e,a.tokens,a.text)
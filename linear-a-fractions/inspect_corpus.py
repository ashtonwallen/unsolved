"""Read the public corpus's JSON literal without executing downloaded JS."""
import json
import re
import unicodedata as ud
from pathlib import Path

ROOT = Path(__file__).resolve().parent
text = (ROOT / 'sources/LinearAInscriptions.js').read_text(encoding='utf-8')
# The data uses JavaScript's optional trailing commas. Remove only those
# outside quoted strings, without evaluating JavaScript or changing glyphs.
def remove_trailing_commas(text):
    output=[]; quoted=False; escaped=False
    for i,char in enumerate(text):
        if quoted:
            output.append(char)
            if escaped: escaped=False
            elif char=='\\': escaped=True
            elif char=='"': quoted=False
        elif char=='"':
            quoted=True;output.append(char)
        elif char==',':
            j=i+1
            while j<len(text) and text[j].isspace():j+=1
            if j==len(text) or text[j] not in ']}':output.append(char)
        else:output.append(char)
    return ''.join(output)
text=remove_trailing_commas(text)
text=re.sub(r'\\u\{([0-9A-Fa-f]+)\}',lambda m:json.dumps(chr(int(m[1],16)))[1:-1],text)
start = text.index('new Map(') + len('new Map(')
decoder=json.JSONDecoder()
pairs=[]
pos=start+1
while True:
    while text[pos].isspace() or text[pos]==',': pos+=1
    if text[pos]==']': break
    pair,pos=decoder.raw_decode(text,pos)
    pairs.append(pair)
corpus = dict(pairs)

def describe(text):
    out=[]
    for char in text:
        name=ud.name(char, '')
        if char=='\n': out.append('\n')
        elif name.startswith('LINEAR A SIGN A7'):
            out.append('['+name.removeprefix('LINEAR A SIGN ')+']')
        elif name.startswith('AEGEAN NUMBER'):
            out.append(' '+str(int(ud.numeric(char)))+' ')
        else: out.append(char)
    return ''.join(out)

if __name__=='__main__':
    print('Corpus records:',len(corpus))
    for key in ['HT34','HT123+124a','HT123+124b','KH9','HT104']:
        item=corpus[key]
        print('\n',key)
        print(describe(item['transcription']))
        print(' '.join(item['transliteratedWords']))
    selected={k:corpus[k] for k in ['HT34','HT123+124a','HT123+124b','KH9','HT104']}
    (ROOT/'sources/selected_inscriptions.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')

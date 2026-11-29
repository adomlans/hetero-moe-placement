import re, sys, pathlib, collections
# 中英对译结构对齐闸门：EN 必须是 ZH 的 1:1 对译（结构不增不减、数字不丢不造、汉字不渗进正文）
ALLOW={'42','5','8','47','329','3','2','1','0','6','12','24','25','48','1024','2048','135','9','10','1.0'}
NUM=re.compile(r'\d+(?:\.\d+)+(?:e[-+]?\d+)?|\d+')
MD5=re.compile(r'\b[0-9a-f]{8}\b')
HAN=re.compile(r'[\u4e00-\u9fff]')
# 归档序列标签 甲/乙/丙/丁 = i/ii/iii/iv：它们是归档文件名的字面标识（如 …乙-2_swiglu_realshape.txt），不算未译正文
LEAK_ALLOW=set('甲乙丙丁')

def tables(L):
    out=[];cur=[]
    for l in L:
        if l.strip().startswith('|'): cur.append(l)
        else:
            if cur: out.append(cur); cur=[]
    if cur: out.append(cur)
    return out

def parse(p):
    t=pathlib.Path(p).read_text(encoding='utf-8'); L=t.split('\n')
    d={}
    d['head']=[l.split(' ')[0] for l in L if re.match(r'^#{1,6} ',l)]
    d['rows']=[len(t) for t in tables(L)]
    d['cols']=[sorted({len([c for c in x.strip().strip('|').split('|')]) for x in T}) for T in tables(L)]
    d['num']=sum(1 for l in L if re.match(r'^\s*[0-9]+\.\s',l))
    d['fence']=sum(1 for l in L if l.startswith('```'))
    body=MD5.sub(' ',t)
    d['nums']=collections.Counter(NUM.findall(body))
    d['md5']=collections.Counter(MD5.findall(t))
    d['han']=collections.Counter(HAN.findall(t))
    # 汉字泄漏检测：剥掉行内代码 / 围栏 / 数据源页脚之后，正文里不该有汉字
    strip=re.sub(r'```.*?```','',t,flags=re.S)
    strip=re.sub(r'`[^`\n]*`','',strip)
    strip='\n'.join(l for l in strip.split('\n') if not re.match(r'^\s*(> )?数据源|^\s*(> )?Data sources',l))
    d['leak']=collections.Counter({k:v for k,v in collections.Counter(HAN.findall(strip)).items() if k not in LEAK_ALLOW})
    return d

zh,en=sys.argv[1],sys.argv[2]
Z,E=parse(zh),parse(en); bad=0
def eq(name,a,b,extra=''):
    global bad
    ok=(a==b); bad+= (0 if ok else 1)
    print(f"{'✅' if ok else '❌'} {name:22s} ZH={a} EN={b}{'' if ok else '  <-- 不符 '+extra}")
eq('标题序列',Z['head'],E['head'])
eq('每表行数(逐表)',Z['rows'],E['rows'])
eq('每表列数(逐表)',Z['cols'],E['cols'])
eq('编号条目数',Z['num'],E['num'])
eq('代码围栏数',Z['fence'],E['fence'])
mE=dict(E['nums']); corpus=set(Z['nums'])
造=sorted(n for n in mE if n not in corpus and n not in ALLOW)
丢=sorted((Z['nums']-E['nums']).elements())
print(f"{'✅' if not 造 else '❌'} {'正向:EN 数字可溯源':22s} EN 独有且不在中文正本/白名单 = {造}")
print(f"{'✅' if not 丢 else '❌'} {'反向:ZH 数字一个不丢':22s} ZH−EN 多重集差 = {丢}")
md5丢=sorted((Z['md5']-E['md5']).elements()); md5造=sorted((E['md5']-Z['md5']).elements())
print(f"{'✅' if not md5丢 and not md5造 else '❌'} {'md5 锚点集合相同':22s} 丢={md5丢} 造={md5造}")
leak=sorted(E['leak'])
print(f"{'✅' if not leak else '❌'} {'正文汉字泄漏(剥代码/页脚)':22s} {leak}")
bad+= (0 if not 造 else 1)+(0 if not 丢 else 1)+(0 if not md5丢 and not md5造 else 1)+(0 if not leak else 1)
print('### 对齐断言','PASS' if bad==0 else f'FAIL({bad})')
sys.exit(0 if bad==0 else 1)

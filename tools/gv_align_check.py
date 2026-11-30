import re, sys, pathlib, collections
# 中英对译结构对齐闸门：EN 必须是 ZH 的 1:1 对译（结构不增不减、数字不丢不造、汉字不渗进正文）
#
# ── 🚨本闸门的「汉字泄漏」判据有**三个有意剥字的口袋**，断言的适用范围比它的标题窄，全部列在这里 ──
#   口袋① 代码围栏 ``` … ```   —— 整段剥（图例、命令、归档原文摘录会含汉字）
#   口袋② 行内反引号 ` … `     —— 整段剥（归档里的列名/标记是汉字字面标识，如 `配对可用`、`底_pair`）
#   口袋③ 「数据源 / Data sources」页脚整行剥 —— 页脚要引归档文件名，文件名本身含汉字
#   ⇒ 「剥代码后正文汉字 = 0」这条断言**只覆盖剥完之后剩下的正文**，不覆盖口袋内部。
#   第三十九刀起补了一条**反向断言**堵住这个口子：口袋里被剥掉的每个汉字串，必须能在中文正本里逐字查到
#   （查不到 = 有人往代码/页脚里走私了一句没对译的中文）⇒ 口袋可以藏字，但不能藏**新造**的字。
#
# ── 数字强度：第三十九刀起，正向判据从 set 改为**同件内最大复读次数**的 Counter 比较 ──
#   旧写法只问「这个字面串在不在中文集合里」⇒ 把同一个真数字在同一段里复读 N 次是免费的。
#   新判据：对每个字面串取「同件内单行最大出现次数」，EN 超过 ZH 即记一次超发。两条断言同时生效：
#     (a) **单串超发量必须 ≤ 1**（对译最多让同一行多出现一次；多两次以上就是在复读真数字）
#     (b) **整对超发合计 ≤ CAP_DUP**（棘轮：第三十九刀现算 = 3，来自 `blog2` 那对，逐处已核实为对译合法
#         ——`+8.5%~+67.6%` 与 `+8.5→+39.5 … +67.6` 同行各出现两次、`0.1` 在命中率数组与正文各出现一次）
#         ⇒ 想抬高上限必须在 §5.2z13 逐处登记理由，闸门不替你判。基线不为 0 是有意取舍，不是判不出来。
#   🚨md5 锚点用的是**严格多重集相等**（比数字更硬）：同一个闸门里两种强度是事实，不是笔误。
ALLOW={'42','5','8','47','329','3','2','1','0','6','12','24','25','48','1024','2048','135','9','10','1.0'}
CAP_DUP=3   # 单对超发合计的冻结棘轮（第三十九刀现算 = 3，逐处已核实 ⇒ 抬高需登记理由）
CAP_PER=1   # 单个字面串的超发量上限（对译性复读最多 +1）
NUM=re.compile(r'\d+(?:\.\d+)+(?:e[-+]?\d+)?|\d+')
MD5=re.compile(r'\b[0-9a-f]{8}\b')
HAN=re.compile(r'[\u4e00-\u9fff]')
HANRUN=re.compile(r'[\u4e00-\u9fff]+')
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

def parse(p, zh_text=None):
    t=pathlib.Path(p).read_text(encoding='utf-8'); L=t.split('\n')
    d={}
    d['head']=[l.split(' ')[0] for l in L if re.match(r'^#{1,6} ',l)]
    d['rows']=[len(t) for t in tables(L)]
    d['cols']=[sorted({len([c for c in x.strip().strip('|').split('|')]) for x in T}) for T in tables(L)]
    d['num']=sum(1 for l in L if re.match(r'^\s*[0-9]+\.\s',l))
    d['fence']=sum(1 for l in L if l.startswith('```'))
    body=MD5.sub(' ',t)
    d['nums']=collections.Counter(NUM.findall(body))
    # 同件内「单行最大出现次数」—— 抓复读用；只比次数不看位置
    mx=collections.Counter()
    for l in body.split('\n'):
        for n,c in collections.Counter(NUM.findall(l)).items():
            if c>mx[n]: mx[n]=c
    d['dupmax']=mx
    d['md5']=collections.Counter(MD5.findall(t))
    d['han']=collections.Counter(HAN.findall(t))
    # ── 汉字泄漏检测：三口袋逐个剥，剥完的正文里不该有汉字 ──
    fence_frags=[m.group(0) for m in re.finditer(r'```.*?```',t,flags=re.S)]
    s1=re.sub(r'```.*?```','',t,flags=re.S)
    inline_frags=[m.group(0) for m in re.finditer(r'`[^`\n]*`',s1)]
    s2=re.sub(r'`[^`\n]*`','',s1)
    footer_frags=[l for l in s2.split('\n') if re.match(r'^\s*(> )?数据源|^\s*(> )?Data sources',l)]
    strip='\n'.join(l for l in s2.split('\n') if l not in footer_frags)
    d['leak']=collections.Counter({k:v for k,v in collections.Counter(HAN.findall(strip)).items() if k not in LEAK_ALLOW})
    d['pocket']={'围栏':sum(len(HAN.findall(f)) for f in fence_frags),
                 '行内码':sum(len(HAN.findall(f)) for f in inline_frags),
                 '数据源页脚':sum(len(HAN.findall(f)) for f in footer_frags)}
    # 反向断据：口袋里的汉字串必须在中文正本里逐字存在（查不到 = 走私）
    smuggled=[]
    if zh_text is not None:
        for frags,tag in ((fence_frags,'围栏'),(inline_frags,'行内码'),(footer_frags,'数据源页脚')):
            for f in frags:
                for run in HANRUN.findall(f):
                    if set(run)<=LEAK_ALLOW: continue
                    if run not in zh_text: smuggled.append((tag,run))
    d['smuggled']=sorted(set(smuggled))
    return d

zh,en=sys.argv[1],sys.argv[2]
Z,E=parse(zh),parse(en, zh_text=pathlib.Path(zh).read_text(encoding='utf-8')); bad=0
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
over={n:E['dupmax'][n]-Z['dupmax'][n] for n in E['dupmax'] if E['dupmax'][n]>Z['dupmax'][n]}
tot=sum(over.values()); worst=max(over.values()) if over else 0
print(f"{'✅' if tot<=CAP_DUP and worst<=CAP_PER else '❌'} {'同件复读不超发(Counter)':22s} 合计 {tot}/棘轮 {CAP_DUP} · 单串最大超发 {worst}/上限 {CAP_PER} :: {over if over else '无'}")
md5丢=sorted((Z['md5']-E['md5']).elements()); md5造=sorted((E['md5']-Z['md5']).elements())
print(f"{'✅' if not md5丢 and not md5造 else '❌'} {'md5 锚点多重集相同':22s} 丢={md5丢} 造={md5造}")
leak=sorted(E['leak'])
print(f"{'✅' if not leak else '❌'} {'正文汉字泄漏(剥三口袋)':22s} {leak}")
print(f"   ℹ 三口袋各自剥掉的汉字数（现算）：{E['pocket']}")
print(f"{'✅' if not E['smuggled'] else '❌'} {'口袋内汉字须在正本存在':22s} 查无 {len(E['smuggled'])} 处 {E['smuggled'][:4]}")
for cond in (造,丢,(tot>CAP_DUP or worst>CAP_PER),md5丢 or md5造,leak,E['smuggled']):
    bad+= 0 if not cond else 1
print('### 对齐断言','PASS' if bad==0 else f'FAIL({bad})')
sys.exit(0 if bad==0 else 1)

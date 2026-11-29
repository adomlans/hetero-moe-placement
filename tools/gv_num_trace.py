import re, sys, pathlib
# 数字溯源：EN 文件里的每个数值字面串，必须能在中文正本语料里找到
ROOT=pathlib.Path(__file__).resolve().parents[1]   # 仓库根 = tools/ 的上一层 ⇒ 不写死任何人的家目录路径
zh=[ROOT/'README.md', ROOT/'RESUME_onepage.md', ROOT/'ATTRIBUTION.md', ROOT/'OPTLOG.md',
    ROOT/'writeups/paper_short.md', ROOT/'writeups/README.md', ROOT/'writeups/blog1_measurement.md',
    ROOT/'writeups/blog2_two_walls_placement.md', ROOT/'writeups/blog3_real_shape_bf16.md']
corpus=''.join(p.read_text(encoding='utf-8') for p in zh if p.exists())
# 允许清单：结构编号 / 纯文本编号 / 本仓翻译自身产生的东西
ALLOW={'42','5','8','47','329','3','2','1','0','6','12','24','25','48','1024','2048','135','9','10','1.0','135'}
MD5=re.compile(r'\b[0-9a-f]{8}\b')
zh_md5=set(MD5.findall(corpus))
rc=0
for f in sys.argv[1:]:
    t=open(f,encoding='utf-8').read()
    body=MD5.sub(' ', t)                      # 先摘出 md5，单独核
    md5s=set(MD5.findall(t))
    miss_md5=sorted(md5s-zh_md5)
    nums=set(re.findall(r'\d+(?:\.\d+)+(?:e[-+]?\d+)?|\d+', body))
    miss=sorted(n for n in nums if n not in corpus and n not in ALLOW)
    han=set(re.findall(r'[\u4e00-\u9fff]', t))-set('曹志瑄底序挂账追认丙甲乙')
    print(f'## {pathlib.Path(f).name}')
    print(f'   数值字面串 {len(nums)} 个 / 溯源失败 {len(miss)} 个 -> {miss[:12]}')
    print(f'   md5 引用 {len(md5s)} 个 / 中文正本里查无 {len(miss_md5)} 个 -> {miss_md5}')
    print(f'   残留汉字（除作者名与术语）：{sorted(han) if han else "无"}')
    rc += len(miss)+len(miss_md5)
print('### 溯源断言', 'PASS' if rc==0 else f'FAIL({rc})')
sys.exit(0 if rc==0 else 1)

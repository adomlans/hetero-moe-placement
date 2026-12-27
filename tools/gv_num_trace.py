import re, sys, pathlib, collections
# 数字溯源：EN 文件里的每个数值字面串，必须能在中文正本语料里找到。
#
# ── 🚨本闸门**能判什么、不能判什么**，写在这里（第三十九刀补，起因：外部评审给出一条真数字配假话的输入）──
#   判得了：EN 造出一个中文正本从没写过的字面串（如 1234.567）⇒ FAIL。
#   判不了：把**真数字挂到错的地方**（如把「同一轮 traffic 在 bs=128 大亏 +238.3%」写成「bs=1 赢 238.3%」）
#           ——字面串合法，方向与档位同时错，本闸门结构上看不见 ⇒ 它不是「全绿 = 数字全对」。
#   为这条缺口本轮补了两样东西：
#     (甲) **复读判据从 set 改 Counter**：EN 某字面串的出现次数不得超过中文语料里的次数
#          （复读一个真数字来撑场面，以前免费，现在要付代价）。
#     (乙) **未配对量化主张**清单 + 冻结棘轮 CAP_UNPAIRED：一行里同时出现「比较/增益类词」和
#          「带单位的数值」而**该行没有 8 位归档短码** ⇒ 记为一次未配对主张。基线 = 第三十九刀现算，
#          新增即 FAIL、减少允许；🚨基线不为 0 = 本轮承认的存量（逐行补 md5 会牵动中英 md5 多重集 ⇒ 不硬补）。
#          这样至少做到：新增一句没归档短码撑腰的量化主张，闸门会红，而不是全绿。
ROOT=pathlib.Path(__file__).resolve().parents[1]   # 仓库根 = tools/ 的上一层 ⇒ 不写死任何人的家目录路径
zh=[ROOT/'README.md', ROOT/'RESUME_onepage.md', ROOT/'ATTRIBUTION.md', ROOT/'OPTLOG.md',
    ROOT/'writeups/paper_short.md', ROOT/'writeups/README.md', ROOT/'writeups/blog1_measurement.md',
    ROOT/'writeups/blog2_two_walls_placement.md', ROOT/'writeups/blog3_real_shape_bf16.md',
    # 第五十八刀登记：`writeups/related_work.md` 是 `related_work_en.md` 的中文正本 ⇒ 必须进语料，
    # 否则英文面凡是引它的内容一律「溯源失败」。🚨本清单是**写死的** ⇒ 每新建一件中文交付件都要在这里
    # 登记一次（「语料清单改成现算」= 已登记的尾巴，本刀不动任何闸门判据）
    ROOT/'writeups/related_work.md',
    # 第六十刀登记：`CHANGELOG.md`（发布记录）是根目录中文交付件，且被 `README.en.md` 的目录地图引用
    # ⇒ 按上面那条「每新建一件中文交付件都要在这里登记一次」的规矩进语料。🚨本改动只**加宽中文正本**
    #   （EN 侧可溯源集合变大），EN 侧判据「字面串必须来自中文正本 / 复读不得超发 / 未配对主张棘轮」一字未动
    ROOT/'CHANGELOG.md',
    # 登记：`docs/RESEARCH_REPORT_H4.md` 是 `docs/RESEARCH_REPORT_H4_en.md` 的中文正本 ⇒ 按上面那条规矩进语料。
    # 🚨本改动只**加宽中文正本**（EN 侧可溯源集合变大），EN 侧判据「字面串必须来自中文正本 / 复读不得超发 /
    # 未配对主张棘轮」一字未动
    ROOT/'docs/RESEARCH_REPORT_H4.md']
corpus=''.join(p.read_text(encoding='utf-8') for p in zh if p.exists())
# 允许清单：结构编号 / 纯文本编号 / 本仓翻译自身产生的东西
ALLOW={'42','5','8','47','329','3','2','1','0','6','12','24','25','48','1024','2048','135','9','10','1.0','135'}
MD5=re.compile(r'\b[0-9a-f]{8}\b')
NUM=re.compile(r'\d+(?:\.\d+)+(?:e[-+]?\d+)?|\d+')
zh_md5=set(MD5.findall(corpus))
zh_nums=collections.Counter(NUM.findall(MD5.sub(' ',corpus)))
# 「比较/增益类词」与「带单位数值」两个条件同时命中、且该行无归档短码 ⇒ 未配对量化主张
CLAIM=re.compile(r'\b(beats?|beat|faster|slower|improves?|improved|improvement|worse|gains?\w*|wins?|lost|'
                 r'reduc\w*|cuts?|cheaper|dearer?|saves?|saving\w*|higher|lower|expensive\w*|times)\b',re.I)
UNIT=re.compile(r'\d+(?:\.\d+)?\s*(?:%|us|ms|MB|GB|GB/s|pp|x\b)')
CAP_UNPAIRED=64   # 未配对量化主张的冻结棘轮（第三十九刀现算 = 64 行 / 7 件 EN；新增即 FAIL，减少允许）
rc=0; unp_total=0
for f in sys.argv[1:]:
    t=open(f,encoding='utf-8').read()
    body=MD5.sub(' ', t)                      # 先摘出 md5，单独核
    md5s=set(MD5.findall(t))
    miss_md5=sorted(md5s-zh_md5)
    nums=collections.Counter(NUM.findall(body))
    miss=sorted(n for n in nums if n not in corpus and n not in ALLOW)
    over=sorted(n for n in nums if nums[n]>zh_nums[n])      # 复读超发：中文语料里没出现这么多次
    unp=[(i,l.strip()) for i,l in enumerate(t.split('\n'),1)
         if CLAIM.search(l) and UNIT.search(l) and not MD5.search(l)]
    unp_total+=len(unp)
    han=set(re.findall(r'[\u4e00-\u9fff]', t))-set('曹志瑄底序挂账追认丙甲乙')
    print(f'## {pathlib.Path(f).name}')
    print(f'   数值字面串 {len(nums)} 个 / 溯源失败 {len(miss)} 个 -> {miss[:12]}')
    print(f'   复读超发（EN 次数 > 中文语料次数）{len(over)} 个 -> {over[:12]}')
    print(f'   md5 引用 {len(md5s)} 个 / 中文正本里查无 {len(miss_md5)} 个 -> {miss_md5}')
    print(f'   未配对量化主张 {len(unp)} 行（比较类词 + 带单位数值 + 该行无归档短码）')
    for i,l in unp: print(f'      L{i}: {l[:110]}')
    print(f'   残留汉字（除作者名与术语）：{sorted(han) if han else "无"}')
    rc += len(miss)+len(miss_md5)+len(over)
print(f'### 未配对量化主张合计 {unp_total} / 棘轮上限 {CAP_UNPAIRED}（现算 ⇒ 新增即 FAIL）')
if unp_total>CAP_UNPAIRED: rc += unp_total-CAP_UNPAIRED
print('### 溯源断言', 'PASS' if rc==0 else f'FAIL({rc})')
sys.exit(0 if rc==0 else 1)

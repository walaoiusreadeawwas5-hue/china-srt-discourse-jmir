# Supplementary Tables S1–S7 and Reproducibility Specifications

## Supplementary Table S1. Operational Codebook (Version 2026-12-02)
- **Checksum Verification**: `SHA256: cd292767b980363714ee4ae90f8dbbff8c24b73f44570aed1166d9919c7664a7`

### Part A. Single-Choice Dimensions (`Q1–Q6`)
| Question ID | Dimension Title | Code | Operational Definition / Coding Rule |
| :---: | :--- | :--- | :--- |
| `Q1` | 1. 纳入筛选（单选） | `INC` | ✅ 纳入：中国医师规培 / 临床口腔中医专硕相关的经历、观点、制度或中外对比 |
| `Q1` | 1. 纳入筛选（单选） | `UNCERTAIN` | ⏳ 存疑待核：医疗/医学生相关，但仅凭当前文字无法确认是否有医师规培/专硕交集 |
| `Q1` | 1. 纳入筛选（单选） | `EX_PURE_TEACH` | ❌ 排除-纯讲课/操作演示：纯刷题串讲、考纲背诵、心电图/CPR/查房等标准教学演示 |
| `Q1` | 1. 纳入筛选（单选） | `EX_AD_PROMO` | ❌ 排除-卖课广告/招生通稿：付费训练营引流、卖资料卖课、官方基地招生宣传通稿 |
| `Q1` | 1. 纳入筛选（单选） | `EX_IRRELEVANT` | ❌ 排除-非医师规培范畴：法硕/会计/工科、纯护士规培、纯住院总/主治岗、纯患者看病或水帖 |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `ZHUANSHUO` | 临床/口腔/中医专硕（四证合一 / 5+3并轨，含毕业后回顾专硕经历） |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `SHEPEI` | 社会人规培（无原单位自行参培，含毕业后回顾社培经历） |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `WEIPEI` | 单位委培 / 本院在职送培 / 订单定向规培生 |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `PHD_GUIPEI` | 医学博士 / 博后 / 八年制毕业参培 |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `PRE_MED` | 入培前医学生（本科见习实习 / 考研择校观望期） |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `SUPERVISOR_INST` | 上级带教 / 科室主任 / 政策与法律评论视角（非自述参培） |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `PUBLIC_OTHER` | 患者家属 / 跨学科对比视角 / 圈外公众或情景剧演绎 |
| `Q2` | 2. 发言人身份轨道（单选 · 无明确字眼一律选“未明示”！） | `UNSPECIFIED` | ⚪ 未明示具体轨道（泛谈规培或无确凿证据判断个人轨道） |
| `Q3` | 3. 涉及的规培阶段（单选） | `PRE` | 入培前：考研选专硕/学硕、规培报考复试、报基地选专业 |
| `Q3` | 3. 涉及的规培阶段（单选） | `EARLY_R1` | 早期（R1 / 研一）：刚进临床适应、首次管床值班、执医考前 |
| `Q3` | 3. 涉及的规培阶段（单选） | `MID_R2` | 中期（R2 / 研二）：多科室轮转、考过执医独立值班、科研并行 |
| `Q3` | 3. 涉及的规培阶段（单选） | `LATE_R3_POST` | 晚期与出站后（R3 / 研三及结业后）：结业考、答辩、出站求职或在职发展 |
| `Q3` | 3. 涉及的规培阶段（单选） | `CROSS_SYSTEM` | 全周期复盘 / 宏观制度议题（明确横跨整三年或谈普遍制度规则） |
| `Q3` | 3. 涉及的规培阶段（单选） | `STAGE_UNKNOWN` | ⚪ 未明示阶段 / 无法判断处于第几年 |
| `Q4` | 4. 本段主导表达与应对取向（单选） | `EXIT_ACTION` | 本人退出/转行：作者本人已退培、正办退培，或明确毕业离开临床 |
| `Q4` | 4. 本段主导表达与应对取向（单选） | `DEFENSIVE_COPE` | 体系内自保/维权：摸鱼少揽活、重研轻临、花钱替班、向部门投诉或曝光 |
| `Q4` | 4. 本段主导表达与应对取向（单选） | `VOICE_CRITIQUE` | 批判发声与吐槽宣泄：控诉待遇/制度不公、剖析弊病、倾诉委屈失衡 |
| `Q4` | 4. 本段主导表达与应对取向（单选） | `ENDURE_PASSIVE` | 顺从硬熬：无奈认命、按部就班咬牙撑到拿证 |
| `Q4` | 4. 本段主导表达与应对取向（单选） | `INTEGRATE_SHARE` | 积极成长与干货分享：肯定临床收获、主动给后辈分享实用备考/择院建议 |
| `Q4` | 4. 本段主导表达与应对取向（单选） | `NEUTRAL_POLICY` | 客观咨询 / 中立陈述：单纯提问、科普规则/历史/判例、平和记录日常 |
| `Q5` | 5. 整体情绪与语气基调（单选） | `NEG` | 负面情绪（直接表达不满、焦虑、委屈、疲惫或愤怒） |
| `Q5` | 5. 整体情绪与语气基调（单选） | `NEG_IRONY` | 负面反讽 / 黑色幽默（正话反说阴阳怪气、自嘲造梗苦中作乐） |
| `Q5` | 5. 整体情绪与语气基调（单选） | `MIXED` | 复杂混合（同一段内既有辛苦委屈批评，又有收获感激肯定） |
| `Q5` | 5. 整体情绪与语气基调（单选） | `NEUTRAL` | 冷静中立（客观算账、理性对比分析、平和叙述） |
| `Q5` | 5. 整体情绪与语气基调（单选） | `POS` | 正面情绪（真诚开心、成就感、温暖感激、顺利上岸喜悦） |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `ECHO_STORY` | 共鸣佐证：顺着原帖/上级评论补充自身相似经历（“我也是，我们院…”） |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `SUPPORT` | 赞同声援：明确认同观点、安慰鼓励或情感抱团 |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `CALM_ADVICE` | 冷静剖析 / 客观建议：中立分析利弊、答疑科普或给出务实建议 |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `MILD_COUNTER` | 温和反驳 / 差异视角：理性提出不同体验、反例或修正（无敌意辱骂） |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `HOSTILE_BLAME` | 敌意指责 / 训斥说教：责骂贬低规培生娇气差劲，或攻击发言者 |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `ASK_HELP` | 提问求助：向作者或网友请教政策、待遇、选科或备考问题 |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `MEME_IRONY` | 玩梗调侃：顺着评论区造梗反串或戏谑自嘲 |
| `Q6` | 6. 【仅评论作答】该评论的互动立场（单选） | `INDEPENDENT_UNCLEAR` | ⚪ 独立陈述 / 上下文不足无法判断互动关系 |

### Part B. Multi-Label Substantive Themes (`T01–T18 + T99`, Applied When `Q1 = INC`)
| Theme Code | Institutional Domain | Theme Name | Operational Discriminators |
| :---: | :--- | :--- | :--- |
| `T01` | 一、制度、学制与待遇考核 | 薪酬补贴、多轨/跨院倒挂与同工同酬 | 专硕200 vs 社培2000、与护理高薪反差、无夜班费、患者欠费扣钱、跨院倒挂 |
| `T02` | 一、制度、学制与待遇考核 | 临床轮转与科研论文“双轨并行”负荷 | 管床值班与做实验、写大小论文、上课组会的时间精力冲突 |
| `T03` | 一、制度、学制与待遇考核 | 执医/出科/结业考核机制与拿证约束 | 执医/出科/结业考压力、一年一试补考自费、卡签字、无证卡死晋升读博 |
| `T04` | 一、制度、学制与待遇考核 | 病房日常医疗工作与临床教学含金量 | 写大病历、办出入院、换药拉钩杂活占比 vs 带教是否真教看病/手术 |
| `T05` | 一、制度、学制与待遇考核 | 规培台账填报、过程手册与形式主义材料 | 住培系统上传病种操作、轮转/跟师手册、门诊记录本、讲座打卡、学校表格 |
| `T17` | 一、制度、学制与待遇考核 | 培养学制历史、轮转方案与制度存废讨论 | 住培制度起源历史、年限折算、各科轮转时长安排、规培该不该取消/如何改革 |
| `T06` | 二、临床劳动、排班与院内生态 | 工时夜班强度、请假调休与值班食宿条件 | 连轴值班、夜下正、不给考试假/病假、值班室睡眠环境差、宿舍食堂通勤 |
| `T07` | 二、临床劳动、排班与院内生态 | 轮转分配“苦乐不均”与院际/科室际遇分化 | 旱涝不均：不同医院/科室工作量悬殊、避开ICU轻门诊、重活全推给规培生 |
| `T08` | 二、临床劳动、排班与院内生态 | 低年资独立值班、上级兜底与医疗安全责任 | 低年资/无证单独值班管重病号、二线拒接电话不兜底、担心医疗事故背锅 |
| `T09` | 二、临床劳动、排班与院内生态 | 带教上下级关系、医护摩擦与院内沟通 | 导师/带教态度（体恤 vs 打压甩锅）、被部分护士轻视责骂、科教科及主任人际 |
| `T10` | 二、临床劳动、排班与院内生态 | 医患沟通、患者信任度与一线执业安全 | 患者因规培身份质疑不信任、医疗纠纷投诉、伤医冲突，或患者认可感谢 |
| `T11` | 三、身份认同、心理与生活时序 | 双重身份边缘感、心理耗竭与公共事件共鸣 | 非生非医/临时工无归属感、焦虑失眠没盼头、对同行轻生猝死新闻的悲痛共鸣 |
| `T12` | 三、身份认同、心理与生活时序 | 临床能力成长、诊疗自信与职业价值建立 | 实际学到临床技能、独立执业底气提升、找到热爱方向或医者成就感 |
| `T18` | 三、身份认同、心理与生活时序 | 年龄焦虑、婚育家庭压力与人生时序冲突 | 近30岁无存款向家里伸手、大龄婚恋生育推迟、家庭催促与人生节奏滞后 |
| `T13` | 四、生涯出路与个体应对策略 | 结业就业形势、公立/民营择业与职业前景 | 医院靠招规培生省钱缩招、留院难、同等对待、转民营继续行医、在职博或AI替代 |
| `T14` | 四、生涯出路与个体应对策略 | 参培报考、学制轨道与选科策略权衡 | 规培报考简历/复试选拔、专硕vs学硕、社培vs委培、二战vs规培、选科及中外对比 |
| `T15` | 四、生涯出路与个体应对策略 | 规培期内自保调适：摸鱼划水、重研轻临与维权 | 少揽活、按时下班、花钱替班卖班、保科研混临床、向教学科/省厅投诉或曝光 |
| `T16` | 四、生涯出路与个体应对策略 | 中途退培、解约违约金纠纷与离开临床转行 | 办理退培及重入流程、退国补/违约金赔偿诉讼、三年禁培、彻底弃医转行药企/考公等 |
| `T99` | 四、生涯出路与个体应对策略 | 其他规培相关内容（上方18项均不贴合时选此项） | 确属规培范畴但上方均无法覆盖时勾选（如纯回家路上风景vlog），简写备注 |

### Part C. Deterministic LLM Inference Parameters, Label-First Prompt Template, and GBNF JSON Schema
- **Inference & Decoding Configuration**: All local open-weights checkpoints were executed via `llama.cpp` (`llama-server` HTTP API; `PolyStrata` / `Strata` CUDA backend on `sm_120` NVIDIA RTX PRO 6000 Blackwell 96 GB GPUs for MoE checkpoints) with deterministic greedy decoding (`temperature = 0.0`, `top_p = 1.0`, `seed = 20261202`), context window `8,192` tokens (`4,096` max output tokens for bounded-reasoning arms; `1,024` max output tokens for non-thinking single-unit calls), single-pass deterministic execution (`n_runs = 1` per checkpoint; prompt option-order reversal tested separately on all 320 test items), and grammar-constrained JSON output (`response_format = json_schema` compiled to GBNF).
- **System Prompt & Post-Text Gatekeeper Structure**: Each inference call presented (1) the full `Q1–Q6` single-choice operational definitions and `T01–T18 + T99` discriminators from Part A and Part B; (2) the target de-identified unit text preceded by an optional parent-thread title/context banner marked strictly as background context; (3) a five-point post-text exclusion and anti-extrapolation gatekeeper reiterating that didactic teaching, commercial/recruitment promotions, nursing-only or attending-only posts, context-insufficient snippets, and unstated personal tracks must not be inferred beyond explicit text cues; and (4) a strict label-first JSON schema ordering (`unit_id` → `Q1` → `Q2` → `Q3` → `Q4` → `Q5` → `has_irony` → `Q6` → `themes` [1–4 codes for included units; empty array otherwise] → `evidence_span` [≤20 characters]).

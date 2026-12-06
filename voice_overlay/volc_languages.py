# Source and target codes published for 豆包同声传译 2.0 (S2T).
LANGUAGES = (
    ("中文", "zh"), ("英语", "en"), ("日语", "ja"), ("韩语", "ko"),
    ("法语", "fr"), ("德语", "de"), ("西班牙语（墨西哥）", "es"), ("葡萄牙语（巴西）", "pt"),
    ("俄语", "ru"), ("阿拉伯语", "ar"), ("印尼语", "id"), ("泰语", "th"),
    ("越南语", "vi"), ("意大利语", "it"), ("荷兰语", "nl"), ("罗马尼亚语", "ro"),
    ("波兰语", "pl"), ("捷克语", "cs"), ("斯洛伐克语", "sk"), ("保加利亚语", "bg"),
    ("乌克兰语", "uk"), ("立陶宛语", "lt"), ("拉脱维亚语", "lv"), ("希腊语", "el"),
    ("爱尔兰语", "ga"), ("加泰罗尼亚语", "ca"), ("冰岛语", "is"), ("丹麦语", "da"),
    ("瑞典语", "sv"), ("挪威语", "no"), ("芬兰语", "fi"), ("爱沙尼亚语", "et"),
    ("匈牙利语", "hu"), ("马来语", "ms"), ("菲律宾语", "fil"), ("土耳其语", "tr"),
    ("波斯语", "fa"), ("印地语", "hi"), ("乌尔都语", "ur"), ("孟加拉语", "bn"),
    ("旁遮普语", "pa"), ("哈萨克语", "kk"), ("乌兹别克语", "uz"), ("阿塞拜疆语", "az"),
    ("缅甸语", "my"), ("高棉语", "km"), ("爪哇语", "jv"), ("斯瓦希里语", "sw"),
)
DIALECTS = (
    ("粤语", "yue-CN"), ("上海话", "sh-CN"), ("闽南语", "nan"), ("兰银官话", "lany"),
    ("客家话", "hak"), ("中原官话", "shaanxi"), ("冀鲁官话", "jilu"), ("江淮官话", "jlua"), ("四川话", "sc"),
)
AUTOMATIC = (("自动检测中英", "auto"), ("中英自动互译", "zhen"))
SOURCES = LANGUAGES + DIALECTS + AUTOMATIC


def target_choices(source: str) -> tuple[tuple[str, str], ...]:
    if source == "zhen":
        return (("中英自动互译", "zhen"),)
    available = LANGUAGES if source in {"zh", "en"} else LANGUAGES[:2]
    return tuple((name, code) for name, code in available if code != source)


def valid_pair(source: str, target: str) -> bool:
    return any(code == source for _, code in SOURCES) and any(code == target for _, code in target_choices(source))

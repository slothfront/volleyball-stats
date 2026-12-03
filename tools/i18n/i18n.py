"""英語の辞書の道具（2026-12-03）。
  python3 tools/i18n/i18n.py missing  … index.html の日本語のかけらのうち、辞書に無いものを出す（足す訳は overrides.json へ）
  python3 tools/i18n/i18n.py inject   … en.json＋overrides.json を index.html の I18N_EN に書き込む
"""
import json, re, sys, os
D = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(D))
HTML = os.path.join(ROOT, 'index.html')
def atoms():
    s = open(HTML, encoding='utf-8').read().split('/*I18N-DICT-START*/')[0].replace('\\n', ' ')
    s = re.sub(r'<!--.*?-->', '', s, flags=re.S); s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
    s = re.sub(r'(^|[\s;{}(),])//[^\n]*', r'\1', s)
    JP = r'぀-ヿ㐀-鿿！-｠　-〿←-⇿■-◿ー'
    seg = re.compile(r'[' + JP + r'0-9A-Za-z ・／/\-+×%＋−〜~().:!?,★☆◯○●△▲▼↑↓→←①-⑳Ⅰ-ⅿ]*[぀-ヿ㐀-鿿][' + JP + r'0-9A-Za-z ・／/\-+×%＋−〜~().:!?,★☆◯○●△▲▼↑↓→←①-⑳]*')
    out = set()
    for m in seg.finditer(s):
        t = m.group(0).strip(' .,:()-/')
        if re.search(r'[぀-ヿ㐀-鿿]', t): out.add(t)
    return out
def merged():
    d = json.load(open(os.path.join(D, 'en.json'), encoding='utf-8'))
    d.update(json.load(open(os.path.join(D, 'overrides.json'), encoding='utf-8'))); return d
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'missing'
    if cmd == 'missing':
        miss = sorted(atoms() - set(merged())); print(json.dumps(miss, ensure_ascii=False, indent=0)); print(len(miss), 'missing', file=sys.stderr)
        sys.exit(1 if miss else 0)
    if cmd == 'inject':
        d = merged(); s = open(HTML, encoding='utf-8').read()
        lit = json.dumps(d, ensure_ascii=False, indent=0, sort_keys=True)
        s2, n = re.subn(r'const I18N_EN = \{.*?\n\};', lambda m: 'const I18N_EN = ' + lit + ';', s, count=1, flags=re.S)
        assert n == 1; open(HTML, 'w', encoding='utf-8').write(s2); print('entries', len(d))

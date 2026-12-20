"""アプリで撮った「並びの写真」から立ち位置（m）を出し、アプリに取り込めるJSONにする（2026-12-20）。
動かすのはフジ子（Claude Code）。アプリ本体には入らない。

流れ：
  1. court   … 写真どうしを背景（壁・天井・線）で重ね合わせる→中央値で選手を消す→court_detectでコートを1回見つける
                →写真ごとの「写真の点→コートのm」を court.json に。確かめ用の絵 court_check.jpg（中央値にコートの格子）
  2. prompt  … Geminiに渡す頼み（選手の囲み・背番号・リベロ）を書き出す（呼ぶのは sub-brain の gemini.py ask --file）
  3. build   … Geminiの答え（box_2d）の足元をコートのmに直し、pos の出来事にして return_*.json を作る
                →アプリの「バックアップから戻す」で取り込むと、もうある記録に立ち位置が足される

  python3 photo_pos.py court  <scout.json> <写真のフォルダ> [--out 出力フォルダ] [--corners 'x,y;x,y;x,y;x,y']
  python3 photo_pos.py prompt <scout.json> [--uniform '紺']
  python3 photo_pos.py build  <scout.json> <出力フォルダ> --boxes gemini答え.json [--half auto|near|far]

座標はアプリと同じ：x＝記録するチームのエンドライン0→ネット9、y＝記録するチームの選手から見て左0→右9。
--corners は手で角を入れるとき（基準の写真＝court.jsonのrefの画素で、エンドラインの左・右・センターラインの右・左の順。
「左右」は写真の左右）。
"""
import sys, os, json, glob, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import court_detect as cd


def load_scout(p):
    j = json.load(open(p, encoding='utf-8'))
    sc = j['scouts'][0]; ph = j.get('photos') or []
    return j, sc, ph


# ---------- 1. 重ね合わせ ----------
def feats(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(6000)
    return orb.detectAndCompute(g, None)


def align(ref_f, img_f, min_inl=60):
    """img → ref の射影変換（背景の特徴点）。合わなければ None"""
    k1, d1 = ref_f; k2, d2 = img_f
    if d1 is None or d2 is None: return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for m in bf.knnMatch(d2, d1, k=2):
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance: good.append(m[0])
    if len(good) < min_inl: return None, len(good)
    src = np.float32([k2[m.queryIdx].pt for m in good]); dst = np.float32([k1[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    n = int(inl.sum()) if inl is not None else 0
    return (H if n >= min_inl else None), n


def groups(imgs):
    """同じ場所から撮った写真の組に分ける。各組の基準＝まん中の写真"""
    F = [feats(im) for im in imgs]; left = list(range(len(imgs))); out = []
    while left:
        ref = left[len(left) // 2]; g = {ref: np.eye(3)}
        for i in left:
            if i == ref: continue
            H, n = align(F[ref], F[i])
            if H is not None: g[i] = H
        out.append((ref, g)); left = [i for i in left if i not in g]
    return out


def court_from(ref_img, warped, out_dir, tag, corners=None):
    Hh, W = ref_img.shape[:2]
    if corners:
        pts = [tuple(map(float, c.split(','))) for c in corners.split(';')]
        # 手で入れた角：エンド左・右・センター右・左（写真の左右）。手前のエンド＝Y0・センター＝Y9
        Hc = cd.homog([(0, 0), (9, 0), (9, 9), (0, 9)], pts)
        return np.array(Hc, float), {'how': 'corners'}
    med = np.median(np.stack(warped), axis=0).astype(np.uint8)
    mp = os.path.join(out_dir, f'median_{tag}.jpg'); cv2.imwrite(mp, med)
    r = cd.detect([mp], os.path.join(out_dir, f'detect_{tag}.jpg'))
    return np.array(r['H'], float), {k: v for k, v in r.items() if k not in ('H', 'tops')}


def draw_grid(img, Hc, col=(255, 80, 30)):
    im = img.copy()
    P = lambda x, y: tuple(int(round(v)) for v in cd_apply(Hc, x, y))
    for y in (0, 6, 9, 12, 18): cv2.line(im, P(0, y), P(9, y), col, 2 if y in (0, 9, 18) else 1, cv2.LINE_AA)
    for x in (0, 9): cv2.line(im, P(x, 0), P(x, 18), col, 2, cv2.LINE_AA)
    for x in range(1, 9): cv2.line(im, P(x, 0), P(x, 18), (255, 255, 255), 1, cv2.LINE_AA)
    return im


def cd_apply(H, x, y):
    p = H @ [x, y, 1.0]; return p[:2] / p[2]


def cmd_court(a):
    j, sc, ph = load_scout(a.json)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.json)), 'pos_out'); os.makedirs(out, exist_ok=True)
    have = [m for m in ph if os.path.exists(os.path.join(a.dir, m['file']))]
    if not have: sys.exit('写真が見つかりません（JSONの photos の file 名で探しています）')
    imgs = [cv2.imread(os.path.join(a.dir, m['file'])) for m in have]
    res = {'photos': {}, 'groups': []}
    for gi, (ref, g) in enumerate(groups(imgs)):
        ref_img = imgs[ref]; Hh, W = ref_img.shape[:2]
        warped = [cv2.warpPerspective(imgs[i], H, (W, Hh)) for i, H in g.items()]
        tag = f'g{gi + 1}'
        if len(warped) < 4 and not a.corners:
            print(f'{tag}: 写真が{len(warped)}枚＝中央値で選手を消すには少ない（4枚以上）。--corners で角を入れるか、手で取る', file=sys.stderr)
        try:
            Hc, info = court_from(ref_img, warped, out, tag, a.corners)
        except Exception as e:
            print(f'{tag}: コートが見つかりません（{e}）', file=sys.stderr); continue
        cv2.imwrite(os.path.join(out, f'court_check_{tag}.jpg'), draw_grid(np.median(np.stack(warped), axis=0).astype(np.uint8), Hc))
        res['groups'].append({'tag': tag, 'ref': have[ref]['file'], 'n': len(g), 'info': info, 'H_court_to_ref': Hc.tolist()})
        for i, H in g.items():
            # 写真の点 → 基準の写真 → コート
            Himg2court = np.linalg.inv(Hc) @ H
            res['photos'][have[i]['file']] = {'group': tag, 'H_img_to_court': Himg2court.tolist(), 'size': [imgs[i].shape[1], imgs[i].shape[0]]}
            cv2.imwrite(os.path.join(out, f'grid_{os.path.splitext(have[i]["file"])[0]}.jpg'), draw_grid(imgs[i], np.linalg.inv(Himg2court)))
        print(f'{tag}: 写真{len(g)}枚・基準 {have[ref]["file"]}・{info}')
    json.dump(res, open(os.path.join(out, 'court.json'), 'w'), ensure_ascii=False, indent=1)
    print('→', os.path.join(out, 'court.json'), '（court_check_*.jpg と grid_*.jpg で線が合っているか目で確かめる）')


# ---------- 2. Geminiへの頼み ----------
def cmd_prompt(a):
    j, sc, ph = load_scout(a.json)
    team = sc.get('team') or '記録するチーム'
    uni = f'{team}のユニフォームは「{a.uniform}」。' if a.uniform else ''
    nums = '・'.join(str(n) for n in (sc.get('nums') or []))
    print(f'''各画像はバレーボールの試合を観客席から撮った写真です（同じ場所から撮ったもの）。{uni}
画像の順に、JSONだけで答えてください。説明の文は要りません。
{{"images":[{{"i":1,"team_half":"near|far（{team}がいるのは、カメラに近い側のコートか遠い側か）",
 "players":[{{"no":"背番号（はっきり読めるときだけ。読めなければ null）","libero":true/false,"box_2d":[ymin,xmin,ymax,xmax]}}]}}]}}
決まり：
- players は{team if a.uniform else 'カメラに近い側のコート'}の選手だけ（ふつう6人）。ベンチ・審判・ボール拾い・相手チームは入れない。
- box_2d は画像を1000×1000として、頭から足元（靴の底）まで囲む。足元が隠れていても、床に立っている位置まで囲む。
- libero はほかの選手と色のちがう服の人。
- 背番号の候補：{nums or '不明'}。読めないものを推測で埋めない。''')


# ---------- 3. 立ち位置にする ----------
def half_frame(H_c2i, Y_e):
    """記録するチームのエンド Y_e（0か18）から見た、アプリの座標への直し方"""
    A = cd_apply(H_c2i, 4.5, Y_e); B = cd_apply(H_c2i, 4.5, 9.0)
    v = B - A; L = np.array([v[1], -v[0]])   # 画面（y下向き）で、vの向きに歩く人の左
    X0 = cd_apply(H_c2i, 0, (Y_e + 9) / 2) - cd_apply(H_c2i, 4.5, (Y_e + 9) / 2)
    left_is_x0 = float(X0 @ L) > 0
    def f(X, Y):
        return abs(Y - Y_e), (X if left_is_x0 else 9 - X)
    return f


def cmd_build(a):
    j, sc, ph = load_scout(a.json)
    C = json.load(open(os.path.join(a.out, 'court.json'), encoding='utf-8'))
    G = json.load(open(a.boxes, encoding='utf-8'))
    imgs = G.get('images', G) if isinstance(G, dict) else G
    order = [m for m in ph if m['file'] in C['photos']]
    if len(imgs) != len(order): print(f'注意：Geminiの答え {len(imgs)}枚・写真 {len(order)}枚（順に対応させます）', file=sys.stderr)
    ev, rows = [], []
    for m, g in zip(order, imgs):
        c = C['photos'][m['file']]; Hic = np.array(c['H_img_to_court']); W, Hh = c['size']; Hci = np.linalg.inv(Hic)
        feet = []
        for p in g.get('players', []):
            b = p.get('box_2d')
            if not b or len(b) != 4: continue
            px, py = (b[1] + b[3]) / 2 / 1000 * W, b[2] / 1000 * Hh
            X, Y = cd_apply(Hic, px, py); feet.append((X, Y, p))
        if not feet: continue
        # どちらのコートか：near/far の指定 → 足元の多い側
        if a.half in ('near', 'far') or g.get('team_half') in ('near', 'far'):
            hf = a.half if a.half in ('near', 'far') else g['team_half']
            near0 = cd_apply(Hci, 4.5, 0)[1] > cd_apply(Hci, 4.5, 18)[1]   # Y0のエンドの方が写真の下＝近い
            Y_e = 0 if (hf == 'near') == near0 else 18
        else:
            Y_e = 0 if sum(1 for X, Y, _ in feet if Y < 9) >= len(feet) / 2 else 18
        f = half_frame(Hci, Y_e)
        pl = []
        for X, Y, p in feet:
            x, y = f(X, Y)
            if not (-2 <= x <= 10.5 and -2 <= y <= 11): continue   # コートから大きく外れた＝別のコートの人・審判
            o = {'x': round(x, 2), 'y': round(y, 2)}
            if p.get('no'): o['n'] = str(p['no'])
            if p.get('libero'): o['lib'] = True
            pl.append(o)
        if not pl: continue
        sit = 'rec' if m.get('serv') == 'o' else 'serve'
        e = {'k': 'pos', 'sit': 'rec', 'p1': m.get('p1'), 'pl': pl, 't': m['t'] + 1, 'src': 'photo', 'photo': m['file']}
        if sit != 'rec': e['note'] = '記録するチームのサーブのとき'
        ev.append(e); rows.append((m['file'], m.get('set'), m.get('p1'), sit, len(pl)))
    # サーブのときの並びは作戦シートのサーブレシーブに混ぜない
    ev_rec = [e for e in ev if 'note' not in e]
    out = {'kind': 'scout', 'app': 'Track every point', 'exportedAt': __import__('datetime').datetime.now().isoformat(),
           'scouts': [{k: sc[k] for k in sc if k != 'ev'} | {'ev': ev_rec}]}
    stamp = __import__('datetime').datetime.now().strftime('%y%m%d_%H%M%S')
    op = os.path.join(a.out, f'return_{stamp}.json'); json.dump(out, open(op, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for r in rows: print('  %s 第%sセット P1 #%s %s %d人' % r)
    print(f'→ {op}（サーブレシーブ {len(ev_rec)}枚・サーブのときで外した {len(ev) - len(ev_rec)}枚）')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('court'); c.add_argument('json'); c.add_argument('dir'); c.add_argument('--out'); c.add_argument('--corners')
    p = sp.add_parser('prompt'); p.add_argument('json'); p.add_argument('--uniform')
    b = sp.add_parser('build'); b.add_argument('json'); b.add_argument('out'); b.add_argument('--boxes', required=True); b.add_argument('--half', default='auto')
    a = ap.parse_args()
    {'court': cmd_court, 'prompt': cmd_prompt, 'build': cmd_build}[a.cmd](a)

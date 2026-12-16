"""Make a short Chinese visual explanation with real RGB-D readouts and no new fitting."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
from pathlib import Path
from subprocess import Popen, PIPE
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from experiments.v3_video_compare import ffmpeg, verify

BG = '#0B1D2A'
PANEL = '#152E40'
WHITE = '#F0F6F7'
MUTED = '#B1C7D2'
AQUA = '#57E4C5'
RED = '#FF5C59'
BLUE = '#67ADFF'
GOLD = '#FFD16D'
WIDTH, HEIGHT = 1440, 810
FRAMES = 12
ORDER = ['3_long_office_household', '1_desk', '2_desk', '1_desk2', '2_xyz', '1_xyz', '1_room']


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def panel(a, header):
    im = Image.new('RGB', (WIDTH, HEIGHT), BG)
    pen = ImageDraw.Draw(im)
    @lru_cache(None)
    def font(n, bold):
        return ImageFont.truetype(str(a.bold if bold else a.font), n)
    def put(x, y, msg, n=26, color=WHITE, bold=False, anchor='lm'):
        pen.text((x, y), msg, font=font(n, bold), fill=color, anchor=anchor)
    put(40, 39, 'SplatGain    /    v3', 23, AQUA, True)
    put(1400, 39, header, 22, MUTED, anchor='rm')
    pen.line((40, 71, 1400, 71), fill='#345060', width=2)
    return im, pen, put


def summary(a, first, last, close):
    im, pen, put = panel(a, 'TUM 真实 RGB-D    /    7 段等权    /    287 个可评分视角')
    put(42, 134, '改进在哪里？把虚假的近处表面减掉。' if not close else '精度提高了，代价是漏掉了更多表面。', 46, WHITE, True)
    put(44, 205, '固定同一条自估相机轨迹和高斯数量，对建好的地图再优化 32 步。', 28, MUTED)
    for j, (col, desc, rule, unit) in enumerate([
            ('hit_l1_cm','平均深度误差','只计算地图和相机都有深度的位置',' cm'),
            ('near_pct','表面偏近超过 10 厘米','越低越好','%'),
            ('ok2_pct','深度误差在 2 厘米内','越高越好','%'),
            ('miss_pct','地图漏面','相机测到了，地图没画出来','%')]):
        x, y = 42+(j%2)*690, 250+(j//2)*210
        pen.rounded_rectangle((x, y, x+666, y+193), 16, fill=PANEL)
        put(x+24,y+37,desc,28,WHITE,True)
        put(x+24,y+103,f'{float(first[col]):.2f}{unit}',44,MUTED,True)
        put(x+296,y+102,'→',46,WHITE,True)
        put(x+368,y+103,f'{float(last[col]):.2f}{unit}',44,GOLD if j==3 else AQUA,True)
        put(x+24,y+161,rule,22,MUTED)
    if close:
        put(43, 711, '7 段的平均深度误差都降低了，只有 5 段的 2 厘米正确率提高。', 29, AQUA, True)
        put(43, 765, '这些是最终地图的结果。还没有证明专用 Transformer 更强，也没有在 NX 上实测。', 24, MUTED)
    else:
        put(43, 711, '先看真实画面和两张地图，再看红色区域有没有减少。', 30, AQUA, True)
        put(43, 765, '每段展示中间一个有效留出视角。单张画面的数字会与上面的七段平均值不同。', 24, MUTED)
    return im


def frame(a, scene, rows, arrays, mask):
    before, after = rows
    short = 'fr3/office' if scene.startswith('3_') else 'fr'+scene.replace('_','/')
    label = '开发空间' if scene.startswith('1_') else '训练空间'
    im, pen, put = panel(a, f"{short}   /   {label}    ·    留出视角 #{before['index']}    ·    {ORDER.index(scene)+1} / 7")
    def percent(r, k):
        return 100*int(r[k])/int(r['valid'])
    if mask:
        put(41, 120, '红色越少，画得太近的地方越少', 38, WHITE, True)
        for x, c, word in [(785, RED, '偏近 > 10 cm'), (1012, BLUE, '偏远 > 10 cm'), (1250, GOLD, '漏面')]:
            pen.rounded_rectangle((x,110,x+22,132),4,fill=c)
            put(x+32,120,word,23)
    else:
        put(41, 120, '同一个视角，优化前后怎么看？', 38, WHITE, True)
        put(1399,120,f"两张地图各有 {int(before['points']):,} 个高斯", 25, MUTED, anchor='rm')
    positions = [40,500,960]
    bg = np.asarray(Image.fromarray(arrays['rgb']).convert('L'), dtype=float)
    for j, (left, key) in enumerate(zip(positions,['rgb','before','after'])):
        if not j:
            title = '相机实拍'
        else:
            title = '优化前' if j==1 else '优化后'
            if mask:
                title += f"    偏近 {percent(rows[j-1],'near'):.1f}%"
        put(left,181,title,28,AQUA if j==2 else WHITE,True)
        if j and mask:
            # Use the same camera intensity under BOTH masks to localize errors.
            m = arrays[key+'_mask']
            pixels = np.repeat((bg*.70+28)[:, :, None],3,axis=2).astype('uint8')
            pixels[m==0] = (28,42,53)
            pixels[m==1] = (255,209,109)
            pixels[m==3] = (255,92,89)
            pixels[m==4] = (103,173,255)
        else:
            pixels = arrays[key]
        im.paste(Image.fromarray(pixels).resize((440,330), Image.Resampling.LANCZOS),(left,208))
    for j, (k, name) in enumerate([('l1_cm','平均深度误差'),('ok2','2 厘米内正确率'),('far','画得过远'),('miss','地图漏面')]):
        x = 40+j*344
        def value(r):
            return float(r[k]) if not j else percent(r,k)
        def show(r):
            return f'{value(r):.1f}' + (' cm' if not j else '%')
        up = value(after)>value(before) if j==1 else value(after)<value(before)
        c = AQUA if up else GOLD
        if show(before)==show(after):
            c=MUTED
        pen.rounded_rectangle((x,566,x+328,687),12,fill=PANEL)
        put(x+18,596,name,22,MUTED)
        put(x+18,648,show(before)+' → '+show(after),27,c,True)
    put(40,731,'本帧  ·  灰色在 10 厘米内，暗底表示相机缺深度。' if mask else
        '本帧  ·  中间和右侧是算法实际渲染的画面。',23,WHITE)
    put(1400,731,'青绿数字表示改善，黄色数字表示退化。',22,MUTED,anchor='rm')
    put(40,777,'同一相机轨迹 C7   /   原融合与 D5 末图优化   /   同一限幅投影   /   离线回看',20,MUTED)
    return im


def build(a):
    a.output.mkdir(exist_ok=True,parents=True)
    macro = {r['arm']:r for r in read(a.results/'system/macro.csv')}
    rows = read(a.source/'views.csv')
    if len(rows) != 14:
        raise ValueError('need all seven scenes')
    movie = a.output/'SplatGain_37s.mp4'
    cmd=[ffmpeg(),'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1440x810',
         '-r',str(FRAMES),'-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p',
         '-crf','17','-movflags','+faststart',str(movie)]
    with Popen(cmd, stdin=PIPE) as proc:
        def emit(image, seconds):
            data=image.tobytes()
            for _ in range(int(seconds*FRAMES)):
                proc.stdin.write(data)
        cover=summary(a,macro['C7'],macro['C7_D5'],False)
        cover.save(a.output/'summary.png')
        emit(cover,4)
        for scene in ORDER:
            pair=[r for r in rows if r['scene']==scene]
            if [r['variant'] for r in pair] != ['before','after'] or pair[0]['points']!=pair[1]['points']:
                raise ValueError(scene)
            with np.load(a.source/(scene+'.npz'),allow_pickle=False) as arrays:
                emit(frame(a,scene,pair,arrays,False),1)
                overlay=frame(a,scene,pair,arrays,True)
                overlay.save(a.output/(scene+'.png'))
                emit(overlay,3)
        emit(summary(a,macro['C7'],macro['C7_D5'],True),5)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoder failed')
    info=verify(movie)
    assert info['frames']==37*FRAMES and info['seconds']==37
    print(info)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('source','output','font','bold'):
        p.add_argument('--'+k, type=Path,required=True)
    p.add_argument('--results',type=Path,default=Path('results/v3'))
    build(p.parse_args())

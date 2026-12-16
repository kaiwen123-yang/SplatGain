# Local Mandarin narration. No network calls or sensor data.
param(
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Voice = 'Microsoft Huihui Desktop',
    [int]$Rate = 3
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
[void](New-Item -ItemType Directory -Force -Path $Output)
$lines = @(
    '相机走过一间办公室，我们的系统能一边定位，一边更新三维地图。',
    '这轮最直观的进展，是跟得上，能拦住错误，也能更快地改图。',
    '先看这段真实画面。从第一百五十三对观测开始，旧版丢失了相机位置。',
    '新版找回了缺失的一百五十四个时刻。六百零五次输入，每次都有输出。',
    '再看房间里的长轨迹。白线是动捕参考，橙线是旧版，青线是新版。',
    '在相同的一千三百一十九个时刻，轨迹误差从二十一点八九厘米，降到十八点九三厘米。',
    '看桌面和显示器。左边是实拍，中间直接写入优化结果，右边先用过去的画面复核。',
    '三张画面用的是同一个视角。注意中间的桌面和物体轮廓。',
    '蓝色表示地图里的表面比实测远了十厘米以上。这里是同一时刻的深度检查。',
    '汇总十五个视角，过远率从百分之六十点一，降到百分之十一点八，回到原融合水平。',
    '网络提出的修改，可以等下一次观测再确认。已经写错的分裂，也能撤回。',
    '三十六次闭环试验中，有三千六百九十次后续跟踪，实际使用了改过的地图。',
    '我们让三种模型各跑三个随机种子，在四条真实序列上比较。',
    '几何模型比普通的注意力模型，平均少错三点二六毫米。十二组里面，有九组误差更低。',
    '再和普通融合比，两厘米以内的正确率提高了零点七八个百分点。',
    '但平均深度误差多了一点四毫米。保留细节和减少大误差，还需要同时做好。',
    '接下来是速度。我们给同一个网络两次完全相同的输入，一共核对了七十一次。',
    '决策耗时从四十二点一毫秒，降到五点四一毫秒。写回的地图完全一致。',
    '把时间从相机数据到达开始算。两百五十毫秒内送达的精修图，从三张增加到了十二张。',
    '总共各有一百四十四次机会。要让机器人稳定拿到最新地图，整条流程还得加速。',
    '这张表汇总了本轮的主要进展。跟踪恢复、错层拦截、计算提速，都有实测对照。',
    '网络的整体精度优势和机器人板端的实时表现，还需要进一步验证。'
)
$engine = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $engine.SelectVoice($Voice)
    $engine.Rate=$Rate
    $engine.Volume=94
    for ($i=0;$i -lt $lines.Length;$i++) {
        $file=Join-Path (Resolve-Path -LiteralPath $Output) ('{0:D2}.wav' -f $i)
        $engine.SetOutputToWaveFile($file)
        $engine.Speak($lines[$i])
        $engine.SetOutputToNull()
    }
    $lines | Set-Content -Encoding utf8 -LiteralPath (Join-Path $Output 'lines.txt')
} finally {
    $engine.Dispose()
}

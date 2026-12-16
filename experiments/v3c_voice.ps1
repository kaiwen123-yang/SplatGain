# Local Mandarin narration for the frozen SplatGain / GOFusion desk comparison.
param([Parameter(Mandatory=$true)][string]$Output,[string]$Voice='Microsoft Huihui Desktop')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
[void](New-Item -ItemType Directory -Force -Path $Output)
$lines = @(
  '同一间办公室，两套建图程序。左边是实拍，中间是我们的地图，右边是对照组。',
  '先盯住显示器和桌上的书。相机移动时，看看哪一边的轮廓更清楚。',
  '两边都用七十二张彩色和深度图，也用完全相同的相机轨迹。',
  '现在看到的是建好以后，从相同视角回看的画面。播放速度不代表建图速度。',
  '放大同一个区域，可以看到书本、线缆和桌边。两边都有模糊和重影。',
  '颜色误差很接近。衡量局部结构和感知差异的两个指标，我们稍好一些。',
  '现在看深度。青色表示误差在两厘米以内，红色表示表面偏近，蓝色表示偏远。',
  '十四个测试视角都没有参与建图。画面下方的数字，是当前视角的两厘米正确率。',
  '四轮平均下来，我们的深度误差约为七点三厘米，对照组约为十七点六厘米。',
  '只算两边都能画出来的地方，我们仍然少错十点二六厘米。',
  '同一张显卡，轮流运行。从程序启动到保存地图并退出，我们用了七点二七秒。',
  '对照组用了十四点四六秒。不过，地图建好以后，对方每帧渲染快约零点零五毫秒。',
  '我们的建图峰值显存少了约百分之十八，进程峰值内存少了约百分之三十。',
  '但我们的高斯数量多了约百分之五十六。更密的地图也有计算代价。',
  '这段实拍里，我们的深度更准，建图时间接近减半。两边的彩色画面还有提升空间。',
  '这次共用我们估计的相机轨迹。独立跟踪和机器人板端的胜负，还要单独验证。'
)
$engine=New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $engine.SelectVoice($Voice)
    $engine.Rate=3
    $engine.Volume=94
    for ($i=0;$i -lt $lines.Length;$i++) {
        $file=Join-Path (Resolve-Path -LiteralPath $Output) ('{0:D2}.wav' -f $i)
        $engine.SetOutputToWaveFile($file)
        $engine.Speak($lines[$i])
        $engine.SetOutputToNull()
    }
    $lines | Set-Content -LiteralPath (Join-Path $Output 'lines.txt') -Encoding utf8
} finally {
    $engine.Dispose()
}

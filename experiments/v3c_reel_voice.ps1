# Optional local Mandarin guide. Order follows the validated main sequence set.
param([Parameter(Mandatory=$true)][string]$Output,[string]$Voice='Microsoft Huihui Desktop')
$ErrorActionPreference='Stop'
[void](New-Item -ItemType Directory -Force -Path $Output)
Add-Type -AssemblyName System.Speech
$tracks=[ordered]@{
    '1_desk'=@(
        '左边是实拍，中间是我们的系统，右边是对照组。两套程序使用同一条相机轨迹，在同一张显卡上轮流建图。',
        '青色是两厘米以内。红色偏近，蓝色偏远，紫色表示地图缺失。')
    '1_xyz'=@(
        '换一条运动轨迹，再看同一间办公室。我们的建图用时较短，对照组的彩色画面得分更高。',
        '这段的深度差距相对小。我们的误差略低，对照组漏掉的表面更少。')
    '1_desk2'=@(
        '这段的原始轨迹中途失跟，双方都只有五十九张可用于建图。缺口保留在记录中。',
        '这里差距很大，但两边都缺了十九帧，只能说明这条不完整轨迹上的结果。')
    '1_room'=@(
        '房间里的这次转身很关键。右侧出现大面积空白，也能在对照程序自己保存的画面中找到。',
        '两边的平均误差都很高。要结合漏面一起看，不能只比较画出来的区域。')
    '2_xyz'=@(
        '第二个办公环境。两边都写入了四百五十二张图。我们的程序完成得更快，但占用的显存更多。',
        '我们的两厘米正确率超过六成。对照组在颜色和表面覆盖上更好。')
    '2_desk'=@(
        '这条轨迹有三百六十二个建图时刻。我们使用的高斯数量更多，建图耗时更短。',
        '五十四个有参考的视角上，对照组的平均深度误差比我们低四点一厘米。')
    '3_long_office_household'=@(
        '最后一条主对照是长办公室。两边接收相同的相机位姿，建图之后再从相同视角回看。',
        '这段我们的深度误差较低，对方的颜色更好。所有结果只代表同轨建图。')
}
$engine=New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $engine.SelectVoice($Voice)
    $engine.Volume=94
    foreach($key in $tracks.Keys) {
        for($i=0;$i -lt 2;$i++) {
            $engine.Rate=3
            $path=Join-Path (Resolve-Path -LiteralPath $Output) ("{0}_{1}.wav" -f $key,$i)
            $engine.SetOutputToWaveFile($path)
            $engine.Speak($tracks[$key][$i])
            $engine.SetOutputToNull()
        }
    }
} finally {
    $engine.Dispose()
}

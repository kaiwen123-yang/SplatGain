# Mandarin narration for the seven independently tracked TUM sequences.
param([Parameter(Mandatory=$true)][string]$Output,[string]$Voice='Microsoft Huihui Desktop')
$ErrorActionPreference='Stop'
[void](New-Item -ItemType Directory -Force -Path $Output)
Add-Type -AssemblyName System.Speech
$tracks=[ordered]@{
    '1_desk'=@(
        '这次两边各自定位和建图。左边是实拍，中间是自研系统，右边是使用虚拟右图的对照组。',
        '白线是动捕参考。青线是我们，金线是对方。对齐时不改变轨迹尺度。',
        '青色是两厘米以内。红色偏近，蓝色偏远，紫色是漏面。')
    '1_xyz'=@(
        '换到第二条路线。对方的跟踪器需要左右图像，我们只用当时的深度和彩色图来生成右图。',
        '在七百六十四个共同参考时刻，对方的轨迹误差更低。',
        '改成各自定位以后，这一段的地图深度精度也由对方领先。')
    '1_desk2'=@(
        '原来中途失去跟踪的这段路，现在双方都完成了七十八次建图。注意显示器和桌面。',
        '自研系统全程给出位姿，对方少了末尾三个时刻，但整体位置更准。',
        '这次两边都有完整的建图输入，对方的深度误差和漏面率更低。')
    '1_room'=@(
        '相机在房间里走了一圈。注意回头时，桌子和墙面有没有和最初的地图重合。',
        '这一次自研系统的首发轨迹更准确，但仍然有十八厘米左右的误差。',
        '两边平均深度误差都超过三十厘米，对方漏掉的表面更少。')
    '2_xyz'=@(
        '第二个办公环境。两边都写入四百五十二张图，这次我们的定位和深度都更准确。',
        '连续移动时，两套系统的首发轨迹误差都在两厘米左右。',
        '自研系统的两厘米正确率约为百分之五十九，对方约为百分之五十三。')
    '2_desk'=@(
        '这段桌面序列双方都用了五分钟左右。对方的总耗时包含约一百秒的输入适配。',
        '这里，对照组的轨迹误差更小。最终优化后，两边差距仍然存在。',
        '七十二个留出视角里有十八个缺少动捕。两边都用剩余的五十四个评分。')
    '3_long_office_household'=@(
        '最后一段是长办公室。两套程序都从头估计自己的相机轨迹，没有载入对方的定位结果。',
        '上面是首次输出的误差，下面是修订后的误差。比较位置时保留尺度偏差。',
        '这些结果来自同一台工作站。机器人板端的实时性仍需另外测量。')
}
$engine=New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $engine.SelectVoice($Voice)
    $engine.Volume=94
    $engine.Rate=3
    foreach($key in $tracks.Keys) {
        for($i=0;$i -lt 3;$i++) {
            $path=Join-Path (Resolve-Path -LiteralPath $Output) ("{0}_{1}.wav" -f $key,$i)
            $engine.SetOutputToWaveFile($path)
            $engine.Speak($tracks[$key][$i])
            $engine.SetOutputToNull()
        }
    }
} finally {
    $engine.Dispose()
}

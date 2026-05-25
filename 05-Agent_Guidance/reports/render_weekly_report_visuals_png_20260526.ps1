Add-Type -AssemblyName System.Drawing

$OutDir = Join-Path $PSScriptRoot "visuals_20260526"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Bg = [System.Drawing.ColorTranslator]::FromHtml("#F7F4EA")
$Ink = [System.Drawing.ColorTranslator]::FromHtml("#20302D")
$Muted = [System.Drawing.ColorTranslator]::FromHtml("#53615D")
$Panel = [System.Drawing.Color]::White
$Border = [System.Drawing.ColorTranslator]::FromHtml("#D9D1BF")
$Colors = @{
  0 = "#2F6B5F"
  1 = "#7AA95C"
  2 = "#D6A13D"
  3 = "#E07A3F"
  4 = "#C94D44"
  5 = "#7A2E3A"
}

function New-Font($Size, $Style = [System.Drawing.FontStyle]::Regular) {
  return [System.Drawing.Font]::new("Microsoft YaHei", $Size, $Style)
}

function Save-Canvas($Name, [scriptblock]$Draw) {
  $bmp = [System.Drawing.Bitmap]::new(1600, 960)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
  $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::ClearTypeGridFit
  $g.Clear($Bg)
  & $Draw $g
  $path = Join-Path $OutDir $Name
  $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
  $g.Dispose()
  $bmp.Dispose()
}

function Fill-RoundedRect($g, $brush, $x, $y, $w, $h, $r) {
  $path = [System.Drawing.Drawing2D.GraphicsPath]::new()
  $d = $r * 2
  $path.AddArc($x, $y, $d, $d, 180, 90)
  $path.AddArc($x + $w - $d, $y, $d, $d, 270, 90)
  $path.AddArc($x + $w - $d, $y + $h - $d, $d, $d, 0, 90)
  $path.AddArc($x, $y + $h - $d, $d, $d, 90, 90)
  $path.CloseFigure()
  $g.FillPath($brush, $path)
  $path.Dispose()
}

$titleFont = New-Font 34 ([System.Drawing.FontStyle]::Bold)
$bigFont = New-Font 30 ([System.Drawing.FontStyle]::Bold)
$labelFont = New-Font 19
$smallFont = New-Font 15
$valueFont = New-Font 19 ([System.Drawing.FontStyle]::Bold)
$titleBrush = [System.Drawing.SolidBrush]::new($Ink)
$mutedBrush = [System.Drawing.SolidBrush]::new($Muted)
$whiteBrush = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::White)
$borderPen = [System.Drawing.Pen]::new($Border, 2)

Save-Canvas "01_中文标签分布.png" {
  param($g)
  $g.DrawString("六级 COPD 标签分布", $titleFont, $titleBrush, 80, 55)
  $g.DrawString("来源：02-Data_Processed/labels.csv；总样本 13,343 人", $smallFont, $mutedBrush, 80, 110)
  $counts = @(6768, 1033, 4588, 392, 440, 122)
  $names = @("正常", "早期风险", "PRISm", "轻度", "中度", "重度")
  $max = ($counts | Measure-Object -Maximum).Maximum
  for ($i = 0; $i -lt 6; $i++) {
    $y = 200 + $i * 88
    $w = [Math]::Round(930 * $counts[$i] / $max)
    $g.DrawString(("Rank {0}：{1}" -f $i, $names[$i]), $labelFont, $titleBrush, 80, $y + 13)
    $brush = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($Colors[$i]))
    Fill-RoundedRect $g $brush 335 $y $w 50 10
    $pct = $counts[$i] / 13343 * 100
    $g.DrawString(("{0:N0} 人（{1:N1}%）" -f $counts[$i], $pct), $valueFont, $titleBrush, 355 + $w, $y + 12)
    $brush.Dispose()
  }
  $g.DrawString("说明：该图描述队列标签构成，不代表模型性能或临床风险推断。", $smallFont, $mutedBrush, 80, 890)
}

Save-Canvas "02_中文划分分布.png" {
  param($g)
  $g.DrawString("训练、验证、测试划分分布", $titleFont, $titleBrush, 80, 55)
  $g.DrawString("来源：aligned_labels.npy 与固定划分索引；三组索引互不重叠", $smallFont, $mutedBrush, 80, 110)
  $splitNames = @("训练集", "验证集", "测试集")
  $totals = @(5719, 1226, 1226)
  $rows = @(
    @(3458, 542, 1333, 157, 190, 39),
    @(741, 116, 286, 34, 40, 9),
    @(742, 116, 285, 34, 41, 8)
  )
  for ($r = 0; $r -lt 3; $r++) {
    $y = 230 + $r * 160
    $g.DrawString($splitNames[$r], $labelFont, $titleBrush, 80, $y + 22)
    $x = 255
    for ($rank = 0; $rank -lt 6; $rank++) {
      $w = [Math]::Round(1000 * $rows[$r][$rank] / $totals[$r])
      $brush = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($Colors[$rank]))
      $g.FillRectangle($brush, $x, $y, $w, 78)
      if ($w -gt 55) {
        $fmt = [System.Drawing.StringFormat]::new()
        $fmt.Alignment = [System.Drawing.StringAlignment]::Center
        $g.DrawString([string]$rows[$r][$rank], $smallFont, $whiteBrush, [System.Drawing.RectangleF]::new($x, $y + 27, $w, 30), $fmt)
        $fmt.Dispose()
      }
      $brush.Dispose()
      $x += $w
    }
    $g.DrawString(("{0:N0} 人" -f $totals[$r]), $valueFont, $titleBrush, 1280, $y + 23)
  }
  for ($rank = 0; $rank -lt 6; $rank++) {
    $lx = 255 + $rank * 160
    $brush = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($Colors[$rank]))
    $g.FillRectangle($brush, $lx, 735, 24, 24)
    $g.DrawString(("Rank {0}" -f $rank), $smallFont, $mutedBrush, $lx + 35, 730)
    $brush.Dispose()
  }
  $g.DrawString("关注点：Rank 5 在测试集中仅 8 人，正式建模必须报告逐类召回率。", $smallFont, $mutedBrush, 80, 890)
}

Save-Canvas "03_中文数据产物概览.png" {
  param($g)
  $g.DrawString("数据产物与三模态对齐概览", $titleFont, $titleBrush, 80, 55)
  $g.DrawString("来源：02-Data_Processed 下的标签、模态矩阵和对齐矩阵", $smallFont, $mutedBrush, 80, 110)
  $cards = @(
    @("标签", "13,343 人", "六级 COPD 状态"),
    @("临床表格", "13,343 × 107", "问卷、体测、实验室"),
    @("肺功能波形", "13,343 × 2 × 1200", "容量与流速双通道"),
    @("口腔微生物", "8,171 × 186", "CLR、Alpha、PCoA"),
    @("三模态交集", "8,171 人", "按 SEQN 显式对齐")
  )
  for ($i = 0; $i -lt $cards.Count; $i++) {
    $x = 80 + ($i % 3) * 480
    $y = 220 + [Math]::Floor($i / 3) * 250
    $panelBrush = [System.Drawing.SolidBrush]::new($Panel)
    Fill-RoundedRect $g $panelBrush $x $y 410 170 16
    $g.DrawRectangle($borderPen, $x, $y, 410, 170)
    $g.DrawString($cards[$i][0], $labelFont, $titleBrush, $x + 34, $y + 34)
    $g.DrawString($cards[$i][1], $bigFont, $titleBrush, $x + 34, $y + 83)
    $g.DrawString($cards[$i][2], $smallFont, $mutedBrush, $x + 34, $y + 132)
    $panelBrush.Dispose()
  }
  $g.DrawString("说明：当前已完成工程级数据准备；模型效果尚未运行，不能报告性能结论。", $smallFont, $mutedBrush, 80, 890)
}

$titleBrush.Dispose()
$mutedBrush.Dispose()
$whiteBrush.Dispose()
$borderPen.Dispose()
$titleFont.Dispose()
$bigFont.Dispose()
$labelFont.Dispose()
$smallFont.Dispose()
$valueFont.Dispose()

Write-Host "Generated PNG visuals in: $OutDir"


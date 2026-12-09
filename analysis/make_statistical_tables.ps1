$stats = Import-Csv (Join-Path $PSScriptRoot '..\results\paired_bootstrap_holm.csv')
$lines = [System.Collections.Generic.List[string]]::new()
foreach ($dataset in @('facebook','asr')) {
  $label = if ($dataset -eq 'facebook') { 'Facebook comments' } else { 'YouTube ASR transcripts' }
  $lines.Add('\begin{table*}[!t]')
  $lines.Add('\centering')
  $lines.Add("\caption{Paired-bootstrap change in CER relative to the unchanged input on $label. Negative values favor the model. Holm correction is applied within the zero-shot and fine-tuned comparison families separately.}")
  $lines.Add("\label{tab:bootstrap-$dataset}")
  $lines.Add('\scriptsize')
  $lines.Add('\begin{tabular}{p{0.47\textwidth}p{0.31\textwidth}rr}')
  $lines.Add('\toprule')
  $lines.Add('Evaluation condition & Model--prompt & $\Delta$CER [95\% CI] & $p_{\mathrm{Holm}}$ \\')
  $lines.Add('\midrule')
  foreach ($r in ($stats | Where-Object Dataset -eq $dataset | Sort-Object Prompt,Run)) {
    $condition = switch ($r.Prompt) { 'zero-shot' {'zero-shot'} 'default' {'fine-tuned, default'} default {'fine-tuned, source-specific'} }
    $run = $r.Run -replace '^eval-','' -replace '^(facebook|asr)-test-',''
    $delta = ([double]$r.DeltaCER).ToString('0.0000',[cultureinfo]::InvariantCulture)
    $lo = ([double]$r.Lo).ToString('0.0000',[cultureinfo]::InvariantCulture)
    $hi = ([double]$r.Hi).ToString('0.0000',[cultureinfo]::InvariantCulture)
    $p = ([double]$r.HolmP).ToString('0.0000',[cultureinfo]::InvariantCulture)
    $lines.Add("$condition & \texttt{$run} & $delta [$lo, $hi] & $p \\")
  }
  $lines.Add('\bottomrule')
  $lines.Add('\end{tabular}')
  $lines.Add('\end{table*}')
  $lines.Add('')
}
$target = Join-Path $PSScriptRoot '..\results\paired_bootstrap_tables.tex'
[System.IO.File]::WriteAllLines($target,$lines,[System.Text.UTF8Encoding]::new($false))
Write-Host "Yazıldı: $target"

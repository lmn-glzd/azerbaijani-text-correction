$root = Join-Path $PSScriptRoot '..\runs'
$rows = [System.Collections.Generic.List[object]]::new()
foreach ($group in @(
  @{Root=(Join-Path $root 'finetuned\results'); Mode='fine-tuned'},
  @{Root=(Join-Path $root 'zeroshot\runs'); Mode='zero-shot'}
)) {
  foreach ($file in Get-ChildItem $group.Root -Recurse -Filter 'vllm.log') {
    $dir = $file.Directory.Name
    if ($group.Mode -eq 'fine-tuned') {
      if ($dir -notmatch '^eval-(.+)-(facebook|asr)-(.+)$') { continue }
      $model = $Matches[1]; $source = $Matches[2]; $prompt = $Matches[3]
      if ($prompt -eq $source) { $prompt = 'source-specific' }
    } else {
      if ($dir -notmatch '^(facebook|asr)-test-(.+)$') { continue }
      $source = $Matches[1]; $model = $Matches[2]; $prompt = 'zero-shot'
    }
    $head = Get-Content -LiteralPath $file.FullName -Encoding utf8 -TotalCount 20
    $modelLine = $head | Where-Object { $_ -match '\bmodel\s+[^\s]+' } | Select-Object -First 1
    $checkpoint = if ($modelLine) { [regex]::Match($modelLine,'\bmodel\s+([^\s]+)').Groups[1].Value } else { 'not recorded' }
    $revision = 'not recorded'
    $engineLine = Select-String -LiteralPath $file.FullName -Encoding utf8 -Pattern 'Initializing a V1 LLM engine' | Select-Object -First 1
    if ($engineLine -and $engineLine.Line -match 'revision=([^,\s]+)') { $revision = $Matches[1] }
    $rows.Add([pscustomobject]@{Model=$model; Evaluation=$group.Mode; Dataset=$source; Prompt=$prompt; Checkpoint=$checkpoint; Revision=$revision; Run=$dir})
  }
}
$target = Join-Path $PSScriptRoot '..\results\checkpoint_revisions.csv'
$rows | Sort-Object Evaluation,Dataset,Model,Prompt | Export-Csv -LiteralPath $target -NoTypeInformation -Encoding UTF8
Write-Host "Yazıldı: $target ($($rows.Count) run qeydi)"

$metricsPath = Join-Path $PSScriptRoot '..\results\archive_metrics_paper_views.csv'
$metrics = Import-Csv -LiteralPath $metricsPath
$sb = [System.Text.StringBuilder]::new()
function F4($x) { return ([double]$x).ToString('0.0000',[cultureinfo]::InvariantCulture) }
function F1($x) { return ([double]$x).ToString('0.0',[cultureinfo]::InvariantCulture) }
function Get-ModelName($run) {
  if ($run.StartsWith('eval-')) { return ($run -replace '^eval-','' -replace '-(facebook|asr)-(facebook|asr|default)$','') }
  if ($run.StartsWith('facebook-test-')) { return ($run -replace '^facebook-test-','') }
  return ($run -replace '^asr-test-','')
}
function Add-RunTable($dataset,$promptValue,$caption,$label) {
  [void]$sb.AppendLine('\begin{table*}[!t]')
  [void]$sb.AppendLine('\centering')
  [void]$sb.AppendLine("\caption{$caption}")
  [void]$sb.AppendLine("\label{$label}")
  [void]$sb.AppendLine('\resizebox{\textwidth}{!}{%')
  [void]$sb.AppendLine('\begin{tabular}{llrrrrrr}')
  [void]$sb.AppendLine('\toprule')
  [void]$sb.AppendLine('Model & Prompt & CER & WER & Exact (\%) & Improved (\%) & Worsened (\%) & Preserved unchanged (\%) \\')
  [void]$sb.AppendLine('\midrule')
  $rows = $metrics | Where-Object { $_.Dataset -eq $dataset -and $_.Prompt -eq $promptValue } | Sort-Object Run
  foreach($r in $rows) {
    $model=Get-ModelName $r.Run
    $prompt=if($r.Prompt -eq 'zero-shot'){'zero-shot'}elseif($r.Prompt -eq 'default'){'default'}else{'source-specific'}
    $line='{0} & {1} & {2} & {3} & {4} & {5} & {6} & {7} \\' -f $model,$prompt,(F4 $r.CER),(F4 $r.WER),(F1 ([double]$r.ExactRate*100)),(F1 ([double]$r.ImprovedRate*100)),(F1 ([double]$r.WorsenedRate*100)),(F1 ([double]$r.UnchangedPreservation*100))
    [void]$sb.AppendLine($line)
  }
  [void]$sb.AppendLine('\bottomrule')
  [void]$sb.AppendLine('\end{tabular}}')
  [void]$sb.AppendLine('\end{table*}')
  [void]$sb.AppendLine()
}
[void]$sb.AppendLine('\section{Results}')
[void]$sb.AppendLine('\label{sec:results}')
[void]$sb.AppendLine('The reported evaluation contains 52 fine-tuned model--source--prompt conditions and 26 zero-shot runs. The archived prediction bundle covers the original 48 fine-tuned and 26 zero-shot runs; four added default-prompt conditions are represented by aggregate metrics only, without example-level files in the archive. Each condition uses 6,932 Facebook examples or 21,114 YouTube ASR transcript segments. Facebook metrics use raw text; ASR metrics use NFC-normalized, lowercased text with punctuation replaced by spaces and whitespace collapsed. CER and WER are corpus-level edit rates. Improved and worsened rates are the percentages of examples for which a prediction has a smaller or larger character edit distance to the reference than the unchanged input. The preserved-unchanged column is measured on 299 Facebook examples and 4,973 ASR examples whose input matches the reference in the relevant evaluation view. These source-specific views should not be compared directly across datasets.')
[void]$sb.AppendLine()
[void]$sb.AppendLine('The unchanged-input CER is 0.1953 on Facebook and 0.0569 on ASR transcripts. Across the evaluated zero-shot models, Gemma4-31B has the lowest CER on both sources (0.0653 and 0.0358, respectively). Among the fine-tuned configurations, the lowest observed CER is 0.0506 on Facebook (Qwen3.5-9B, default prompt) and 0.0183 on ASR transcripts (Qwen3.5-27B, source-specific prompt). These are descriptive point estimates; the tables report every evaluated prompt condition.')
[void]$sb.AppendLine()
[void]$sb.AppendLine('\subsection{Zero-Shot Results}')
[void]$sb.AppendLine('The zero-shot comparison covers all 13 checkpoints on both test sources. Although the strongest zero-shot model improves on the unchanged input for each source, performance varies substantially by family and model size. In particular, zero-shot Qwen3.5-0.8B and 2B generate outputs with very high error rates on both sources, while the largest Gemma4 model gives the best zero-shot CER. This contrast shows why model-family and source-specific results are reported separately.')
[void]$sb.AppendLine()
Add-RunTable 'facebook' 'zero-shot' 'Zero-shot results on the Facebook test set. Metrics are computed on raw text.' 'tab:zs-facebook-v2'
Add-RunTable 'asr' 'zero-shot' 'Zero-shot results on the YouTube ASR test set. Metrics use the normalized ASR view defined in Section~\ref{sec:evaluation}.' 'tab:zs-asr-v2'
[void]$sb.AppendLine('\subsection{Source-Specific Fine-Tuning Results}')
[void]$sb.AppendLine('Fine-tuned results are reported for all 52 conditions; four newly supplied default-prompt conditions are aggregate-only and are not included in the archived prediction-level analyses. Qwen3.5-9B with the default prompt gives the lowest Facebook CER (0.0506), while Qwen3.5-27B with the source-specific prompt gives the lowest ASR CER (0.0183). On the Qwen3.5 source-specific prompt series, CER does not decrease monotonically with model size: the 9B model is stronger than the 27B and 35B models on Facebook, while the 27B model is strongest on ASR and the 35B model is slightly worse. Thus, within the tested conditions, parameter count alone does not determine correction quality.')
[void]$sb.AppendLine()
Add-RunTable 'facebook' 'facebook' 'Source-specific fine-tuning results on Facebook, source-specific prompt.' 'tab:ft-facebook-source-v2'
Add-RunTable 'facebook' 'default' 'Fine-tuning results on Facebook, default prompt.' 'tab:ft-facebook-default-v2'
Add-RunTable 'asr' 'asr' 'Source-specific fine-tuning results on YouTube ASR transcripts, source-specific prompt.' 'tab:ft-asr-source-v2'
Add-RunTable 'asr' 'default' 'Fine-tuning results on YouTube ASR transcripts, default prompt.' 'tab:ft-asr-default-v2'
[void]$sb.AppendLine('\subsection{Prediction-Quality Diagnostics}')
[void]$sb.AppendLine('Automated screening of the archived 74-run prediction files flagged unusually long or repetitive text in particular model--prompt combinations. The four newly added default-prompt conditions are not covered by this prediction-level screening. Since such outputs can disproportionately affect corpus-level edit rates, all archived prediction metrics retain the original predictions and no examples are removed. Flagged cases are listed separately for inspection; they have not undergone systematic human adjudication, and the screening is not a semantic or linguistic error taxonomy.')
$out = Join-Path $PSScriptRoot '..\results\results_v2.generated.tex'
[System.IO.File]::WriteAllText($out,$sb.ToString(),[System.Text.UTF8Encoding]::new($false))
Write-Host "LaTeX nəticə cədvəlləri üçün ayrıca fayl yazıldı: $out"

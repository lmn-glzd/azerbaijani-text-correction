Add-Type -AssemblyName System.Web.Extensions
$source = @'
using System;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Collections.Generic;
using System.Web.Script.Serialization;
public class PaperRunMetric {
  public string Run, Dataset, Prompt;
  public int N, Improved, Worsened, Exact, LongOutputs, UnchangedInputs, PreservedUnchanged;
  public long CharEdits, RefChars, WordEdits, RefWords;
  public long InputCharEdits, InputRefChars;
  public double InputCER { get { return InputRefChars == 0 ? 0 : (double)InputCharEdits/InputRefChars; } }
  public double CER { get { return RefChars == 0 ? 0 : (double)CharEdits/RefChars; } }
  public double WER { get { return RefWords == 0 ? 0 : (double)WordEdits/RefWords; } }
  public double ImprovedRate { get { return N == 0 ? 0 : (double)Improved/N; } }
  public double WorsenedRate { get { return N == 0 ? 0 : (double)Worsened/N; } }
  public double ExactRate { get { return N == 0 ? 0 : (double)Exact/N; } }
  public double UnchangedPreservation { get { return UnchangedInputs == 0 ? 0 : (double)PreservedUnchanged/UnchangedInputs; } }
}
public static class PaperArchiveAnalyzer {
  static JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = Int32.MaxValue };
  static string Normalize(string s) {
    s = (s ?? "").Normalize(NormalizationForm.FormC).ToLowerInvariant();
    s = Regex.Replace(s, @"[^\p{L}\p{Nd}_\s]", " ");
    return Regex.Replace(s, @"\s+", " ").Trim();
  }
  static int Dist(string a, string b) {
    if (a.Length < b.Length) { string t=a; a=b; b=t; }
    int[] prev = new int[b.Length+1], cur = new int[b.Length+1];
    for(int j=0;j<=b.Length;j++) prev[j]=j;
    for(int i=1;i<=a.Length;i++) {
      cur[0]=i; char ca=a[i-1];
      for(int j=1;j<=b.Length;j++) cur[j]=Math.Min(Math.Min(cur[j-1]+1,prev[j]+1),prev[j-1]+(ca==b[j-1]?0:1));
      int[] t=prev; prev=cur; cur=t;
    }
    return prev[b.Length];
  }
  static string[] Words(string s) { return s.Length==0 ? new string[0] : Regex.Split(s.Trim(), @"\s+"); }
  static int WordDist(string[] a, string[] b) {
    int[] prev=new int[b.Length+1], cur=new int[b.Length+1];
    for(int j=0;j<=b.Length;j++) prev[j]=j;
    for(int i=1;i<=a.Length;i++) {
      cur[0]=i;
      for(int j=1;j<=b.Length;j++) cur[j]=Math.Min(Math.Min(cur[j-1]+1,prev[j]+1),prev[j-1]+(a[i-1]==b[j-1]?0:1));
      int[] t=prev; prev=cur; cur=t;
    }
    return prev[b.Length];
  }
  public static List<PaperRunMetric> Analyze(string root) {
    var output = new List<PaperRunMetric>();
    foreach(string file in Directory.GetFiles(root,"results.jsonl",SearchOption.AllDirectories)) {
      string dir=Path.GetFileName(Path.GetDirectoryName(file));
      string dataset="", prompt="";
      if(dir.StartsWith("eval-")) {
        var m=Regex.Match(dir,@"^eval-(.+)-(facebook|asr)-(.+)$");
        if(!m.Success) continue; dataset=m.Groups[2].Value; prompt=m.Groups[3].Value;
      } else if(dir.StartsWith("facebook-test-")) { dataset="facebook"; prompt="zero-shot"; }
      else if(dir.StartsWith("asr-test-")) { dataset="asr"; prompt="zero-shot"; }
      else continue;
      var x=new PaperRunMetric { Run=dir, Dataset=dataset, Prompt=prompt };
      using(var reader=new StreamReader(file,Encoding.UTF8,true)) {
        string line;
        while((line=reader.ReadLine())!=null) {
          if(line.Length==0) continue;
          var row=(Dictionary<string,object>)json.DeserializeObject(line);
          string input=(string)row["author_text"], reference=(string)row["editor_text"], pred=(string)row["raw_response"];
          if(dataset=="asr") { input=Normalize(input); reference=Normalize(reference); pred=Normalize(pred); }
          int d=Dist(pred,reference), di=Dist(input,reference);
          x.N++; x.CharEdits+=d; x.RefChars+=reference.Length;
          x.InputCharEdits+=di; x.InputRefChars+=reference.Length;
          string[] pw=Words(pred), rw=Words(reference), iw=Words(input);
          x.WordEdits+=WordDist(pw,rw); x.RefWords+=rw.Length;
          if(d==0) x.Exact++; if(d<di) x.Improved++; if(d>di) x.Worsened++;
          if(input==reference) { x.UnchangedInputs++; if(pred==reference) x.PreservedUnchanged++; }
          if(((string)row["raw_response"]).Length>1000) x.LongOutputs++;
        }
      }
      output.Add(x);
    }
    return output;
  }
}
'@
Add-Type -TypeDefinition $source -ReferencedAssemblies 'System.Web.Extensions'
$inputRoot = Join-Path $PSScriptRoot '..\runs'
$all = @()
$all += [PaperArchiveAnalyzer]::Analyze((Join-Path $inputRoot 'finetuned'))
$all += [PaperArchiveAnalyzer]::Analyze((Join-Path $inputRoot 'zeroshot'))
$out = Join-Path $PSScriptRoot '..\results\archive_metrics_paper_views.csv'
$all | Sort-Object Dataset,Run | Select-Object Run,Dataset,Prompt,N,CER,WER,InputCER,ExactRate,ImprovedRate,WorsenedRate,UnchangedInputs,UnchangedPreservation,LongOutputs | Export-Csv -LiteralPath $out -NoTypeInformation -Encoding UTF8
Write-Host "Yazıldı: $out"
Write-Host "Run sayı: $($all.Count)"

Add-Type -AssemblyName System.Web.Extensions
$source = @'
using System;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Collections.Generic;
using System.Web.Script.Serialization;
public class BootRun {
  public string Run, Dataset, Prompt;
  public int[] Delta;
  public int N;
  public double CER, InputCER, DeltaCER, Lo, Hi, P, HolmP;
}
public static class PairedBootstrap {
  static JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = Int32.MaxValue };
  static string Norm(string s) {
    s=(s??"").Normalize(NormalizationForm.FormC).ToLowerInvariant();
    s=Regex.Replace(s,@"[^\p{L}\p{Nd}_\s]"," ");
    return Regex.Replace(s,@"\s+"," ").Trim();
  }
  static int Dist(string a,string b) {
    if(a.Length<b.Length){string t=a;a=b;b=t;}
    int[] p=new int[b.Length+1],c=new int[b.Length+1];
    for(int j=0;j<=b.Length;j++)p[j]=j;
    for(int i=1;i<=a.Length;i++){c[0]=i;char x=a[i-1];for(int j=1;j<=b.Length;j++)c[j]=Math.Min(Math.Min(c[j-1]+1,p[j]+1),p[j-1]+(x==b[j-1]?0:1));int[] t=p;p=c;c=t;}
    return p[b.Length];
  }
  static List<BootRun> Read(string root,string dataset,int reps,int seed) {
    var runs=new List<BootRun>(); var files=new List<string>();
    foreach(string f in Directory.GetFiles(root,"results.jsonl",SearchOption.AllDirectories)){
      string d=Path.GetFileName(Path.GetDirectoryName(f));
      bool match=dataset=="facebook"?(d.Contains("facebook")||d.StartsWith("facebook-test-")):(d.Contains("-asr-")||d.StartsWith("asr-test-"));
      if(match)files.Add(f);
    }
    files.Sort(StringComparer.Ordinal);
    string[] ids=null, refs=null; int[] inputEdits=null, refLens=null;var canonical=new Dictionary<string,int>();
    foreach(string f in files){
      string dir=Path.GetFileName(Path.GetDirectoryName(f)); string prompt=dir.StartsWith("eval-")?(dir.EndsWith("-default")?"default":dataset):"zero-shot";
      var br=new BootRun{Run=dir,Dataset=dataset,Prompt=prompt}; bool first=(ids==null);var seen=new bool[30000];int[] delta=new int[30000];
      int ix=0;using(var rd=new StreamReader(f,Encoding.UTF8,true)){string line;while((line=rd.ReadLine())!=null){if(line.Length==0)continue;
        var row=(Dictionary<string,object>)json.DeserializeObject(line); string id=Convert.ToString(row["id"]), inp=(string)row["author_text"],rf=(string)row["editor_text"],pred=(string)row["raw_response"];
        if(dataset=="asr"){inp=Norm(inp);rf=Norm(rf);pred=Norm(pred);}
        if(ids==null){ids=new string[30000];refs=new string[30000];inputEdits=new int[30000];refLens=new int[30000];}
        if(ix>=ids.Length)throw new Exception("Nümunə sayı gözləniləndən böyükdür: "+f);
        int ci;
        if(first){ci=ix;ids[ci]=id;refs[ci]=rf;inputEdits[ci]=Dist(inp,rf);refLens[ci]=rf.Length;}
        else if(!canonical.TryGetValue(id,out ci))throw new Exception("Run-da əlavə nümunə ID-si var: "+f+" id="+id);
        if(!first&&(refs[ci]!=rf))throw new Exception("Run-lar arasında reference fərqlidir: "+f+" id="+id);
        if(seen[ci])throw new Exception("Run-da təkrarlanan ID var: "+f+" id="+id);
        seen[ci]=true;delta[ci]=Dist(pred,rf)-inputEdits[ci];if(first)canonical[id]=ci;ix++;
      }if(!first){if(ix!=canonical.Count)throw new Exception("Run-da nümunə sayı fərqlidir: "+f);for(int j=0;j<canonical.Count;j++)if(!seen[j])throw new Exception("Run-da nümunə çatışmır: "+f+"; sıra="+j);}}
      br.N=ix;var compact=new int[ix];Array.Copy(delta,compact,ix);br.Delta=compact;
      runs.Add(br);
    }
    int n=runs[0].N; if(runs.Count==0)throw new Exception("Run tapılmadı: "+dataset);
    for(int j=0;j<n;j++)if(ids[j]==null)throw new Exception("Nümunə identifikatoru çatışmır: "+j);
    long den=0, baseEd=0;for(int j=0;j<n;j++){den+=refLens[j];baseEd+=inputEdits[j];}
    foreach(var r in runs){long sum=0;for(int j=0;j<n;j++)sum+=r.Delta[j];r.InputCER=(double)baseEd/den;r.DeltaCER=(double)sum/den;r.CER=r.InputCER+r.DeltaCER;}
    var rng=new Random(seed); double[,] vals=new double[reps,runs.Count]; int[] accum=new int[runs.Count];
    for(int b=0;b<reps;b++){
      Array.Clear(accum,0,accum.Length);long bd=0,be=0;
      for(int k=0;k<n;k++){int ix=rng.Next(n);bd+=refLens[ix];be+=inputEdits[ix];for(int r=0;r<runs.Count;r++)accum[r]+=runs[r].Delta[ix];}
      for(int r=0;r<runs.Count;r++)vals[b,r]=(double)accum[r]/bd;
    }
    foreach(var r in runs){int ri=runs.IndexOf(r);double[] v=new double[reps];int below=0,above=0;for(int b=0;b<reps;b++){v[b]=vals[b,ri];if(v[b]<=0)below++;if(v[b]>=0)above++;}
      Array.Sort(v);r.Lo=v[(int)Math.Floor(.025*(reps-1))];r.Hi=v[(int)Math.Floor(.975*(reps-1))];
      double obs=r.DeltaCER;int extreme=0;for(int b=0;b<reps;b++)if(Math.Abs(v[b]-obs)>=Math.Abs(obs))extreme++;
      r.P=(1.0+extreme)/(reps+1.0);
    }
    var order=new List<BootRun>(runs);order.Sort((a,b)=>a.P.CompareTo(b.P));double prev=0;int m=order.Count;
    for(int i=0;i<m;i++){double adj=Math.Min(1.0,(m-i)*order[i].P);if(adj<prev)adj=prev;order[i].HolmP=adj;prev=adj;}
    return runs;
  }
  public static List<BootRun> Analyze(string root,int reps,int seed){var all=new List<BootRun>();all.AddRange(Read(Path.Combine(root,"finetuned"),"facebook",reps,seed));all.AddRange(Read(Path.Combine(root,"zeroshot"),"facebook",reps,seed));all.AddRange(Read(Path.Combine(root,"finetuned"),"asr",reps,seed));all.AddRange(Read(Path.Combine(root,"zeroshot"),"asr",reps,seed));return all;}
}
'@
Add-Type -TypeDefinition $source -ReferencedAssemblies 'System.Web.Extensions'
$root = Join-Path $PSScriptRoot '..\runs'
$reps = 10000
$metrics = [PairedBootstrap]::Analyze($root,$reps,42)
$out = Join-Path $PSScriptRoot '..\results\paired_bootstrap_holm.csv'
$metrics | Sort-Object Dataset,Prompt,Run | Select-Object Run,Dataset,Prompt,N,CER,InputCER,DeltaCER,Lo,Hi,P,HolmP | Export-Csv -LiteralPath $out -NoTypeInformation -Encoding UTF8
Write-Host "Yazıldı: $out (B=$reps, seed=42; $($metrics.Count) qiymətləndirmə şərti)"

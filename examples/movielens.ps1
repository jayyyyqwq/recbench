$ErrorActionPreference='Stop'
$raw=Join-Path ([IO.Path]::GetTempPath()) ('movielens-'+[guid]::NewGuid()+'.data')
$csv=[IO.Path]::ChangeExtension($raw,'.csv')
try {
  Invoke-WebRequest 'https://raw.githubusercontent.com/justmarkham/DAT8/master/data/u.data' -OutFile $raw
  $count=([IO.File]::ReadLines($raw) | Measure-Object).Count
  if($count -ne 100000){throw "Unexpected rating count"}
  if((Get-FileHash $raw).Hash -ne '06416E597F82B7342361E41163890C81036900F418AD91315590814211DCA490'){throw 'MovieLens mirror contents changed'}
  $writer=[IO.StreamWriter]::new($csv,$false,[Text.UTF8Encoding]::new($false))
  try {
    $writer.WriteLine('user,item,ts')
    foreach($line in [IO.File]::ReadLines($raw)){
      $user,$item,$rating,$ts=$line -split "`t"
      if([int]$rating -ge 4){$writer.WriteLine("$user,$item,$ts")}
    }
  } finally {$writer.Dispose()}
  foreach($split in 0.7,0.8,0.9){
    "Timeline split $split"
    go run ./cmd/recbench eval -split $split -k 10 -bootstrap 1000 $csv
    if($LASTEXITCODE -ne 0){throw 'Benchmark failed'}
  }
} finally {
  foreach($file in @($raw,$csv)){if([IO.File]::Exists($file)){[IO.File]::Delete($file)}}
}

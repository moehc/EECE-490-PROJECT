<#
.SYNOPSIS
  Windows version of opca-check.sh: checks this workstation against the OPCA gateway before an IDE
  is pointed at it. Sends the requests llama.vscode and Continue send, over TLS, with your credentials.

.DESCRIPTION
  Uses the curl.exe that ships with Windows 10 (1803+) and 11. Nothing is sent anywhere but -Url, and
  the key never appears on a command line (curl reads the header from a temporary file only you can read).
  Windows curl uses Schannel, so:
    * -Ca takes the PEM CA file (or leave it out after importing the CA into "Trusted Root Certification
      Authorities"),
    * a client certificate must be a .p12/.pfx bundle (-CertPfx; make one with
      "openssl pkcs12 -export -in client.pem -inkey client-key.pem -out client.p12"),
    * revocation checks are switched off (--ssl-no-revoke): the OPCA CA publishes no CRL, and a
      revocation lookup would be an outbound request.
  Git Bash users can run opca-check.sh instead.

.EXAMPLE
  $env:OPCA_API_KEY = Get-Content $HOME\.opca\key
  .\opca-check.ps1 -Url https://opca.internal:8443 -Ca $HOME\.opca\ca.pem

.EXAMPLE
  .\opca-check.ps1 -Url https://opca.internal:8443 -Ca ca.pem -KeyFile key.txt -CertPfx client.p12 -CertPassword secret
#>
param(
    [Parameter(Mandatory = $true)][string]$Url,
    [string]$Ca = "",
    [string]$KeyFile = "",
    [string]$CertPfx = "",
    [string]$CertPassword = "",
    [int]$Runs = 5,
    [switch]$NoChat
)

$ErrorActionPreference = "Stop"
$curl = (Get-Command curl.exe -ErrorAction SilentlyContinue)
if (-not $curl) { Write-Host "curl.exe is required (Windows 10 1803 or later)"; exit 64 }
$curl = $curl.Source
$Url = $Url.TrimEnd("/")
if (-not $Url.StartsWith("https://")) { Write-Host "the gateway URL must be https://"; exit 64 }

$key = ""
if ($KeyFile) { $key = (Get-Content -Raw $KeyFile).Trim() }
elseif ($env:OPCA_API_KEY) { $key = $env:OPCA_API_KEY.Trim() }
if (-not $key -and -not $CertPfx) { Write-Host "no credentials: set OPCA_API_KEY, -KeyFile or -CertPfx"; exit 64 }

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("opca-check-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
# Only the current user may read the directory (it holds the key header).
$acl = Get-Acl $tmp
$acl.SetAccessRuleProtection($true, $false)
$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$acl.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule($me, "FullControl", "ContainerInherit,ObjectInherit", "None", "Allow")))
Set-Acl $tmp $acl
$authFile = Join-Path $tmp "auth"
$outFile = Join-Path $tmp "out"
$bodyFile = Join-Path $tmp "body"
$errFile = Join-Path $tmp "err"
$utf8 = New-Object System.Text.UTF8Encoding($false)
if ($key) { [System.IO.File]::WriteAllText($authFile, "Authorization: Bearer $key`n", $utf8) }
else { [System.IO.File]::WriteAllText($authFile, "", $utf8) }

$script:failures = 0
function Pass([string]$m) { Write-Host "PASS  $m" }
function Fail([string]$m) { Write-Host "FAIL  $m"; $script:failures++ }
function Info([string]$m) { Write-Host "info  $m" }

# Request -Method -Path [-Body] [-Creds all|cert|none] -> @{ ok; code; ms; body; err }
function Request([string]$Method, [string]$Path, [string]$Body = "", [string]$Creds = "all") {
    # curl writes its own errors to a file (--stderr): native stderr through PowerShell 5.1 turns into
    # error records, which $ErrorActionPreference = Stop would make fatal.
    $cargs = @("-sS", "-o", $outFile, "--stderr", $errFile, "-w", "%{http_code} %{time_total}", "--max-time", "60",
               "-X", $Method, "--noproxy", "*", "--ssl-no-revoke")
    if ($Ca) { $cargs += @("--cacert", $Ca) }
    if ($Creds -ne "none" -and $CertPfx) {
        $cargs += @("--cert-type", "P12", "--cert", ($(if ($CertPassword) { "${CertPfx}:$CertPassword" } else { $CertPfx })))
    }
    if ($Creds -eq "all") { $cargs += @("-H", "@$authFile") }
    if ($Body) {
        [System.IO.File]::WriteAllText($bodyFile, $Body, $utf8)
        $cargs += @("-H", "Content-Type: application/json", "--data-binary", "@$bodyFile")
    }
    foreach ($f in @($outFile, $errFile)) { if (Test-Path $f) { Remove-Item $f } }
    $result = & $curl @cargs "$Url$Path"
    $ok = ($LASTEXITCODE -eq 0)
    $text = if (Test-Path $outFile) { (Get-Content -Raw $outFile) } else { "" }
    if (-not $text) { $text = "" }
    $err = if (Test-Path $errFile) { (Get-Content -Raw $errFile) } else { "" }
    if (-not $err) { $err = "" }
    if (-not $ok) { return @{ ok = $false; code = 0; ms = 0; body = $text; err = $err.Trim() } }
    $parts = ($result | Out-String).Trim().Split(" ")
    return @{ ok = $true; code = [int]$parts[0]; ms = [int]([double]::Parse($parts[1], [Globalization.CultureInfo]::InvariantCulture) * 1000);
              body = $text; err = "" }
}
function Short([string]$s) { $t = ($s -replace "\s+", " "); if ($t.Length -gt 200) { $t.Substring(0, 200) } else { $t } }

try {
    Write-Host "OPCA workstation check against $Url"

    $r = Request "GET" "/health" "" "cert"
    if (-not $r.ok) {
        Fail "cannot reach ${Url}: $($r.err)"
        Write-Host "      check the URL, that the name matches the certificate, and -Ca (or the CA in the Windows trust store)"
        exit $script:failures
    }
    if ($r.code -eq 200) { Pass "TLS handshake and /health ($(Short $r.body))" } else { Fail "/health answered $($r.code): $(Short $r.body)" }

    $r = Request "GET" "/v1/models" "" "none"
    if (-not $r.ok) { Pass "unauthenticated request refused at the TLS handshake (client certificate required)" }
    elseif ($r.code -eq 401 -or $r.code -eq 403) { Pass "unauthenticated request refused ($($r.code))" }
    else { Fail "unauthenticated request answered $($r.code) (expected 401)" }

    $r = Request "GET" "/v1/models"
    if ($r.ok -and $r.code -eq 200) {
        $ids = ([regex]::Matches($r.body, '"id":"([^"]*)"') | ForEach-Object { $_.Groups[1].Value }) -join " "
        Pass "credentials accepted; models: $ids"
    } else { Fail "/v1/models: $($r.code) $(Short $r.body) $($r.err)" }

    $warm = '{"id_slot":0,"input_prefix":"","input_suffix":"","input_extra":[{"text":"def area(r):\n    return 3.14159 * r * r\n","time":0,"filename":"geo.py"}],"prompt":"","n_predict":0,"samplers":[],"cache_prompt":true,"t_max_prompt_ms":500,"t_max_predict_ms":1}'
    $infill = '{"id_slot":0,"input_prefix":"import geo\n\ndef circle_report(r):\n    ","input_suffix":"\n","input_extra":[{"text":"def area(r):\n    return 3.14159 * r * r\n","time":0,"filename":"geo.py"}],"prompt":"a = ","n_predict":32,"top_k":40,"top_p":0.99,"stream":false,"samplers":["top_k","top_p","infill"],"cache_prompt":true,"t_max_prompt_ms":500,"t_max_predict_ms":500}'
    Request "POST" "/infill" $warm | Out-Null
    $r = Request "POST" "/infill" $infill
    if ($r.ok -and $r.code -eq 200 -and $r.body.Contains('"content"')) { Pass "llama.vscode inline completion (/infill) in $($r.ms) ms" }
    else { Fail "llama.vscode inline completion (/infill): $($r.code) $(Short $r.body) $($r.err)" }

    $cont = '{"prompt":"<|fim_prefix|>import geo\n\ndef circle_report(r):\n    a = <|fim_suffix|>\n<|fim_middle|>","stream":false,"n_predict":32,"temperature":0.01,"stop":["<|endoftext|>","<|fim_prefix|>","<|fim_middle|>","<|fim_suffix|>","<|fim_pad|>","<|repo_name|>","<|file_sep|>","<|im_start|>","<|im_end|>"]}'
    $r = Request "POST" "/completion" $cont
    if ($r.ok -and $r.code -eq 200 -and $r.body.Contains('"content"')) { Pass "Continue autocomplete (/completion) in $($r.ms) ms" }
    else { Fail "Continue autocomplete (/completion): $($r.code) $(Short $r.body) $($r.err)" }

    if ($Runs -gt 0) {
        $times = @()
        for ($i = 1; $i -le $Runs; $i++) {
            $r = Request "POST" "/infill" ($infill.Replace("a = ", "a$i = "))
            if ($r.ok -and $r.code -eq 200) { $times += $r.ms }
        }
        if ($times.Count -eq $Runs) {
            $sorted = $times | Sort-Object
            $p50 = $sorted[[int][math]::Floor(($sorted.Count - 1) / 2)]
            $worst = $sorted[-1]
            $msg = "inline completion x${Runs}: p50 $p50 ms, worst $worst ms [$($sorted -join ' ')]"
            if ($worst -le 500) { Pass "$msg (target < 500 ms)" } else { Info "$msg - above the 500 ms target" }
        } else { Fail "inline completion: only $($times.Count) of $Runs requests succeeded" }
    }

    if (-not $NoChat) {
        $chat = '{"model":"qwen2.5-coder-7b-instruct","messages":[{"role":"user","content":"Reply with the word ok."}],"max_tokens":8,"stream":false}'
        $r = Request "POST" "/v1/chat/completions" $chat
        if ($r.ok -and $r.code -eq 200 -and $r.body.Contains('"choices"')) { Pass "chat (/v1/chat/completions) in $($r.ms) ms" }
        else { Fail "chat (/v1/chat/completions): $($r.code) $(Short $r.body) $($r.err)" }
    }

    $r = Request "GET" "/v1/context/status"
    if ($r.ok -and $r.code -eq 200) { Info "repository context engine: available" }
    elseif ($r.ok) { Info "repository context engine: not available ($($r.code)) - completions work without it" }

    Write-Host ""
    if ($script:failures -eq 0) { Write-Host "ready: point the IDE at $Url" } else { Write-Host "$($script:failures) check(s) failed" }
    exit $script:failures
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

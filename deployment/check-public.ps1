# Checks the public site end to end, from the host, through Cloudflare.
#   .\check-public.ps1 -PublicUrl https://reader.example.com -Token <a user token>
param([Parameter(Mandatory)][string]$PublicUrl, [Parameter(Mandatory)][string]$Token)
$u = $PublicUrl.TrimEnd("/")
$ok = $true
function Check($name, $pass, $detail) { Write-Host ("{0} {1}{2}" -f ($(if ($pass) { "PASS" } else { "FAIL" })), $name, $(if ($detail) { ": $detail" })); if (-not $pass) { $script:ok = $false } }
function Fetch($path, [hashtable]$h = @{}) {
    $ca = @("-s", "-o", "$env:TEMP\cp.body", "-D", "$env:TEMP\cp.hdr", "-w", "%{http_code} %{ssl_verify_result}", "-m", "120")
    foreach ($k in $h.Keys) { $ca += @("-H", "${k}: $($h[$k])") }
    $r = (curl.exe @ca "$u$path") -split " "
    [pscustomobject]@{ Code = [int]$r[0]; Ssl = $r[1]; Body = (Get-Content "$env:TEMP\cp.body" -Raw -ErrorAction SilentlyContinue); Headers = (Get-Content "$env:TEMP\cp.hdr" -Raw -ErrorAction SilentlyContinue) }
}
# The site takes an error or web page without this header for an outage, so nothing in between may remove it.
function Marked($r) { [bool]($r.Headers -match "(?im)^x-elvenreader:\s*1") }
$r = Fetch "/api/ping"; $pingMarked = Marked $r; Check "HTTPS with a valid certificate" ($r.Code -eq 200 -and $r.Ssl -eq "0") "HTTP $($r.Code), certificate check $($r.Ssl)"
$r = curl.exe -s -o NUL -w "%{http_code} %{redirect_url}" -m 30 (($u -replace '^https', 'http') + "/books")
Check "plain HTTP redirects to HTTPS" ($r -match '^30[18] https://') $r
$r = Fetch "/books"; $pageMarked = Marked $r; Check "reader page loads" ($r.Code -eq 200) "HTTP $($r.Code)"
Check "no token embedded in the page" ($r.Body -match 'const EMBEDDED_TOKEN = null;') ""
$r = curl.exe -s -o NUL -w "%{http_code} %{redirect_url}" -m 30 "$u/"; Check "/ sends visitors to the library, not the links page" ($r -eq "302 $u/books") $r
$r = Fetch "/api/books"; Check "API needs a token" ($r.Code -eq 401) "HTTP $($r.Code)"
Check "X-ElvenReader header gets through" ($pingMarked -and $pageMarked -and (Marked $r)) "ping $pingMarked, page $pageMarked, 401 $(Marked $r)"
$r = Fetch "/api/books" @{ Authorization = "Bearer $Token" }; Check "API works with a token" ($r.Code -eq 200) "HTTP $($r.Code)"
'{"text":"Hello over the internet.","format":"opus"}' | Set-Content "$env:TEMP\cp.json" -Encoding ascii
$r = curl.exe -s -o "$env:TEMP\cp.body" -D "$env:TEMP\cp.hdr" -w "%{http_code}" -m 120 -X POST -H "Authorization: Bearer $Token" -H "Content-Type: application/json" --data-binary "@$env:TEMP\cp.json" "$u/api/tts"
$ct = (Get-Content "$env:TEMP\cp.hdr" | Select-String '^content-type' ) -join ''
Check "speech comes back as Opus" ($r -eq "200" -and $ct -match 'opus') "HTTP $r, $ct"
$cache = (Get-Content "$env:TEMP\cp.hdr" | Select-String '^cf-cache-status' ) -join ''
Check "Cloudflare does not cache speech" ($cache -notmatch 'HIT') $cache
Remove-Item "$env:TEMP\cp.*" -ErrorAction SilentlyContinue
if ($ok) { Write-Host "All checks passed." } else { exit 1 }

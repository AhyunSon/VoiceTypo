# 인식 서버를 인터넷에 공개하는 Cloudflare Quick Tunnel.
#
# ⚠️ Quick Tunnel 의 주소는 영구적이지 않다. cloudflared 가 재시작될 때마다 새 주소가 발급된다.
#    그래서 이 스크립트는 ① 현재 주소를 크게 찍고 ② current_url.txt 에 적어두고
#    ③ 터널이 죽으면 다시 띄운 뒤 새 주소를 다시 찍는다.
#    전시 중 터널이 재시작되면 관람객에게 준 링크가 죽으므로, 이 창을 계속 지켜볼 것.
#
# 사용법 (이 창을 닫지 말 것):
#   powershell -ExecutionPolicy Bypass -File C:\Users\eunyy\2026_BTS_SST\vowel_repo\run_tunnel.ps1
#
# 전제: run_server.ps1 이 먼저 떠서 127.0.0.1:8765 를 듣고 있어야 한다.

$ErrorActionPreference = 'Continue'
$Root   = Split-Path -Parent $MyInvocation.MyCommand.Path
$Cf     = 'C:\Program Files (x86)\cloudflared\cloudflared.exe'
$LogDir = Join-Path $Root 'logs'
$UrlF   = Join-Path $Root 'current_url.txt'
$UiBase = 'https://voice-ui-kohl.vercel.app/'
$TokenF = Join-Path $Root '.ws_token'

if (-not (Test-Path $Cf)) { Write-Host "[run_tunnel] cloudflared not found: $Cf"; exit 1 }
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }
$Token = if (Test-Path $TokenF) { (Get-Content $TokenF -Raw).Trim() } else { '' }

try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

# Test-NetConnection 의 진행 막대가 콘솔 상단을 덮어써서, 정작 중요한 "공유할 주소" 줄을
# 가려버린 일이 있었다. 이 창의 목적이 그 주소를 보여주는 것이므로 진행 막대를 끈다.
$ProgressPreference = 'SilentlyContinue'

$n = 0
while ($true) {
  $n++
  if (-not (Test-NetConnection -ComputerName 127.0.0.1 -Port 8765 -WarningAction SilentlyContinue).TcpTestSucceeded) {
    Write-Host "[run_tunnel] 8765 에 인식 서버가 없다. run_server.ps1 을 먼저 띄울 것. 10초 뒤 재확인."
    Start-Sleep -Seconds 10
    continue
  }

  $err = Join-Path $LogDir ("cf_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))
  Write-Host "[run_tunnel] 터널 기동 (시도 #$n). 로그: $err"
  $p = Start-Process $Cf -ArgumentList 'tunnel','--url','http://localhost:8765','--no-autoupdate' `
       -RedirectStandardError $err -RedirectStandardOutput "$err.out" -PassThru -WindowStyle Hidden

  # 주소 추출 (최대 80초)
  $url = $null
  for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { break }
    if (Test-Path $err) {
      $m = [regex]::Match((Get-Content $err -Raw -ErrorAction SilentlyContinue), 'https://[a-z0-9-]+\.trycloudflare\.com')
      if ($m.Success) { $url = $m.Value; break }
    }
  }

  if ($url) {
    $ws   = ($url -replace '^https://', 'wss://') + '/'
    $full = "$UiBase`?ws=$ws" + $(if ($Token) { "&key=$Token" } else { '' })
    Set-Content -Path $UrlF -Value $full -Encoding utf8
    Write-Host ""
    Write-Host "================= 관람객에게 줄 주소 ================="
    Write-Host $full
    Write-Host "======================================================"
    Write-Host "(current_url.txt 에도 저장됨. 터널이 재시작되면 이 주소가 바뀐다.)"
    Write-Host ""
  } else {
    Write-Host "[run_tunnel] 주소를 못 받았다. 로그 확인: $err"
  }

  $p.WaitForExit()
  Write-Host "[run_tunnel] 터널 종료. 5초 뒤 재시작 (주소가 바뀐다)."
  Start-Sleep -Seconds 5
}

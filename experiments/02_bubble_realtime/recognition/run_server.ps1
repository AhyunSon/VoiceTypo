# 소리짓 인식 서버 상시 구동 스크립트
#
# 서버가 죽으면 5초 뒤 스스로 다시 뜬다. 화면에는 하트비트가 실시간으로 찍히고,
# 같은 내용이 logs/ 에 날짜별로 남아 나중에 원인을 볼 수 있다.
#
# 사용법 (이 창을 닫지 말 것):
#   powershell -ExecutionPolicy Bypass -File C:\Users\eunyy\2026_BTS_SST\vowel_repo\run_server.ps1
#
# 중지: 이 창에서 Ctrl+C

$ErrorActionPreference = 'Continue'
$Root   = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Model  = Join-Path $Root 'models\vowel_pretrained_v1_portable.npz'
$TokenF = Join-Path $Root '.ws_token'
$LogDir = Join-Path $Root 'logs'

if (-not (Test-Path $Python)) { Write-Host "[run_server] venv not found: $Python"; exit 1 }
if (-not (Test-Path $Model))  { Write-Host "[run_server] model not found: $Model";  exit 1 }
if (-not (Test-Path $TokenF)) { Write-Host "[run_server] .ws_token not found";      exit 1 }
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

# `python -m recognizer.ws_server` 는 패키지의 부모 디렉터리에서 실행돼야 한다.
# (이게 없어서 ModuleNotFoundError: No module named 'recognizer' 로 무한 재시작한 적 있음)
Set-Location $Root

# 한글이 깨지지 않도록 콘솔·파이썬 양쪽 출력 인코딩을 UTF-8 로 맞춘다.
$env:PYTHONIOENCODING = 'utf-8'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

$Token = (Get-Content $TokenF -Raw).Trim()
# 로그 이름에 PID 를 넣는다. 실수로 두 인스턴스가 동시에 뜨면 같은 파일을 잡고
# "다른 프로세스에서 사용 중" 오류로 죽는 일이 있었다.
$Log   = Join-Path $LogDir ("server_{0:yyyyMMdd}_{1}.log" -f (Get-Date), $PID)

# 로그 기록 실패가 서버를 멈추게 해서는 안 된다. 전시 중에는 화면 출력이 우선이고
# 파일 기록은 부가 기능이다.
function Write-Log([string]$Text) {
  try { Add-Content -Path $Log -Value $Text -Encoding utf8 -ErrorAction Stop } catch { }
}

Write-Host "[run_server] root  : $Root"
Write-Host "[run_server] log   : $Log"
Write-Host "[run_server] stop  : Ctrl+C"
Write-Host ""

$n = 0
while ($true) {
  $n++
  $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
  Write-Host "[run_server] [$stamp] starting (attempt #$n)"
  Write-Log "`n===== [$stamp] start (attempt #$n) ====="

  # stderr 합치기는 cmd 에 맡긴다. PowerShell 5.1 에서 네이티브 명령에 2>&1 을 쓰면
  # stderr 각 줄이 ErrorRecord 로 감싸져 NativeCommandError 잡음이 섞인다.
  # PowerShell 5.1 의 Tee-Object 는 -Encoding 이 없어 UTF-16 으로 쓴다(로그가 깨짐).
  # 화면 출력과 UTF-8 파일 기록을 직접 나눠서 한다.
  # -u (unbuffered) 필수. 파이프로 연결되면 Python 이 출력을 수 KB 씩 모았다가 내보내서
  # 하트비트가 실시간으로 안 보인다. 전시 중 모니터링이 목적이므로 지연 출력은 쓸모가 없다.
  $inner = "`"$Python`" -u -m recognizer.ws_server --model `"$Model`" --host 127.0.0.1 --port 8765 --token $Token 2>&1"
  & cmd /c $inner | ForEach-Object {
    Write-Host $_
    Write-Log $_
  }

  $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
  Write-Host "[run_server] [$stamp] exited. restarting in 5s."
  Write-Log "===== [$stamp] exited ====="
  Start-Sleep -Seconds 5
}

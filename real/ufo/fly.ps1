# One command per step. The iPhone cable gives internet; the PC WiFi joins the drone first.
#   .\fly.ps1 handtest     guided hand test, motors OFF (down camera): checks every direction, writes handtest.json
#   .\fly.ps1 calibrate    gyro calibration (drone flat on the floor)
#   .\fly.ps1 hop          short low hop with the down-camera hold
#   .\fly.ps1 manual       keyboard flight (down camera)
#   add "front" as a 2nd argument to use the front-looking camera instead
param([string]$mode = "manual", [string]$cam = "down")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
python "$here\ufo_join.py"
if ($LASTEXITCODE -ne 0) { Write-Host "drone WiFi not joined (is the drone on? is the iPhone cable + hotspot on?)"; exit 1 }
$a = @("$here\ufo_fly.py")
switch ($mode) { "handtest" { $a += "--handtest" } "calibrate" { $a += "--calibrate" } "hop" { $a += "--hop" } }
if ($cam -eq "down") { $a += "--down" }
python @a

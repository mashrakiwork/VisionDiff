# Closes the VisionDiff servers and the console windows start.bat opened.
#
# Processes are matched by command line rather than by window title. start.bat
# labels each window "VisionDiff backend" and "VisionDiff frontend", but on
# Windows 11 a console is hosted inside WindowsTerminal.exe: taskkill's
# WINDOWTITLE filter therefore targets the terminal window rather than the
# cmd.exe inside it, and the title that window advertises is the active tab's,
# which cmd.exe overwrites with whatever command is currently running. The
# moment uvicorn starts, "VisionDiff backend" is no longer the title -- so the
# filter matched nothing and both windows outlived stop.bat.
#
# A command line, unlike a title, is fixed for the life of the process.

param([string]$Root)

# Defaulted here rather than passed in from stop.bat: %~dp0 ends in a backslash,
# and a trailing backslash inside a quoted argument escapes the closing quote.
if (-not $Root) { $Root = $PSScriptRoot }
$Root = $Root.TrimEnd('\')

$all = Get-CimInstance Win32_Process

# Never target this script, the shell that launched it, or their ancestors.
$self = @()
$walk = $PID
while ($walk -and $walk -gt 4) {
    $self += [int]$walk
    $parent = ($all | Where-Object { $_.ProcessId -eq $walk }).ParentProcessId
    $walk = if ($parent) { [int]$parent } else { 0 }
}

$roots = @()

# The consoles start.bat opened for *this* checkout. Killing the console tree
# takes the server inside it and closes the window with it.
foreach ($process in $all) {
    if ($process.CommandLine -and
        $process.CommandLine -like "*$Root*" -and
        $process.CommandLine -match 'uvicorn|npm(\.cmd)? run dev|vite') {
        $roots += [int]$process.ProcessId
    }
}

# A server started by hand has no window to close, but it still holds the port
# the next start.bat needs.
foreach ($port in 8000, 5173) {
    foreach ($connection in @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
        $roots += [int]$connection.OwningProcess
    }
}

function Get-ProcessTree {
    param([int]$Id, $Table)
    $tree = @($Id)
    foreach ($child in ($Table | Where-Object { $_.ParentProcessId -eq $Id -and $_.ProcessId -ne $Id })) {
        $tree += Get-ProcessTree -Id ([int]$child.ProcessId) -Table $Table
    }
    return $tree
}

$targets = @()
foreach ($id in ($roots | Sort-Object -Unique)) {
    if ($id -le 4 -or $self -contains $id) { continue }
    $targets += Get-ProcessTree -Id $id -Table $all
}

# Deepest first: killing a console before the server inside it would leave the
# server running with nothing attached to it.
$targets = @($targets | Where-Object { $_ -gt 4 -and $self -notcontains $_ })
[array]::Reverse($targets)

$stopped = 0
$seen = @{}
foreach ($id in $targets) {
    if ($seen.ContainsKey($id)) { continue }
    $seen[$id] = $true
    try {
        Stop-Process -Id $id -Force -ErrorAction Stop
        $stopped++
    } catch {
        # Already gone -- almost always a child that died with its parent.
    }
}

if ($stopped -eq 0) {
    Write-Host '   Nothing was running.'
} else {
    Write-Host "   Stopped $stopped process(es)."
}

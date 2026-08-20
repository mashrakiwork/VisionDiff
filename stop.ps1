# Stops the VisionDiff backend and frontend and closes the windows start.bat
# opened. Processes are matched by command line (which is stable) rather than by
# window title (which cmd.exe rewrites as commands run).

param([string]$Root)

if (-not $Root) { $Root = $PSScriptRoot }
$Root = $Root.TrimEnd('\')

$all = Get-CimInstance Win32_Process

# This script and its ancestors are never targets.
$self = @()
$walk = $PID
while ($walk -and $walk -gt 4) {
    $self += [int]$walk
    $parent = ($all | Where-Object { $_.ProcessId -eq $walk }).ParentProcessId
    $walk = if ($parent) { [int]$parent } else { 0 }
}

$roots = @()

# Servers launched from this checkout, limited to the process kinds start.bat
# spawns so an unrelated shell is not caught by the keyword match.
$spawned = 'cmd.exe', 'python.exe', 'node.exe', 'uv.exe', 'uvicorn.exe'
foreach ($process in $all) {
    if ($spawned -contains $process.Name -and
        $process.CommandLine -and
        $process.CommandLine -like "*$Root*" -and
        $process.CommandLine -match 'uvicorn|npm(\.cmd)? run dev|vite') {
        $roots += [int]$process.ProcessId
    }
}

# The app's ports, in case a server was started by hand and has no window.
# Anything on those ports that is not ours is named and left alone.
foreach ($port in 8000, 5173) {
    foreach ($connection in @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
        $owner = $all | Where-Object { $_.ProcessId -eq $connection.OwningProcess }
        $mine = $owner -and (
            ($owner.ExecutablePath -and $owner.ExecutablePath.StartsWith($Root, 'OrdinalIgnoreCase')) -or
            ($owner.CommandLine -and $owner.CommandLine -like "*$Root*"))
        if ($mine) {
            $roots += [int]$connection.OwningProcess
        } else {
            $what = if ($owner) { $owner.ExecutablePath } else { 'an unknown process' }
            Write-Host "   Port $port is held by PID $($connection.OwningProcess), which is not VisionDiff:"
            Write-Host "     $what"
            Write-Host '     Left running.'
        }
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

# Deepest first, so a server dies before the console hosting it.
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
        # Already gone, usually a child that died with its parent.
    }
}

if ($stopped -eq 0) {
    Write-Host '   Nothing was running.'
} else {
    Write-Host "   Stopped $stopped process(es)."
}

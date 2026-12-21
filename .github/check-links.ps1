# Run from the repository root. Check local inline links and images against
# repository paths so Windows also catches case errors. Include new guides
# locally so contributors can run the same check before staging them.
$ErrorActionPreference = 'Stop'
$paths = git -c core.quotePath=false ls-files --cached --others --exclude-standard
if ($LASTEXITCODE) { throw 'Cannot list tracked files' }
$root = (Get-Location).Path
$broken = 0
foreach ($file in $paths -like '*.md') {
    $lineNumber = 0
    $fence = $null
    foreach ($line in Get-Content -LiteralPath $file -Encoding UTF8) {
        $lineNumber++
        if ($line -match '^\s*(`{3,}|~{3,})') {
            if (!$fence) { $fence = $Matches[1] }
            elseif ($Matches[1].StartsWith($fence)) { $fence = $null }
            continue
        }
        if ($fence) { continue }
        foreach ($link in [regex]::Matches($line, '\]\(\s*<?([^\s)>?#]+)')) {
            $target = $link.Groups[1].Value
            if ($target -match '^[a-z][a-z0-9+.-]*:|^//') { continue }
            $directory = Split-Path -Parent (Join-Path $root $file)
            $absolute = Join-Path $directory ([Uri]::UnescapeDataString($target))
            $canonical = [IO.Path]::GetFullPath($absolute)
            if (!$canonical.StartsWith($root + [IO.Path]::DirectorySeparatorChar)) {
                throw "$file($lineNumber) outside repository $target"
            }
            $relative = $canonical.Substring($root.Length + 1).Replace('\', '/').TrimEnd('/')
            if ($paths -cnotcontains $relative -and !($paths -clike "$relative/*")) {
                Write-Output "$file($lineNumber) missing $target"
                $broken++
            }
        }
    }
}
if ($broken) { throw "$broken missing Markdown targets" }

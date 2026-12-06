param(
    [Parameter(Mandatory = $true)][string]$PresentationPath,
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [Parameter(Mandatory = $true)][int]$Width,
    [Parameter(Mandatory = $true)][int]$Height
)

$ErrorActionPreference = "Stop"
$powerPoint = $null
$presentation = $null

try {
    if (-not (Test-Path -LiteralPath $PresentationPath -PathType Leaf)) {
        throw "Presentation file not found: $PresentationPath"
    }
    New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $powerPoint.DisplayAlerts = [Microsoft.Office.Interop.PowerPoint.PpAlertLevel]::ppAlertsNone
    # ReadOnly=true, Untitled=false, WithWindow=false.
    $presentation = $powerPoint.Presentations.Open($PresentationPath, -1, 0, 0)
    $presentation.Export($OutputDirectory, "PNG", $Width, $Height)
    Write-Output "Exported $($presentation.Slides.Count) slides to $OutputDirectory"
}
catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
finally {
    if ($null -ne $presentation) {
        $presentation.Close()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($presentation)
    }
    if ($null -ne $powerPoint) {
        $powerPoint.Quit()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
    }
}

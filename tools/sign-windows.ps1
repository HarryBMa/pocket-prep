# Authenticode-sign one file with Microsoft's Artifact Signing (formerly Trusted Signing).
# Tauri runs this as bundle.windows.signCommand (tauri.windows.conf.json) for every file it
# signs: the app, the uninstaller and the setup .exe.
#
# Without ARTIFACT_SIGNING_ENDPOINT it signs nothing and succeeds, so local builds and CI
# without the secrets still make an (unsigned) installer. See docs/RELEASING.md.
#
#   ARTIFACT_SIGNING_ENDPOINT   e.g. https://neu.codesigning.azure.net (the account's region)
#   ARTIFACT_SIGNING_ACCOUNT    the Artifact Signing account name
#   ARTIFACT_SIGNING_PROFILE    the certificate profile name
#   AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET
#                               an app registration with the "Artifact Signing Certificate
#                               Profile Signer" role (read by Azure's DefaultAzureCredential)
#
# The first run downloads SignTool and the Artifact Signing client (NuGet packages, pinned
# below) into target\signing-tools. The client needs the .NET 10 runtime.
param([Parameter(Mandatory = $true)][string]$File)
$ErrorActionPreference = 'Stop'

if (-not $env:ARTIFACT_SIGNING_ENDPOINT) {
    Write-Host "Not signing $File (no ARTIFACT_SIGNING_ENDPOINT; see docs/RELEASING.md)"
    exit 0
}
foreach ($v in 'ARTIFACT_SIGNING_ACCOUNT', 'ARTIFACT_SIGNING_PROFILE', 'AZURE_TENANT_ID', 'AZURE_CLIENT_ID', 'AZURE_CLIENT_SECRET') {
    if (-not [Environment]::GetEnvironmentVariable($v)) { throw "ARTIFACT_SIGNING_ENDPOINT is set, so $v must be too." }
}

$tools = Join-Path $PSScriptRoot '..\target\signing-tools'
$packages = @{ 'Microsoft.Windows.SDK.BuildTools' = '10.0.28000.2957'; 'Microsoft.ArtifactSigning.Client' = '1.0.151' }
foreach ($p in $packages.GetEnumerator()) {
    $dir = Join-Path $tools "$($p.Key)"
    if (Test-Path $dir) { continue }
    New-Item -ItemType Directory -Force $tools | Out-Null
    # A .nupkg is a zip file.
    $zip = Join-Path $tools "$($p.Key).zip"
    Invoke-WebRequest "https://www.nuget.org/api/v2/package/$($p.Key)/$($p.Value)" -OutFile $zip -UseBasicParsing
    Expand-Archive $zip $dir
    Remove-Item $zip
}
$signtool = Get-ChildItem (Join-Path $tools 'Microsoft.Windows.SDK.BuildTools\bin') -Recurse -Filter signtool.exe |
    Where-Object { $_.Directory.Name -eq 'x64' } | Select-Object -First 1
$dlib = Join-Path $tools 'Microsoft.ArtifactSigning.Client\bin\x64\Azure.CodeSigning.Dlib.dll'

$metadata = Join-Path $tools 'metadata.json'
$json = @{ Endpoint = $env:ARTIFACT_SIGNING_ENDPOINT; CodeSigningAccountName = $env:ARTIFACT_SIGNING_ACCOUNT
           CertificateProfileName = $env:ARTIFACT_SIGNING_PROFILE } | ConvertTo-Json
[IO.File]::WriteAllText($metadata, $json)          # UTF-8 without a byte order mark

& $signtool.FullName sign /v /fd SHA256 /tr 'http://timestamp.acs.microsoft.com' /td SHA256 /dlib $dlib /dmdf $metadata $File
exit $LASTEXITCODE

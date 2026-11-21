# Releasing DKPRP

GitHub Actions builds the installers (`.github/workflows/build.yml`) on
`HarryBMa/pocket-prep` (public, so Actions minutes are free):

| Runner | Makes |
| --- | --- |
| `windows-latest` | `DKPRP_x.y.z_x64-setup.exe` (NSIS, per user, with DirectML and the VC++ runtime) |
| `macos-15` | `DKPRP_x.y.z_aarch64.dmg` (Apple Silicon) |
| `macos-15-intel` | `DKPRP_x.y.z_x64.dmg` (Intel Macs) |
| `ubuntu-22.04` | `.AppImage` and `.deb` (built, never tried by a person) |

Each one runs `cargo test --release`, then `npx @tauri-apps/cli@2 build`. Installers are signed
when the secrets below are set and unsigned otherwise; an unsigned build still succeeds, so
signing can be set up later. The first Windows build takes about an hour; the Rust cache cuts
later ones down.

## Cutting a release

1. Bump `version` in `Cargo.toml` (the app and the installers read it), then commit.
2. Tag and push: `git tag v0.7.0 && git push origin main v0.7.0`.
3. The workflow builds every installer and puts them, with `htdemucs.onnx`, into a **draft**
   release named after the tag. Open it under Releases, try the installers, write the notes, and
   publish. Publish it under the same tag: the apps fetch the stems model from
   `releases/download/<tag>/htdemucs.onnx` (pinned in `models/manifest.json`), so that file must
   stay in the release.

To build without releasing: Actions > build > Run workflow. The installers are attached to the
run as artifacts (`pocket-prep-<target>`).

### The models

The models aren't in git. The `model` job exports the ONNX models with
`tools/export_demucs_onnx.py` on Linux (about a minute) and pins the stems model's SHA-256 in
`models/manifest.json`. The `coreml` job makes the CoreML model the Macs bundle, on Apple Silicon
(CoreML needs a Mac, and PyTorch no longer ships for Intel Macs), and keeps it in the Actions
cache keyed on that script, so it is only made again when the script changes or GitHub drops the
cache after 7 days unused.

## Signing

Without signing, Windows SmartScreen says "Windows protected your PC" and macOS refuses to open
the app until it's allowed in System Settings. With it, both open normally (SmartScreen can still
warn for a new certificate until enough people have downloaded the app; that fades by itself).

Secrets go in the GitHub repo under Settings > Secrets and variables > Actions > New repository
secret. Nothing else needs changing: the workflow signs as soon as they exist.

### Windows: Microsoft Artifact Signing

The build signs with [Artifact Signing](https://learn.microsoft.com/azure/artifact-signing/)
(formerly Trusted Signing): Microsoft holds the certificate, so there is no file or USB key to
look after, and it renews itself. It costs about 10 USD a month (Basic plan) and needs a paid
Azure subscription.

Who can get it: organisations in the US, Canada, the EU, the UK and a few other countries, and
individual developers in the US and Canada only. As an individual in Europe you would need a
registered business (for example an enskild firma with an organisation number) or another route:
an OV code signing certificate from a certificate authority that offers cloud signing (since
2023 the private key may no longer be handed out as a file). That route works, but
`tools/sign-windows.ps1` would need that authority's signing tool instead of Artifact Signing.

Setting it up (Azure portal):

1. Create an Artifact Signing account (note its region: the endpoint below must match it).
2. Identity validation (Public): Microsoft checks the business; it takes a few days.
3. Create a certificate profile of type Public Trust.
4. Microsoft Entra ID > App registrations > New registration (e.g. "DKPRP CI"), then
   Certificates & secrets > New client secret.
5. On the Artifact Signing account: Access control (IAM) > Add role assignment >
   "Artifact Signing Certificate Profile Signer" > the app registration.

| Secret | Value |
| --- | --- |
| `ARTIFACT_SIGNING_ENDPOINT` | the region's endpoint, e.g. `https://neu.codesigning.azure.net` (North Europe) |
| `ARTIFACT_SIGNING_ACCOUNT` | the account name |
| `ARTIFACT_SIGNING_PROFILE` | the certificate profile name |
| `AZURE_TENANT_ID` | Directory (tenant) ID of the app registration |
| `AZURE_CLIENT_ID` | Application (client) ID |
| `AZURE_CLIENT_SECRET` | the client secret's value |

How it works: `tauri.windows.conf.json` sets `signCommand` to `tools/sign-windows.ps1`, which
Tauri runs on every file it signs (the app, the installer's plugins, the uninstaller and the setup
file). The script downloads SignTool and the Artifact Signing client (pinned NuGet packages) and
signs with a timestamp, so signatures stay valid after the certificate expires. Without
`ARTIFACT_SIGNING_ENDPOINT` it prints "Not signing" and does nothing. The same works on your own
PC: set the six variables before `npx @tauri-apps/cli@2 build` (it needs the .NET 10 runtime).

Check a signed installer: right-click > Properties > Digital Signatures, or
`signtool verify /pa /v DKPRP_x.y.z_x64-setup.exe`.

### macOS: Developer ID and notarisation

1. Join the [Apple Developer Program](https://developer.apple.com/programs/) (99 USD a year;
   individuals can join).
2. Make a **Developer ID Application** certificate (Xcode > Settings > Accounts > Manage
   Certificates, or developer.apple.com > Certificates). In Keychain Access, export it with its
   private key as a `.p12` file with a password. `base64 -i cert.p12 | pbcopy` copies it for the
   secret.
3. For notarisation, make an App Store Connect API key: App Store Connect > Users and Access >
   Integrations > App Store Connect API > Team Keys, role Developer. Download the `.p8` file
   (only possible once) and note the Key ID and the Issuer ID.

| Secret | Value |
| --- | --- |
| `APPLE_CERTIFICATE` | the base64 of the `.p12` |
| `APPLE_CERTIFICATE_PASSWORD` | its password |
| `APPLE_SIGNING_IDENTITY` | the certificate's name, e.g. `Developer ID Application: Harry Example (AB12CD34EF)` |
| `APPLE_API_ISSUER` | the Issuer ID |
| `APPLE_API_KEY` | the Key ID |
| `APPLE_API_KEY_P8` | the whole text of the `.p8` file |

With the first three the app is signed; with all six it is also notarised by Apple and the
ticket is stapled, so it opens without any warning, even offline. Signed but not notarised
still warns (the run shows a warning). These are Tauri's own `APPLE_*` variables; the workflow
passes on only the ones that are set and writes the `.p8` to a file (`APPLE_API_KEY_PATH`).
Without them the app is ad hoc signed (`signingIdentity: "-"` in `tauri.macos.conf.json`), which
Apple Silicon needs to run it at all.

Check a signed app: `spctl -a -vv /Applications/DKPRP.app` (says "Notarized Developer ID") and
`xcrun stapler validate /Applications/DKPRP.app`.

Once signing works, update the Install section of README.md: the SmartScreen and "Open Anyway"
steps are no longer needed.

## Not yet proven

Every run on GitHub so far was cancelled. The last one (2026-11-10, run 42814706215, the same
workflow before signing was added) passed the tests and built the installers on Windows and
Linux; the Intel Mac failed making the CoreML model and `macos-14` never started (retired). The
`coreml` job and `macos-15` fix those two.

Checked locally: `actionlint` is clean; the signing script skips cleanly without secrets (a local
`tauri build` ran it on every file it signs); with made-up credentials it downloads its tools and
gets as far as Azure refusing the login. Only a run on GitHub can show: the Intel Mac build with
the CoreML model made on Apple Silicon, the draft release with every file, a real Artifact Signing
signature, and Developer ID signing and notarisation (the hardened runtime is on when signing; the
app should need no extra entitlements, since ONNX Runtime is linked in statically).

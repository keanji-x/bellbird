# Security Policy <a name="security-policy--&#x5B89;&#x5168;&#x653F;&#x7B56;"></a>

## Supported Versions <a name="supported-versions--&#x652F;&#x6301;&#x8303;&#x56F4;"></a>

Security fixes are maintained on the `main` branch and the latest published releases (including `Bellbird-Detect.apk`).

---

## Reporting a Vulnerability <a name="reporting-a-vulnerability--&#x6F0F;&#x6D1E;&#x62A5;&#x544A;&#x65B9;&#x5F0F;"></a>

**Please do NOT report security vulnerabilities through public GitHub Issues or Pull Requests.**

Instead, use GitHub's built-in **Private Vulnerability Reporting** (Security Advisories):

- Go to the repository **Security** tab → **Advisories** → **Report a vulnerability**  
  (`https://github.com/keanji-x/bellbird/security/advisories/new`)

Please include:
- Affected component / file path / commit SHA or APK release tag
- Reproduction steps or proof-of-concept
- Potential impact (e.g., memory corruption across C-ABI / plugin boundary, path traversal during asset staging, privacy leak in `Bellbird-Detect.apk`)

We aim to acknowledge reports within **72 hours** and coordinate disclosure once a fix is ready.

---

## Security Boundaries & Threat Model <a name="security-boundaries--threat-model--&#x5B89;&#x5168;&#x8FB9;&#x754C;&#x8BF4;&#x660E;"></a>

1. **Zero-permission `Bellbird-Detect.apk`**:
   - Built with zero Android permissions (no `INTERNET`) and runs native hardware probes in a non-exported `:probe` process.
   - Reports must never include IMEI, Android ID, serial numbers, MAC addresses, or host build paths. Any PII leakage is treated as a high-severity security bug.
2. **Untrusted third-party ABI v3 NPU plugins (`.so`)**:
   - Dynamic native plugins run in-process with the host when loaded. Only load plugins from trusted, signed builds and verified asset bundles (`accel_bundle_manifest.json` SHA-256 verification).
   - `voice-cli verify-plugin <plugin.so>` performs **static-only ELF64 / symbol auditing by default** (zero code execution). Dynamic compliance testing requires explicitly passing `--execute` and executes each test case inside an isolated child process with strict timeouts — always run `--execute` on untrusted binaries inside a minimal-privilege, credential-free, network-isolated environment.
3. **Asset staging & precompiled graph integrity**:
   - Android staging rejects path traversal, symlinks, and missing/mismatched SHA-256 manifests and fails closed to CPU-only execution.

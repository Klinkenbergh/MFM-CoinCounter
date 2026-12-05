# Flutter App — Dev Environment Notes

Short cheat-sheet of what a dev actually needs. For full setup detail
(mounts, flags, troubleshooting) see `agents/flutter-app/SANDBOX_SETUP.md`.

## Toolchain paths

| What | Path |
|------|------|
| Flutter (FVM) | `~/fvm/versions/stable/bin/flutter` (Flutter 3.50.1) |
| Flutter SDK root | `~/fvm/versions/stable` |
| Android SDK | `~/Android/Sdk` (`ANDROID_HOME`) |
| JDK | `/usr/lib/jvm/java-21-openjdk` (`JAVA_HOME`) |
| adb | `$ANDROID_HOME/platform-tools/adb` |

## Running the sandbox for this app
(for developer, not for agents)

```bash
opencode-bwrap +android +kvm -- opencode   # Flutter + Android SDK + emulator devices
```

- `+android` → binds Flutter/Android SDK + sets env.
- `+kvm` → exposes `/dev/kvm` + `/dev/net/tun` (must be `--dev-bind-try`).
- Docker defaults ON; add `-docker` if you don't want it.
- The launcher lives at `~/bin/opencode-bwrap` (user-maintained; don't rewrite).

## Android notes

- AVD: `Medium_Phone_API_37.0` (API 37, x86_64, Play Store image).
- SDK has `platforms/android-37.0`, `build-tools/36.0.0`, `platform-tools`.
- License is accepted (`licenses/android-sdk-license`); `cmdline-tools` not
  installed (not required to build).
- Target device: physical **Samsung S25** for real CPU/GPU/NPU latency; the
  emulator is functional-only (no NPU, software GPU).

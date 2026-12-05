# Sandbox Access Guide — Flutter + Android SDK

How to let the `opencode-bwrap` sandbox see the **FVM Flutter SDK** and the
**Android SDK** (both live under `$HOME`), so builds work inside the sandbox.

## 0. The launcher lives in the repo

There is a working copy of the launcher at **`opencode-bwrap`** (repo root). It
adds three feature flags (filtered out before being forwarded to `opencode`):

| Flag | Effect |
|------|--------|
| `+docker` / `-docker` | mount the Docker socket (default **on**) |
| `+android` / `-android` | mount Flutter + Android SDK + set env (default **off**) |
| `+kvm` / `-kvm` | mount `/dev/kvm` + `/dev/net/tun` for the emulator (default **off**) |

Example:
```bash
opencode-bwrap +android +kvm -- <opencode-args...>
```

To use it in place of `~/.local/bin/opencode-bwrap`, either copy it there or point
your launcher at the repo copy. Bind mounts only take effect in **new** sandbox
sessions.

## 1. Paths on this machine

| Tool | Path |
|------|------|
| Flutter (FVM) | `~/fvm/versions/stable` (`~/fvm/default` symlinks here), Flutter 3.50.1 |
| Flutter bin | `~/fvm/versions/stable/bin` |
| Android SDK | `~/Android/Sdk` (`ANDROID_HOME`) |
| Android Studio | `~/.local/share/JetBrains/Toolbox/apps/android-studio` (not needed for CLI builds) |
| JDK | `/usr/lib/jvm/java-21-openjdk` (default `java` is 27 — pin to 21) |
| KVM | `/dev/kvm` — for the emulator |

`~/fvm`, `~/Android`, `~/.gradle`, `~/.pub-cache`, `~/.android` are all owned by
the user, so no ACL/root gymnastics needed (unlike the old `/opt/flutter`).

## 2. What the launcher mounts

The `+android` flag adds the **Flutter/Android SDK binds** (no KVM):

```bash
--bind "$HOME/fvm" "$HOME/fvm"
--bind "$HOME/Android/Sdk" "$HOME/Android/Sdk"
--bind "$HOME/.gradle" "$HOME/.gradle"
--bind-try "$HOME/.pub-cache" "$HOME/.pub-cache"
--bind-try "$HOME/.android" "$HOME/.android"
--bind-try "$HOME/.config/flutter" "$HOME/.config/flutter"
--bind-try "$HOME/.cache/flutter" "$HOME/.cache/flutter"
```

and sets the **environment variables**:

```bash
--setenv PATH "$FLUTTER_BIN:$PATH"
--setenv FLUTTER_ROOT "$HOME/fvm/versions/stable"
--setenv JAVA_HOME /usr/lib/jvm/java-21-openjdk
--setenv ANDROID_HOME "$HOME/Android/Sdk"
--setenv ANDROID_SDK_ROOT "$HOME/Android/Sdk"
```

> `FLUTTER_ROOT`/`JAVA_HOME`/`ANDROID_HOME` matter for the Gradle build; the PATH
> prepend makes `flutter`/`dart` resolve to the FVM binary instead of nothing.

The `+kvm` flag adds the emulator **device nodes**:

```bash
--dev-bind-try /dev/kvm /dev/kvm
--dev-bind-try /dev/net/tun /dev/net/tun
```

> **Important:** KVM devices must use `--dev-bind-try`, **not** `--bind-try`.
> A plain `--bind` of a device node does not add it to the sandbox's device
> allowlist, so opening it fails with `Permission denied` (EPERM) even though the
> mode is world-writable. `--dev-bind-try` both binds it and allows device access.

## 3. Verify from inside a new sandbox

```bash
which flutter dart          # -> ~/fvm/versions/stable/bin/{flutter,dart}
flutter --version           # Flutter 3.50.1
echo $ANDROID_HOME          # ~/Android/Sdk
ls $ANDROID_HOME/platforms  # android-37.0
flutter doctor              # Android toolchain should now show ✓
ls -la /dev/kvm             # emulator device present (with +kvm)
"$ANDROID_HOME/emulator/emulator" -accel-check   # "accel: 0" / KVM available
```

If `cmdline-tools` isn't installed yet, the SDK install is still running; once it
finishes, `sdkmanager` lives at `~/Android/Sdk/cmdline-tools/latest/bin/sdkmanager`.
Accept the licenses with `flutter doctor --android-licenses` (or
`sdkmanager --licenses`).

## 4. Optional: run the app in the emulator

The SDK ships an AVD (`Medium_Phone_API_37.0`). Two patterns:

- **Host-emulator, agent connects over adb** (simplest): start the emulator on the
  host, then from inside the sandbox `adb connect localhost:5555`. No KVM bind
  needed in the sandbox — `adb` lives in `platform-tools` (bound via `+android`).
- **Inside the sandbox** (self-contained): launch with `+android +kvm`, then run
  headless
  `~/Android/Sdk/emulator/emulator -avd Medium_Phone_API_37.0 -no-window -no-audio -gpu swiftshader_indirect`.
  Requires `/dev/kvm` (via `+kvm`) and `$HOME/.android` (via `+android`).

> The emulator has **no NPU** and only a software GPU — use it for functional
> testing; real CPU/GPU/NPU numbers need the physical S25.

## 5. Build smoke test

```bash
cd /path/to/flutter-app
flutter build apk --debug     # or `flutter run` once a device/emulator is up
```

## Notes / gotchas

- The old `/opt/flutter` AUR wrapper is **not used anymore**; ignore it.
- KVM device nodes must use `--dev-bind-try`, not `--bind-try` (see §2). With
  `--bind-try` the device is visible but opening it returns `Permission denied`.
- `flutter doctor` may warn about a missing `cmdline-tools` component and unknown
  license status. Neither blocks a Gradle build once licenses are accepted:
  run `flutter doctor --android-licenses` (or `sdkmanager --licenses`).
- Bind mounts only take effect in **new** sandbox sessions (the running session keeps
  the old script). Restart/re-enter the sandbox after editing.

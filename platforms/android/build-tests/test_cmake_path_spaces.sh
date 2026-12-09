#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
prefix="$fixture/CMake install"
sdk="$fixture/sdk"
mkdir -p "$prefix/bin" "$sdk/samples" "$fixture/android" "$fixture/ndk" "$fixture/maven"

printf '#!/bin/sh\nexit 0\n' > "$prefix/bin/cmake"
cat > "$sdk/samples/gradlew" <<'SH'
#!/usr/bin/env bash
if ! grep -Fxq "cmake.dir=$EXPECTED_CMAKE_DIR" local.properties; then
    cat local.properties >&2
    exit 37
fi
if [[ $1 == -i && $2 == opencv:publishReleasePublicationToMyrepoRepository ]]; then
    mkdir -p ../sdk/build/repo
    touch ../sdk/build/repo/example
fi
SH
printf "%s\n" "opencv_source = 'sdk_path'" "opencv_maven_path = '<path_to_maven_repo>'" > "$sdk/samples/settings.gradle"
chmod +x "$prefix/bin/cmake" "$sdk/samples/gradlew"
export PATH="$prefix/bin:$PATH" EXPECTED_CMAKE_DIR="$prefix"
export ANDROID_HOME="$fixture/android" ANDROID_NDK_HOME="$fixture/ndk"
export OPENCV_GRADLE_VERBOSE_OPTIONS=-i

for script in platforms/android/build_aar.sh platforms/android/build-tests/test_gradle.sh platforms/android/build-tests/test_gradle_aar.sh; do
    run_dir=$(mktemp -d "$fixture/run.XXXXXX")
    (cd "$run_dir"; bash -e "$root/$script" "$sdk" "$fixture/maven")
done

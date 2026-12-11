#!/usr/bin/env bash
set -euo pipefail

# Preserve the limit previously enforced by the docs CI's patch_size.py.
bundle_limit=1024000
scratch=$(mktemp -d "${RUNNER_TEMP:?}/opencv-pr-patches.XXXXXX")

check_size() {
  local repo=$1 base=$2
  local bundle="$scratch/$repo.bundle"
  local latest size
  latest=$(git rev-list -1 "$base..HEAD")
  if [[ -z "$latest" ]]; then
    return
  fi
  git bundle create "$bundle" HEAD "^$base"
  size=$(wc -c < "$bundle")
  printf '%s patch bundle: %s bytes (limit: %s bytes)\n' "$repo" "$size" "$bundle_limit"
  if (( size > bundle_limit )); then
    printf '%s patch exceeds the %s-byte bundle limit.\n' "$repo" "$bundle_limit" >&2
    return 1
  fi
}

# The merge revision and its base must both have complete history for bundling.
if [[ "$(git rev-parse --is-shallow-repository)" == true ]]; then
  git fetch --no-tags --unshallow origin "$(git rev-parse HEAD)"
fi
git diff --check "$BASE_SHA" HEAD --
check_size opencv "$BASE_SHA"

for repo in opencv_contrib opencv_extra; do
  fork="https://github.com/$PR_OWNER/$repo"
  if ! fork_revision=$(git ls-remote --exit-code "$fork" "refs/heads/$PR_BRANCH" 2>/dev/null | cut -f1); then
    continue
  fi
  (
    git init -q "$scratch/$repo"
    cd "$scratch/$repo"
    git fetch --no-tags "https://github.com/opencv/$repo" refs/heads/5.x
    base=$(git rev-parse FETCH_HEAD)
    git checkout --detach "$base"
    git fetch --no-tags "$fork" "$fork_revision"
    git -c user.name=opencv.ci -c user.email=opencv.ci merge --no-edit FETCH_HEAD
    check_size "$repo" "$base"
  )
done

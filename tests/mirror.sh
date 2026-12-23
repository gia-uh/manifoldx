#!/usr/bin/env bash
# Replay the mirror job offline. Only the local gh function handles requests.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
sed -n '/^  mirror:/,$p' .github/workflows/release.yml | sed '1,/^        run: |$/d' > "$work/job"
cd "$work"
mkdir dist
export GITHUB_REF_NAME=v2.0.0rc1 GITHUB_SHA=test GH_REPO=example/test
for name in cp314.whl cp314t.whl source.tar.gz; do echo "$name" > "dist/$name"; done

asset() {
  local sum
  sum=$(sha256sum "$1")
  jq -n --arg name "${1##*/}" --arg digest "sha256:${sum%% *}" '{name:$name,digest:$digest}'
}

gh() {
  case "$1 $2" in
    "api "*) echo "$GITHUB_SHA" ;;
    "release view") jq -s '{assets:.}' draft ;;
    "release upload")
      echo "$4" >> uploads
      case "$scenario" in
        incomplete) return 0 ;;
        altered) echo '{"name":"source.tar.gz","digest":"sha256:wrong"}' >> draft ;;
        *) asset "$4" >> draft ;;
      esac ;;
    "release edit") touch published ;;
    *) exit 2 ;;
  esac
}
export -f gh asset

for scenario in partial complete extra full-extra conflict incomplete altered; do
  export scenario
  : > uploads
  asset dist/cp314.whl > draft
  asset dist/cp314t.whl >> draft
  case "$scenario" in
    complete) asset dist/source.tar.gz >> draft ;;
    full-extra) asset dist/source.tar.gz >> draft ;&
    extra) echo '{"name":"manifold_gfx-1.0.0rc1-py3-none-any.whl","digest":"sha256:extra"}' >> draft ;;
    conflict) echo '{"name":"source.tar.gz","digest":"sha256:wrong"}' >> draft ;;
  esac
  if bash -eo pipefail job; then
    [[ "$scenario" == partial || "$scenario" == complete ]]
    test -f published
    rm published
  else
    [[ "$scenario" != partial && "$scenario" != complete ]]
    test ! -f published
  fi
  case "$scenario" in
    partial|altered|incomplete) test "$(cat uploads)" = dist/source.tar.gz ;;
    *) test ! -s uploads ;;
  esac
  echo "passed $scenario"
done

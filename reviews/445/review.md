# Independent constitutional review of PR 445

I approve the packaging and publication changes from `5995f57` through
`cc3a2b3` for issue 444. I found no constitutional violation. This review
covers the PR only. Each release needs its own review of all six articles.

## Content independence (CONT-1)

[Run 51236292711, attempt 1](https://github.com/gia-uh/manifoldx/actions/runs/51236292711)
passed both jobs. The PR merge commit `23badad` has the same tree as
`cc3a2b3`. I downloaded both artifacts and checked all three SHA-256
values against the manifest.

| manifold-gfx 1.0.0rc1 | SHA-256 |
| --- | --- |
| CPython 3.14 | `ef0022a817987b23228492e67fca3fa434b397dc8f4146019b0dcb8de10a1b48` |
| CPython 3.14t | `124966f66b28a56f5d4e1c46907b33e6f5a0da5267b8f31fc1f3b89a7edc9a39` |
| Source | `3dc24c2349eb10b10bef2f16d33495fa2ebdd1fd1a3c066029417120975b88c7` |

The sdist includes the engine, package files and matching Cargo.lock.
Maturin adds a README field to Cargo.toml. The game and legacy code stay
outside the package. CI built both wheels from that sdist with the lock
enforced. Twine passed all three files. Auditwheel confirmed
`manylinux_2_28_x86_64` for both. CI passed six Rust tests, 31 installed
tests per interpreter and Pyright.

Neither wheel declares a runtime dependency. I installed each from the
offline directory in a fresh environment outside the checkout. With
`PATH=/nonexistent` and isolated Python, I checked the GIL state after
import and ran both package tests and three game tests on each ABI.
All ten passed. The PDF separates installation from downloading the
unchanged 98-line example.

The diff changes no engine behavior covered by RENDER-1, PY-1, EXEC-1,
ECS-1 or SCHED-1.

## Promotion and recovery

The PR workflow has read access only. The preparation check rejected
the actual PR run. Substituting release push metadata still failed with
the desktop step skipped. Only a new version tag can start preparation
for publication. It checks the current tag and release branch tip,
the sole review change against the tested parent, approval, run identity,
successful checks, exact filenames, metadata and reviewed digests.
Only the publish job receives OIDC access in the pypi environment.
It downloads the pending artifact by ID without checking out the project.

I replayed preparation with the downloaded files and simulated review,
release run and index responses. Fresh, partial and complete states
staged three, one and zero files respectively. A conflicting digest,
a failed download and altered wheel bytes stopped preparation. The five
offline release tests and seven mirror scenarios passed. The mirror
requires successful public verification and checks the full asset set
before publishing the draft.

## Remaining release evidence

The PR skips the release branch desktop and book step. I did not run
X11 or Vulkan, exercise live publishing or change external settings.
Before tagging, follow the [release procedure](../../know-how/releasing.md)
for tag and environment protection, Trusted Publishing, a separate
TestPyPI rehearsal and independent review of the actual release files.

## Independent addendum for 355cc13

I approve the final PR diff from `5995f57` through `355cc13`. Only
`know-how/releasing.md` changed since `9b30186`. I compared the trees
and confirmed that the implementation matches `cc3a2b3`. All five offline
release tests passed. The constitutional findings and release evidence
gaps above still apply.

I verified that active GitHub ruleset `30284970` restricts creation,
updates and deletion of `v*` tags to repository admins. The `pypi`
environment accepts only `v*` tags and has no required reviewers.
The maintainer authorizes the release before an admin pushes the tag.
That push starts `release.yml` automatically. Preparation checks the
exact version, release branch tip and approved review before publication.

# local-llm security and privacy

## Reporting a vulnerability

Use the hosting platform's private vulnerability reporting feature if available, or contact the maintainers privately. Avoid posting credentials, user prompts, device identifiers, private model data or exploitable details in a public issue. Include the affected revision, platform and a minimal reproduction with synthetic input.

## Local development

Keep developer certificates, keystores, signing profiles, credentials and model checkpoints outside this repository. The [client preparation script](apps/harmonyos_chat/prepare.sh) creates an ignored local signing profile and app identity from unsigned examples. Never edit the template to add signing information.

Use trusted model files and graphs. Keep the optional inference server on loopback. It has no authentication. Select the intended device explicitly before transferring assets.

## Offline chat

Keep attachment contents, file names, microphone data, transcripts and generated replies out of logs, test fixtures and bug reports. Test with synthetic documents. Preserve the app’s offline-only speech setting and its minimal permission list. Treat extracted content as untrusted text. See [app privacy and limits](apps/harmonyos_chat/#offline-chat).

## Release review

`scripts/check_public_files.py` examines the Git index, including staged content. It checks common private file types, local paths, signing material and credential patterns. It also checks the exact digests of approved numerical fixtures and images. The scan is a precaution. Review file contents and history separately before publishing, especially binary files and data derived from prompts.

Keep NPU kernel sources, custom operator trees, compiled graphs, model weights, raw run logs and signed apps outside the public repository. This also applies to attachments, release archives and Git history. The [Qwen4 manifest](models/qwen4_35b_a3b/weights_manifest.json) records filenames, sizes and checksums for independently supplied files. Tests use synthetic data and reviewed numerical fixtures.

If a credential is exposed, revoke or rotate it promptly. Removing it from the latest revision leaves older copies accessible. Coordinate cleanup of history, releases and cached copies with maintainers.


## Create a public snapshot

Review `git diff --cached` and the complete tracked tree before distribution. Run `python3 -B scripts/package_source.py /path/to/new-release` from the repository root. The destination must be new. The command scans the Git index, reconstructs the exact tree in an isolated repository, and creates a single-commit Git bundle, a source tarball and `SHA256SUMS`. Unstaged edits, ignored files, original commit messages, author identities, remotes and prior history stay out of these artifacts. The script never publishes anything.

Verify with `sha256sum -c SHA256SUMS` inside the release directory and clone the bundle into an empty location for a build check. Inspect the snapshot before making it public. Automated checks cannot identify all private information.

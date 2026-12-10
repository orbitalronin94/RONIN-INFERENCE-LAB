# Trigger branch note

Branch `ronin/trigger-calibration-20261210` was created from main at
`6a13f83e9038c43dc8fd3afb02aad0cae3eb9666991d278de6ea9b29c528a96c` to try to
launch the upstream full-model baseline calibration workflow via a temporary
`push` trigger.

The push trigger could NOT be added: the installed Muse GitHub App lacks the
`workflows` permission, so `.github/workflows/*` cannot be created or updated
through the app (403). Main was not touched. This branch is disposable; delete
it once the calibration has been launched another way.
